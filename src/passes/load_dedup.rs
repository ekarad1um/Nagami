//! Load / store dataflow cleanup, four phases per function:
//!
//! 1. Dead-store removal: whole-variable `Store`s overwritten before any read in the same block,
//!    or still pending at a `Return` or where control falls off the function's end.
//! 2. Load deduplication: a `Load` forwards to the most recent dominating stored (or init) value
//!    through a `ScopedMap`; aliasing stores and calls invalidate, and a loop starts from an empty
//!    cache.  A store of the value its place holds writes nothing and is retired, unless a branch
//!    stored the value there and the module holds something tint's uniformity analysis
//!    constrains (`Forwards::meets`).
//! 3. Write-only-local elimination: every store, whole or partial, to a local nothing observes.
//! 4. Dead-init removal: inits overwritten before any surviving read, and zero inits.
//!
//! The order is load-bearing: phase 1 keeps never-read stores out of the dominance map, and
//! phase 4's sequential scan relies on phase 2 having dropped the init-seeded loads.

use rustc_hash::{FxHashMap, FxHashSet};
use std::marker::PhantomData;

use crate::analysis::ExprClass;
use crate::error::Error;
use crate::pipeline::{Pass, PassContext};

use super::expr_util::{
    LEAF_FLOAT, LEAF_FLOAT_ZERO, const_sign_changes, float_leaf_bits, is_integer_zero_literal,
    is_sign_sensitive_op, root_local_var, shift_amount_is_static_error,
};
use super::expr_util::{has_negative_zero_leaf, is_zero_literal};
use super::scoped_map::ScopedMap;
use crate::handle_set::{HandleMap, HandleSet};
use crate::ir::rewrite::{Rewrite, flatten_replacement_chains, follow, rewrite_block};
use crate::ir::visit::{
    Scope, for_each_statement, nested_blocks, nested_blocks_mut,
    try_map_expression_handles_in_place, visit_expression_children, visit_statement_write_pointers,
};
use crate::ir::visit::{Slot, Visitor, walk_block};

/// Four-phase load / store dataflow cleanup.
#[derive(Debug, Default)]
pub struct LoadDedupPass;

impl Pass for LoadDedupPass {
    fn name(&self) -> &'static str {
        "load_dedup"
    }

    fn run(&mut self, module: &mut naga::Module, ctx: &PassContext<'_>) -> Result<bool, Error> {
        let mut changed = false;
        let const_literals = super::const_fold::constant_literals(module);
        let uniformity = super::expr_util::module_has_uniformity_constraint(module);
        crate::ir::visit::for_each_function_taken(module, &mut |body, f, module| {
            // Sized before the rewrites, which keep every `Access` and its
            // base's type.
            let access_lens = ctx.access_lens(body, f, module);
            changed |= remove_dead_stores_in_function(f);
            changed |= dedup_loads_in_function(
                f,
                &module.types,
                &const_literals,
                &access_lens,
                uniformity,
            );
            changed |= eliminate_write_only_locals(f);
            changed |= remove_dead_inits(f);
        });
        Ok(changed)
    }
}

/// Identity of a Store statement: `(pointer_handle, value_handle)`.
type StoreId = (
    naga::Handle<naga::Expression>,
    naga::Handle<naga::Expression>,
);

/// `StoreId` plus whether the Store sits inside a loop.
type StoreInfo = (
    naga::Handle<naga::Expression>,
    naga::Handle<naga::Expression>,
    bool,
);

/// What one walk of a body accumulates for the planner.
#[derive(Default)]
struct Forwards {
    /// Forwardable `Load` -> its canonical value.
    replacements: HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    /// Every load rooted at a local, whole or partial, by local: the
    /// liveness census the dead-local and retired-store judgements read.
    all_loads: HandleMap<naga::LocalVariable, Vec<naga::Handle<naga::Expression>>>,
    /// Forwarded load -> the Store that seeded its canonical, so pricing can retire a Store once
    /// every load it seeded is covered.
    seeded_by_store: HandleMap<naga::Expression, StoreInfo>,
    stores: FxHashMap<StoreId, StoreTally>,
    /// `(place, followed value)` entries a branch meet established; `None` when nothing in the
    /// module is uniformity-constrained.  tint's uniformity analysis reads a place both arms stored
    /// as depending on the branch's condition until a store outside the branch re-establishes it:
    /// that store writes nothing, yet it keeps a barrier or implicit-LOD sample it guards in
    /// uniform control flow, so it is no identity store.  An arm re-storing the value its place
    /// held adds the place too ([`note_restored`]).
    meets: Option<FxHashSet<(PointerKey, naga::Handle<naga::Expression>)>>,
    /// The local of each identity store, in walk order, while `meets` is
    /// on; a branch reads the ones its arms added.
    restored: Vec<naga::Handle<naga::LocalVariable>>,
}

/// A Store identity's statement count, and how many of those store what their place holds.
#[derive(Default, Clone, Copy)]
struct StoreTally {
    seen: u32,
    identity: u32,
}

/// A forwardable place: a whole local, one `AccessIndex` field, or one `Access` element.
#[derive(Hash, Eq, PartialEq, Clone)]
enum PointerKey {
    Local(naga::Handle<naga::LocalVariable>),
    LocalField(naga::Handle<naga::LocalVariable>, u32),
    LocalDynamic(
        naga::Handle<naga::LocalVariable>,
        naga::Handle<naga::Expression>,
    ),
}

// MARK: Expression scope index

/// Per-function DFS position index, built once before load forwarding: O(1) answers to whether
/// `h` is emitted inside block `B`'s subtree (the scope-carry filter at every Block / If / Switch)
/// and whether a live load executes after a Store (the last-store-inlining gate).
///
/// * `handle_pos`: an `Emit` range shares its statement's position, and so does a statement result
///   (naga `let`-binds it at the statement, so it must join the subtree check or a value bound
///   inside a block could be forwarded past it); pre-emit expressions have none.
/// * `store_pos`: the MINIMUM position when two Stores share an identity, so a load between them
///   is never misread as "no later live load".
/// * `block_interval[B] = [enter, exit)`: the positions of `B`'s descendant statements.
///
/// Blocks are keyed by address: the `PhantomData<&'body Block>` borrow keeps every block in place
/// for the index's lifetime (a moved one would miss the map and hit `is_in_subtree`'s fallback).
struct ExpressionScopeIndex<'body> {
    handle_pos: Vec<Option<u32>>,
    store_pos: FxHashMap<StoreId, u32>,
    block_interval: FxHashMap<*const naga::Block, (u32, u32)>,
    _phantom: PhantomData<&'body naga::Block>,
}

impl<'body> ExpressionScopeIndex<'body> {
    fn build(body: &'body naga::Block, expressions: &naga::Arena<naga::Expression>) -> Self {
        let mut builder = IndexBuilder {
            idx: ExpressionScopeIndex {
                handle_pos: vec![None; expressions.len()],
                store_pos: Default::default(),
                block_interval: Default::default(),
                _phantom: PhantomData,
            },
            pos: 0,
            here: 0,
            enters: Vec::new(),
        };
        walk_block(body, Scope::default(), &mut builder);
        builder.idx
    }

    /// `None` for pre-emit handles and for handles no statement reached.
    fn handle_position(&self, h: naga::Handle<naga::Expression>) -> Option<u32> {
        self.handle_pos.get(h.index()).copied().flatten()
    }

    /// Earliest position of a Store with identity `id`.
    fn store_position(&self, id: StoreId) -> Option<u32> {
        self.store_pos.get(&id).copied()
    }

    /// `false` for pre-emit handles (in scope everywhere: a filter that must keep them pairs this
    /// with `needs_pre_emit()`) and for dead handles no statement reached.
    fn is_in_subtree(&self, block: &naga::Block, h: naga::Handle<naga::Expression>) -> bool {
        let key = block as *const naga::Block;
        let Some(&(enter, exit)) = self.block_interval.get(&key) else {
            // Only a body mutated under the index gets here.  `true` is safe: callers drop what
            // is inside, and `false` would forward a handle whose `let` exits with the block.
            debug_assert!(
                false,
                "ExpressionScopeIndex: block address not in index - \
                 body mutated during query?"
            );
            return true;
        };
        self.handle_position(h)
            .is_some_and(|p| p >= enter && p < exit)
    }
}

struct IndexBuilder<'body> {
    idx: ExpressionScopeIndex<'body>,
    /// The next statement's position; `here` is the current one's.
    pos: u32,
    here: u32,
    /// Entry positions of the blocks being walked, innermost last.
    enters: Vec<u32>,
}

impl Visitor for IndexBuilder<'_> {
    fn enter_block(&mut self, _: &naga::Block, _: Scope) {
        self.enters.push(self.pos);
    }
    fn exit_block(&mut self, block: &naga::Block, _: Scope) {
        let enter = self.enters.pop().expect("every exit follows its entry");
        self.idx
            .block_interval
            .insert(block as *const naga::Block, (enter, self.pos));
    }
    fn stmt(&mut self, stmt: &naga::Statement, _: Scope) -> bool {
        self.here = self.pos;
        // Panics in release too: a wrapped position corrupts interval membership and store /
        // load order, and 2^32 statements is a bug, not a workload.
        self.pos = self
            .pos
            .checked_add(1)
            .expect("ExpressionScopeIndex: more than 2^32 statements in a single function");
        if let naga::Statement::Store { pointer, value } = stmt {
            let here = self.here;
            self.idx
                .store_pos
                .entry((*pointer, *value))
                .and_modify(|p| {
                    if here < *p {
                        *p = here;
                    }
                })
                .or_insert(here);
        }
        true
    }
    fn handle(&mut self, h: naga::Handle<naga::Expression>, slot: Slot) {
        if matches!(slot, Slot::Emitted | Slot::Result) {
            self.idx.handle_pos[h.index()] = Some(self.here);
        }
    }
}

// MARK: Dead-init removal

/// Drop zero inits (WGSL zero-initialises locals) and inits overwritten before any surviving read.
fn remove_dead_inits(function: &mut naga::Function) -> bool {
    let mut changed = false;

    for (_, lvar) in function.local_variables.iter_mut() {
        if let Some(init) = lvar.init
            && is_zero_init(&function.expressions, init)
        {
            lvar.init = None;
            changed = true;
        }
    }

    let dead = find_dead_inits(
        &function.body,
        &function.expressions,
        &function.local_variables,
    );
    for lh in dead {
        if function.local_variables[lh].init.is_some() {
            function.local_variables[lh].init = None;
            changed = true;
        }
    }

    changed
}

/// All-zero value of any type, through `Compose` / `Splat`.
pub(crate) fn is_zero_init(
    expressions: &naga::Arena<naga::Expression>,
    handle: naga::Handle<naga::Expression>,
) -> bool {
    match &expressions[handle] {
        naga::Expression::ZeroValue(_) => true,
        naga::Expression::Literal(lit) => is_zero_literal(lit),
        naga::Expression::Compose { components, .. } => {
            components.iter().all(|&c| is_zero_init(expressions, c))
        }
        naga::Expression::Splat { value, .. } => is_zero_init(expressions, *value),
        _ => false,
    }
}

/// Inits overwritten before any read on the top-level sequential path; a local touched in a
/// nested block, which may not run, leaves tracking.
fn find_dead_inits(
    body: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    local_variables: &naga::Arena<naga::LocalVariable>,
) -> HandleSet<naga::LocalVariable> {
    let mut pending: HandleSet<naga::LocalVariable> = local_variables
        .iter()
        .filter(|(_, lvar)| lvar.init.is_some())
        .map(|(h, _)| h)
        .collect();

    if pending.is_empty() {
        return Default::default();
    }

    let mut dead = HandleSet::default();

    for stmt in body.iter() {
        if pending.is_empty() {
            break;
        }
        match stmt {
            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    if let naga::Expression::Load { pointer } = &expressions[h]
                        && let Some(local) = root_local_var(*pointer, expressions)
                    {
                        pending.remove(local);
                    }
                }
            }
            naga::Statement::Store { pointer, .. } => {
                if let naga::Expression::LocalVariable(lh) = expressions[*pointer] {
                    if pending.remove(lh) {
                        dead.insert(lh);
                    }
                } else if let Some(local) = root_local_var(*pointer, expressions) {
                    // A partial store reads the old value.
                    pending.remove(local);
                }
            }
            // A callee / atomic / ray / cooperative write may read or
            // overwrite the init.
            other => visit_statement_write_pointers(other, &mut |p| {
                if let Some(local) = root_local_var(p, expressions) {
                    pending.remove(local);
                }
            }),
        }
        invalidate_involved(stmt, expressions, &mut pending);
    }
    dead
}

fn invalidate_involved(
    stmt: &naga::Statement,
    expressions: &naga::Arena<naga::Expression>,
    pending: &mut HandleSet<naga::LocalVariable>,
) {
    let mut involved = Default::default();
    for block in nested_blocks(stmt) {
        collect_touched_locals(block, expressions, &mut involved);
    }
    for lh in &involved {
        pending.remove(lh);
    }
}

/// Reads count too, unlike `collect_modified_locals`: a merely-read init is still observed.
fn collect_touched_locals(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    touched: &mut HandleSet<naga::LocalVariable>,
) {
    for_each_statement(block, &mut |stmt| {
        if let naga::Statement::Emit(range) = stmt {
            for h in range.clone() {
                if let naga::Expression::Load { pointer } = &expressions[h]
                    && let Some(local) = root_local_var(*pointer, expressions)
                {
                    touched.insert(local);
                }
            }
        }
        visit_statement_write_pointers(stmt, &mut |p| {
            if let Some(local) = root_local_var(p, expressions) {
                touched.insert(local);
            }
        });
    });
}

// MARK: Dead-store removal

fn remove_dead_stores_in_function(function: &mut naga::Function) -> bool {
    remove_dead_stores_in_block(
        &mut function.body,
        &function.expressions,
        /*tail=*/ true,
    )
}

/// Drop every store, whole or partial, to a local whose every reference is a `Store` pointer: a
/// rooted `Load` / `CooperativeLoad`, a pointer handed to a callee, or an atomic /
/// workgroup-uniform-load pointer marks it used.  The stored values' side effects live in their
/// own statements; normalization drops the declaration.
fn eliminate_write_only_locals(function: &mut naga::Function) -> bool {
    let exprs = &function.expressions;
    let mut used: HandleSet<naga::LocalVariable> = Default::default();

    // `Load` and `CooperativeLoad` are the only pointer-reading expressions
    // (image reads address globals); omitting one would strip the stores of
    // a local read solely through it.
    for (_, expr) in exprs.iter() {
        let read_ptr = match expr {
            naga::Expression::Load { pointer } => Some(*pointer),
            naga::Expression::CooperativeLoad { data, .. } => Some(data.pointer),
            _ => None,
        };
        if let Some(ptr) = read_ptr
            && let Some(local) = root_local_var(ptr, exprs)
        {
            used.insert(local);
        }
    }
    // With no load and no escape, a local is dead whatever its stores cover.
    let mut partially_stored_unused = Default::default();
    collect_escaped_and_partially_stored(
        &function.body,
        exprs,
        &mut used,
        &mut partially_stored_unused,
    );
    collect_nonstore_pointer_locals(&function.body, exprs, &mut used);

    if used.len() == function.local_variables.len() {
        return false;
    }

    remove_stores_to_dead_locals(&mut function.body, exprs, &used)
}

fn collect_nonstore_pointer_locals(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    used: &mut HandleSet<naga::LocalVariable>,
) {
    for_each_statement(block, &mut |stmt| {
        let pointer = match stmt {
            naga::Statement::Atomic { pointer, .. }
            | naga::Statement::WorkGroupUniformLoad { pointer, .. } => *pointer,
            // `Store` is the write being proven dead; call / ray / cooperative escapes are the
            // escape walk's.  No `_` arm: a new pointer-reading variant must break the build.
            naga::Statement::Emit(_)
            | naga::Statement::Block(_)
            | naga::Statement::If { .. }
            | naga::Statement::Switch { .. }
            | naga::Statement::Loop { .. }
            | naga::Statement::Store { .. }
            | naga::Statement::Call { .. }
            | naga::Statement::Break
            | naga::Statement::Continue
            | naga::Statement::Return { .. }
            | naga::Statement::Kill
            | naga::Statement::ControlBarrier(_)
            | naga::Statement::MemoryBarrier(_)
            | naga::Statement::ImageStore { .. }
            | naga::Statement::ImageAtomic { .. }
            | naga::Statement::RayPipelineFunction(_)
            | naga::Statement::RayQuery { .. }
            | naga::Statement::CooperativeStore { .. }
            | naga::Statement::SubgroupBallot { .. }
            | naga::Statement::SubgroupGather { .. }
            | naga::Statement::SubgroupCollectiveOperation { .. }
            | naga::Statement::SubgroupBallotFindBit { .. }
            | naga::Statement::HitObject { .. }
            | naga::Statement::DebugPrintf { .. } => return,
        };
        if let Some(local) = root_local_var(pointer, expressions) {
            used.insert(local);
        }
    });
}

fn remove_stores_to_dead_locals(
    block: &mut naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    used: &HandleSet<naga::LocalVariable>,
) -> bool {
    let mut changed = false;
    rewrite_block(block, Scope::default(), &mut |stmt, span, out, _| {
        if let naga::Statement::Store { pointer, .. } = &stmt
            && let Some(local) = root_local_var(*pointer, expressions)
            && !used.contains(local)
        {
            changed = true;
            return;
        }
        out.push(stmt, span);
    });
    changed
}

/// A whole-variable Store overwritten before any Load of its local, or still pending at a
/// `Return`, is dead.  `tail`: `block` ends the function by falling off (the body, or an if-arm,
/// block or non-fall-through case in tail position), where a pending store is as dead as at a
/// `Return` (a void body carries no trailing one).
fn remove_dead_stores_in_block(
    block: &mut naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    tail: bool,
) -> bool {
    let mut changed = false;

    let last = block.len().saturating_sub(1);
    for (idx, stmt) in block.iter_mut().enumerate() {
        let nested_tail = tail && idx == last;
        match stmt {
            naga::Statement::If { accept, reject, .. } => {
                changed |= remove_dead_stores_in_block(accept, expressions, nested_tail);
                changed |= remove_dead_stores_in_block(reject, expressions, nested_tail);
            }
            naga::Statement::Block(inner) => {
                changed |= remove_dead_stores_in_block(inner, expressions, nested_tail);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases.iter_mut() {
                    let case_tail = nested_tail && !case.fall_through;
                    changed |= remove_dead_stores_in_block(&mut case.body, expressions, case_tail);
                }
            }
            other => {
                for nested in nested_blocks_mut(other) {
                    changed |= remove_dead_stores_in_block(nested, expressions, false);
                }
            }
        }
    }

    // Latest whole-variable Store per local not yet followed by a Load of it.
    let mut pending_store: HandleMap<naga::LocalVariable, usize> = Default::default();
    let mut dead_indices: Vec<usize> = Vec::new();

    for (idx, stmt) in block.iter().enumerate() {
        match stmt {
            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    if let naga::Expression::Load { pointer } = &expressions[h]
                        && let Some(local) = root_local_var(*pointer, expressions)
                    {
                        pending_store.remove(local);
                    }
                }
            }
            naga::Statement::Store { pointer, .. } => {
                if let naga::Expression::LocalVariable(lh) = expressions[*pointer] {
                    if let Some(prev_idx) = pending_store.insert(lh, idx) {
                        dead_indices.push(prev_idx);
                    }
                } else if let Some(local) = root_local_var(*pointer, expressions) {
                    // A partial store reads the old value.
                    pending_store.remove(local);
                }
            }
            naga::Statement::Return { .. } => {
                for (_, prev_idx) in pending_store.drain() {
                    dead_indices.push(prev_idx);
                }
            }
            // `discard` demotes to a helper and execution goes on: later reads, and the quad
            // through derivatives, still see the local.
            naga::Statement::Kill => {}
            // A boundary or jump may join paths that read the local.
            naga::Statement::If { .. }
            | naga::Statement::Switch { .. }
            | naga::Statement::Loop { .. }
            | naga::Statement::Block(_)
            | naga::Statement::Break
            | naga::Statement::Continue => pending_store.clear(),
            // A callee / atomic / ray / cooperative write may be partial and
            // observe the unwritten bytes: keep the pending store live.
            other => visit_statement_write_pointers(other, &mut |p| {
                if let Some(local) = root_local_var(p, expressions) {
                    pending_store.remove(local);
                }
            }),
        }
    }
    if tail {
        for (_, prev_idx) in pending_store.drain() {
            dead_indices.push(prev_idx);
        }
    }

    if !dead_indices.is_empty() {
        // Descending, so earlier indices stay valid; each contiguous run is one `cull`, one O(N)
        // tail shift.
        dead_indices.sort_unstable_by(|a, b| b.cmp(a));
        let mut iter = dead_indices.iter().copied();
        let mut hi = iter.next().expect("non-empty checked above");
        let mut lo = hi;
        for idx in iter {
            if idx + 1 == lo {
                lo = idx;
            } else {
                block.cull(lo..=hi);
                hi = idx;
                lo = idx;
            }
        }
        block.cull(lo..=hi);
        changed = true;
    }

    changed
}

// MARK: Load deduplication

/// Per handle, "reads as a const-expression once the forwards apply": a runtime slot is never a
/// shader-creation error.  One arena-order pass (children precede parents), except that a forward
/// to a LATER handle reads const, the direction that declines.
fn const_after_forwarding(
    expressions: &naga::Arena<naga::Expression>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) -> Vec<bool> {
    crate::passes::expr_util::const_cones(expressions, |handle, _, filled| {
        let target = follow(replacements, handle);
        if target.index() > handle.index() {
            Some(true)
        } else if target != handle {
            // A chain end is never itself forwarded, so its entry is final.
            Some(filled[target.index()])
        } else {
            None
        }
    })
}

/// Every [`is_sign_sensitive_op`] in the arena.
fn sign_sensitive_slots(
    expressions: &naga::Arena<naga::Expression>,
) -> Vec<naga::Handle<naga::Expression>> {
    expressions
        .iter()
        .filter(|(_, expr)| is_sign_sensitive_op(expr))
        .map(|(handle, _)| handle)
        .collect()
}

/// Push every forward inside the operator at `root`, read through the forwards, onto `out`.  Only
/// declining operators are walked, so a handle one already collected needs no second visit and
/// [`SlotWalk`]'s `interior_seen` stays shared.
fn collect_slot_forwards(
    expressions: &naga::Arena<naga::Expression>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    root: naga::Handle<naga::Expression>,
    walk: &mut SlotWalk,
    out: &mut Vec<naga::Handle<naga::Expression>>,
) {
    walk.inner.clear();
    walk.inner.push(root);
    while let Some(handle) = walk.inner.pop() {
        if !walk.interior_seen.insert(handle) {
            continue;
        }
        let target = if replacements.contains_key(handle) {
            out.push(handle);
            follow(replacements, handle)
        } else {
            handle
        };
        visit_expression_children(&expressions[target], |child| walk.inner.push(child));
    }
}

/// The [`float_leaf_bits`] reachable from each handle once the forwards apply, the only way a slot
/// carries a value the crossing changes.  One pass, forward references as in
/// [`const_after_forwarding`], so only a declining slot is walked.
fn float_leaves_after_forwarding(
    expressions: &naga::Arena<naga::Expression>,
    types: &naga::UniqueArena<naga::Type>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) -> Vec<u8> {
    let mut leaves = vec![0u8; expressions.len()];
    for (handle, _) in expressions.iter() {
        let target = follow(replacements, handle);
        leaves[handle.index()] = if target.index() > handle.index() {
            LEAF_FLOAT_ZERO | LEAF_FLOAT
        } else if target != handle {
            leaves[target.index()]
        } else {
            let expr = &expressions[target];
            let mut bits = float_leaf_bits(expr, types);
            visit_expression_children(expr, |child| bits |= leaves[child.index()]);
            bits
        };
    }
    leaves
}

/// Drop forwards that make an [`is_sign_sensitive_op`] operand a const-expression the input's was
/// not: `var v = 1f; v = -select(0f, v, false);` stores `-0.0`, and with `v` forwarded to its
/// init, now wholly const, `+0.0`.  The forwarding half of `const_fold`'s
/// `ROLE_IN_SIGN_SENSITIVE_SLOT` guard.  Must precede the dead-local scan: a declined load stays
/// live.
///
/// Returns the dropped handles, whose stores a caller deleting the store behind each forward
/// (register promotion) must keep; any load -> value map over this arena works.
pub(super) fn decline_sign_sensitive_forwards(
    expressions: &naga::Arena<naga::Expression>,
    types: &naga::UniqueArena<naga::Type>,
    const_literals: &super::const_fold::ConstantLiterals,
    replacements: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) -> Vec<naga::Handle<naga::Expression>> {
    let roots = sign_sensitive_slots(expressions);
    if roots.is_empty() {
        return Vec::new();
    }
    let after = const_after_forwarding(expressions, replacements);
    // The same analysis with nothing forwarded is the input's own const-ness:
    // only a slot that CROSSES from runtime to const is a change of meaning.
    let before = const_after_forwarding(expressions, &HandleMap::default());
    let leaves = float_leaves_after_forwarding(expressions, types, replacements);
    let mut walk = SlotWalk::default();
    let mut to_decline = Vec::new();
    for root in roots {
        if !after[root.index()] || before[root.index()] {
            continue;
        }
        // The slot as the rewrite will read it (`var p = 1f; -(p - 1f)`
        // computes its zero), evaluated only where the leaves do not decide.
        let changes = const_sign_changes(&expressions[root], leaves[root.index()], || {
            let mut scratch = naga::Arena::new();
            let cloned = forwarded_cone(
                expressions,
                replacements,
                root,
                &mut scratch,
                &mut HandleMap::default(),
            );
            super::const_fold::evaluates_to_negative_zero(types, const_literals, &scratch, cloned)
        });
        if changes {
            collect_slot_forwards(expressions, replacements, root, &mut walk, &mut to_decline);
        }
    }
    drop_forwards(expressions, replacements, to_decline)
}

/// Drop the forwards of `declined` but one to a load that stays a load: the slot reads the same
/// runtime value through it, crossing nothing, and a `var`'s later loads still chain to its first
/// (the guards collect a slot's load-to-load forwards with the const-making one).  Returns the
/// dropped ones.
fn drop_forwards(
    expressions: &naga::Arena<naga::Expression>,
    replacements: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    declined: Vec<naga::Handle<naga::Expression>>,
) -> Vec<naga::Handle<naga::Expression>> {
    let declined_set: HandleSet<naga::Expression> = declined.iter().copied().collect();
    let mut dropped = Vec::new();
    for handle in declined {
        let stays_a_load = replacements.get(handle).is_some_and(|&target| {
            matches!(expressions[target], naga::Expression::Load { .. })
                && (!replacements.contains_key(target) || declined_set.contains(target))
        });
        if !stays_a_load && replacements.remove(handle).is_some() {
            dropped.push(handle);
        }
    }
    dropped
}

/// Drop forwards that make a static-error slot (the RHS of an integer `/` `%` `<<` `>>`, an
/// `Access` index `access_lens` bounds) a const-expression, turning a legal RUNTIME operation into
/// a shader-creation error (divide / modulo by zero, shift `>=` bit width, index out of bounds).
/// No emitted `let` hides it (naga's front-end folds a `let` with a const initializer), and
/// validation ([`super::const_fold::module_static_error_slot`]) would roll the whole pass back.
/// Must precede the dead-local scan: a declined load stays live, so its store is not dead.
/// Returns the dropped loads, as [`decline_sign_sensitive_forwards`] does.
pub(super) fn decline_static_error_forwards(
    expressions: &naga::Arena<naga::Expression>,
    types: &naga::UniqueArena<naga::Type>,
    const_literals: &super::const_fold::ConstantLiterals,
    access_lens: &[Option<super::expr_util::IndexBound>],
    replacements: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) -> Vec<naga::Handle<naga::Expression>> {
    let mut to_decline: Vec<naga::Handle<naga::Expression>> = Vec::new();
    // O(arena), and most arenas hold no failable slot: built at the first.
    let mut is_const: Option<Vec<bool>> = None;
    let mut walk = SlotWalk::default();
    for (h, expr) in expressions.iter() {
        let mut lane_role = None;
        let (operand, is_dangerous): (_, &dyn Fn(&naga::Literal) -> bool) = match expr {
            naga::Expression::Binary { op, right, .. } => {
                lane_role = super::const_fold::failable_op_role(*op);
                match op {
                    naga::BinaryOperator::Divide | naga::BinaryOperator::Modulo => {
                        (*right, &is_integer_zero_literal)
                    }
                    naga::BinaryOperator::ShiftLeft | naga::BinaryOperator::ShiftRight => {
                        (*right, &|lit: &naga::Literal| {
                            shift_amount_is_static_error(lit, 0)
                        })
                    }
                    _ => continue,
                }
            }
            // An index is judged on its forwarded VALUE, which `operand_is_static_error` sizes
            // exactly, not by the interior rule: `a[i + 1]` with `i` forwarded is common.
            naga::Expression::Access { index, .. } => match access_lens.get(h.index()) {
                Some(Some(bound)) => {
                    let is_const = is_const
                        .get_or_insert_with(|| const_after_forwarding(expressions, replacements));
                    if !is_const[index.index()] {
                        continue;
                    }
                    let mut scratch = naga::Arena::new();
                    let root = forwarded_cone(
                        expressions,
                        replacements,
                        *index,
                        &mut scratch,
                        &mut HandleMap::default(),
                    );
                    if !super::const_fold::operand_is_static_error(
                        types,
                        const_literals,
                        &scratch,
                        super::const_fold::Role::index(*bound),
                        root,
                    ) {
                        continue;
                    }
                    (*index, &|_: &naga::Literal| true)
                }
                _ => continue,
            },
            _ => continue,
        };
        // Stale only in the direction that declines: a decline turns a slot
        // runtime, and re-reading it as const merely walks it again.
        let is_const =
            is_const.get_or_insert_with(|| const_after_forwarding(expressions, replacements));
        if let Some(role) = lane_role {
            let lane_fails = |lane: naga::Handle<naga::Expression>| {
                let mut scratch = naga::Arena::new();
                let value = forwarded_cone(
                    expressions,
                    replacements,
                    lane,
                    &mut scratch,
                    &mut HandleMap::default(),
                );
                super::const_fold::operand_is_static_error(
                    types,
                    const_literals,
                    &scratch,
                    role,
                    value,
                )
            };
            decline_lane_forwards(
                expressions,
                replacements,
                is_const,
                operand,
                None,
                &lane_fails,
                &mut walk,
                &mut to_decline,
            );
        }
        decline_slot_forwards(
            expressions,
            replacements,
            is_const,
            operand,
            is_dangerous,
            &mut walk,
            &mut to_decline,
        );
    }
    drop_forwards(expressions, replacements, to_decline)
}

/// naga's validator judges each lane of a constructor slot, const or not as a whole (`d %
/// vec2i(d.x, 0)` divides by zero), nested constructors included: a const lane of a runtime
/// constructor whose forwarded value `fails` declines the forwards that reach it, or `carrier`,
/// the innermost forward that brought its constructor in.
#[allow(clippy::too_many_arguments)]
fn decline_lane_forwards(
    expressions: &naga::Arena<naga::Expression>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    is_const: &[bool],
    root: naga::Handle<naga::Expression>,
    carrier: Option<naga::Handle<naga::Expression>>,
    fails: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
    walk: &mut SlotWalk,
    out: &mut Vec<naga::Handle<naga::Expression>>,
) {
    if is_const[root.index()] {
        return;
    }
    let target = follow(replacements, root);
    let carrier = if target == root { carrier } else { Some(root) };
    let naga::Expression::Compose { components, .. } = &expressions[target] else {
        return;
    };
    for &lane in components.iter() {
        if !is_const[lane.index()] {
            decline_lane_forwards(
                expressions,
                replacements,
                is_const,
                lane,
                carrier,
                fails,
                walk,
                out,
            );
        } else if fails(lane) {
            if let Some(forward) = carrier {
                out.push(forward);
                return;
            }
            decline_slot_forwards(
                expressions,
                replacements,
                is_const,
                lane,
                &|_| true,
                walk,
                out,
            );
        }
    }
}

/// Clone `root`'s cone, read through `replacements`, into `scratch`; the clone of `root`.  `memo`
/// (by source handle) keeps a shared sub-DAG shared.
fn forwarded_cone(
    expressions: &naga::Arena<naga::Expression>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    root: naga::Handle<naga::Expression>,
    scratch: &mut naga::Arena<naga::Expression>,
    memo: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) -> naga::Handle<naga::Expression> {
    let source = follow(replacements, root);
    if let Some(&cloned) = memo.get(source) {
        return cloned;
    }
    let mut expression = expressions[source].clone();
    let _ = try_map_expression_handles_in_place(&mut expression, &mut |child| {
        Some(forwarded_cone(
            expressions,
            replacements,
            child,
            scratch,
            memo,
        ))
    });
    let cloned = scratch.append(expression, naga::Span::UNDEFINED);
    memo.insert(source, cloned);
    cloned
}

/// Scratch reused across one function's slots.  `interior_seen` is shared (the interior rule is
/// the same for every slot kind), or a shared subexpression is re-walked per parent: exponential
/// on a DAG.  The value walk (`lanes`) needs no such set: it expands only `Splat` / `Compose`,
/// whose nesting the operand's TYPE bounds.
#[derive(Default)]
struct SlotWalk {
    lanes: Vec<naga::Handle<naga::Expression>>,
    inner: Vec<naga::Handle<naga::Expression>>,
    interior_seen: HandleSet<naga::Expression>,
}

/// Walk the slot at `root` as it will read after the rewrite and decline the forwards that make
/// it const.  Only the VALUE position (the root, and each `Splat` / `Compose` lane: one offending
/// lane condemns a componentwise op) is judged exactly: the slot IS that literal, and a safe one
/// must survive or the guard costs the dedups this pass exists for.  Deeper, the value proves
/// nothing (`x / (s - 1u)` errors when `s` brings `1u`), and a COMPOUND target offers no literal
/// (`d = u32(length(vec2f()))` is const once `d` is inlined), so every other forward goes, the
/// OUTERMOST first: that keeps the walk linear and always suffices, since a forward is keyed on a
/// `Load`, never a const-expression.
fn decline_slot_forwards(
    expressions: &naga::Arena<naga::Expression>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    is_const: &[bool],
    root: naga::Handle<naga::Expression>,
    is_dangerous: &dyn Fn(&naga::Literal) -> bool,
    walk: &mut SlotWalk,
    out: &mut Vec<naga::Handle<naga::Expression>>,
) {
    if !is_const[root.index()] {
        return;
    }
    debug_assert!(walk.lanes.is_empty() && walk.inner.is_empty());
    walk.lanes.push(root);
    while let Some(handle) = walk.lanes.pop() {
        if replacements.contains_key(handle) {
            let target = follow(replacements, handle);
            match &expressions[target] {
                naga::Expression::Literal(lit) => {
                    if is_dangerous(lit) {
                        out.push(handle);
                    }
                }
                _ => out.push(handle),
            }
            continue;
        }
        // Not forwarded: the node is the input's own, and a literal already
        // here is naga's to reject.
        match &expressions[handle] {
            naga::Expression::Splat { value, .. } => walk.lanes.push(*value),
            naga::Expression::Compose { components, .. } => {
                walk.lanes.extend(components.iter().copied());
            }
            other => visit_expression_children(other, |child| walk.inner.push(child)),
        }
    }
    while let Some(handle) = walk.inner.pop() {
        if !walk.interior_seen.insert(handle) {
            continue;
        }
        if replacements.contains_key(handle) {
            out.push(handle);
            continue;
        }
        visit_expression_children(&expressions[handle], |child| walk.inner.push(child));
    }
}

/// The walk's verdict: loads to rewrite, locals whose every load is forwarded, the stores retired
/// with them, and the identity stores.
#[derive(Default)]
struct ForwardPlan {
    replacements: HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    dead_locals: HandleSet<naga::LocalVariable>,
    dead_store_ids: FxHashSet<StoreId>,
    /// Identities whose every statement stores what its place holds: retired anywhere, a loop
    /// included (each iteration writes back what it just read).
    identity_stores: FxHashSet<StoreId>,
}

impl ForwardPlan {
    /// The plan when no forward is effective: the identity stores alone,
    /// or nothing.
    fn retiring(identity_stores: FxHashSet<StoreId>) -> Option<Self> {
        (!identity_stores.is_empty()).then(|| Self {
            identity_stores,
            ..Self::default()
        })
    }
}

/// Phase 2: [`plan_forwards`], then rewrite.
fn dedup_loads_in_function(
    function: &mut naga::Function,
    types: &naga::UniqueArena<naga::Type>,
    const_literals: &super::const_fold::ConstantLiterals,
    access_lens: &[Option<super::expr_util::IndexBound>],
    uniformity: bool,
) -> bool {
    let Some(plan) = plan_forwards(function, types, const_literals, access_lens, uniformity) else {
        return false;
    };

    // A dead local with an init would still be declared.
    for &lh in &plan.dead_locals {
        function.local_variables[lh].init = None;
    }

    // The retired stores are keyed on their pre-rewrite `(pointer, value)`,
    // so they go before the rewrite touches either.
    drop_retired_stores(&mut function.body, &plan, &function.expressions);

    // `dead_locals` mirrors `backward_only`'s guard; a replaced load's `Emit` slot and name must
    // go with it, or its binding would dangle.
    if !plan.replacements.is_empty() {
        Rewrite {
            map: &plan.replacements,
            backward_only: true,
            retire_replaced: true,
        }
        .apply(function);
    }

    true
}

/// One dominance walk of `function` and the pricing of what it found;
/// `None` when it leaves the body untouched.
fn plan_forwards(
    function: &naga::Function,
    types: &naga::UniqueArena<naga::Type>,
    const_literals: &super::const_fold::ConstantLiterals,
    access_lens: &[Option<super::expr_util::IndexBound>],
    uniformity: bool,
) -> Option<ForwardPlan> {
    let mut fw = Forwards {
        meets: uniformity.then(FxHashSet::default),
        ..Forwards::default()
    };
    let mut cache: ScopedMap<PointerKey, naga::Handle<naga::Expression>> = ScopedMap::new();

    // Inits are const-evaluable (runtime inits lower to Stores), so loads may forward to them,
    // a constructor's included: the emitter binds a repeated one where that is shorter.
    for (lh, lvar) in function.local_variables.iter() {
        if let Some(init) = lvar.init
            && !has_negative_zero_leaf(&function.expressions, init)
        {
            cache.insert(PointerKey::Local(lh), init);
        }
    }

    let scope_idx = ExpressionScopeIndex::build(&function.body, &function.expressions);

    collect_redundant_loads(
        &function.body,
        &function.expressions,
        &scope_idx,
        &mut cache,
        &mut fw,
        false,
        &mut Default::default(),
    );
    let Forwards {
        mut replacements,
        all_loads,
        seeded_by_store,
        stores,
        meets: _,
        restored: _,
    } = fw;
    let identity_stores: FxHashSet<StoreId> = stores
        .iter()
        .filter(|(_, tally)| tally.identity == tally.seen)
        .map(|(&id, _)| id)
        .collect();

    if replacements.is_empty() {
        return ForwardPlan::retiring(identity_stores);
    }

    decline_static_error_forwards(
        &function.expressions,
        types,
        const_literals,
        access_lens,
        &mut replacements,
    );
    decline_sign_sensitive_forwards(
        &function.expressions,
        types,
        const_literals,
        &mut replacements,
    );
    if replacements.is_empty() {
        return ForwardPlan::retiring(identity_stores);
    }

    let mut escaped: HandleSet<naga::LocalVariable> = Default::default();
    let mut partially_stored: HandleSet<naga::LocalVariable> = Default::default();
    collect_escaped_and_partially_stored(
        &function.body,
        &function.expressions,
        &mut escaped,
        &mut partially_stored,
    );

    // Dead: unescaped (a callee reads through the pointer at any time), and every Load rooted at
    // it has an EFFECTIVE replacement, `r < load` (the rewrite skips forward references, so a
    // later-appended target leaves its Load live).  `partially_stored` needs no test: an
    // un-forwarded partial Load already fails.
    let dead_locals: HandleSet<naga::LocalVariable> = all_loads
        .iter()
        .filter(|(lh, loads)| {
            !escaped.contains(*lh)
                && loads
                    .iter()
                    .all(|l| replacements.get(l).is_some_and(|&r| r < *l))
        })
        .map(|(lh, _)| *lh)
        .collect();

    // Pricing: a complex value forwarded into a surviving local's loads inflates the output, so
    // the forward is undone unless it retires the whole local or, by last-store inlining, the
    // seeding Store (every load it seeded effectively replaced, though earlier loads keep the
    // local).  `ExprClass::SIMPLE_FORWARD` values never inflate.

    // Loop-internal Stores are never removal candidates: the back edge
    // reads them.
    let mut loads_per_store: FxHashMap<StoreId, Vec<naga::Handle<naga::Expression>>> =
        Default::default();
    for (&load_h, &(ptr, val, store_in_loop)) in &seeded_by_store {
        if store_in_loop {
            continue;
        }
        loads_per_store.entry((ptr, val)).or_default().push(load_h);
    }

    let undo_candidates: Vec<_> = replacements
        .iter()
        .filter_map(|(&load_h, &replacement_h)| {
            if let naga::Expression::Load { pointer } = &function.expressions[load_h] {
                let local = root_local_var(*pointer, &function.expressions)?;
                if dead_locals.contains(local) {
                    return None;
                }
                // No sign-of-zero test: every seed passed `has_negative_zero_leaf`.
                if ExprClass::node(&function.expressions[replacement_h])
                    .any(ExprClass::SIMPLE_FORWARD)
                {
                    return None;
                }
                Some(load_h)
            } else {
                None
            }
        })
        .collect();

    // A Store retires when whole-variable, its local unescaped and never partially stored (that
    // reads the whole value), every load it seeded effectively replaced, and no live load after.

    let max_live_load_pos = build_max_live_load_positions(&all_loads, &replacements, &scope_idx);
    let mut dead_store_ids: FxHashSet<StoreId> = Default::default();
    for (&store_id, seeded_loads) in &loads_per_store {
        let (store_ptr, _) = store_id;
        if !matches!(
            function.expressions[store_ptr],
            naga::Expression::LocalVariable(_)
        ) {
            continue;
        }
        let local = match root_local_var(store_ptr, &function.expressions) {
            Some(l) => l,
            None => continue,
        };
        if partially_stored.contains(local) {
            continue;
        }
        if escaped.contains(local) {
            continue;
        }
        let all_valid = seeded_loads
            .iter()
            .all(|&load_h| replacements.get(load_h).is_some_and(|&r| r < load_h));
        if !all_valid {
            continue;
        }
        // A later live Load may observe this Store on a path the cache never saw (a loop body
        // after the cache was cleared).  Order is the statement DFS position (arena order breaks
        // once `inlining` appends); live is `r >= load_h`, exact since the rewrite skips forward
        // references.  INVARIANT, with the cache-promotion gate: a Load canonical is never
        // rebound, so a producer Load stays out of `replacements` and keeps its Store alive here.
        // A Store with no position is kept.
        let Some(store_pos) = scope_idx.store_position(store_id) else {
            continue;
        };
        let has_later_live_load = max_live_load_pos
            .get(local)
            .is_some_and(|&max_pos| max_pos > store_pos);
        if has_later_live_load {
            continue;
        }
        dead_store_ids.insert(store_id);
    }

    for h in undo_candidates {
        if let Some(&(ptr, val, _in_loop)) = seeded_by_store.get(h)
            && dead_store_ids.contains(&(ptr, val))
        {
            continue;
        }
        replacements.remove(h);
    }

    // An undone forward resurrects a load that would read the zero-init if its Store went:
    // re-judge `dead_store_ids` against the post-undo maxima.
    let max_live_load_pos = build_max_live_load_positions(&all_loads, &replacements, &scope_idx);
    dead_store_ids.retain(|&store_id| {
        let (store_ptr, _) = store_id;
        // A lookup miss keeps the Store.
        let Some(local) = root_local_var(store_ptr, &function.expressions) else {
            return false;
        };
        let Some(store_pos) = scope_idx.store_position(store_id) else {
            return false;
        };
        let regained_live_load = max_live_load_pos
            .get(local)
            .is_some_and(|&max_pos| max_pos > store_pos);
        !regained_live_load
    });

    // Undo may have emptied the map; a reported change would block convergence.
    if replacements.is_empty() {
        return ForwardPlan::retiring(identity_stores);
    }

    // Load-to-Load dedup on a store-forwarded canonical creates chains;
    // the arena walk resolves one level.
    flatten_replacement_chains(&mut replacements);

    // Keep only forwards effective at EVERY use: the rewrite maps a use only where
    // `target < use`, and a use outranks its load, so `target < load` is exact.  A trailing target
    // (an init `inlining` appended) applies nowhere; kept, it would retire the load's `let` while
    // its uses read the bare, possibly since-mutated load (past a loop `break_if`), and report a
    // change every sweep.
    replacements.retain(|load, target| *target < *load);
    if replacements.is_empty() {
        return ForwardPlan::retiring(identity_stores);
    }

    Some(ForwardPlan {
        replacements,
        dead_locals,
        dead_store_ids,
        identity_stores,
    })
}

/// `None` for anything but a local or a depth-1 `AccessIndex` / `Access`
/// on one; deeper chains and non-local roots are never forwarded.
fn get_pointer_key(
    expressions: &naga::Arena<naga::Expression>,
    pointer_handle: naga::Handle<naga::Expression>,
) -> Option<PointerKey> {
    match &expressions[pointer_handle] {
        naga::Expression::LocalVariable(local) => Some(PointerKey::Local(*local)),
        naga::Expression::AccessIndex { base, index } => {
            if let naga::Expression::LocalVariable(local) = &expressions[*base] {
                Some(PointerKey::LocalField(*local, *index))
            } else {
                None
            }
        }
        naga::Expression::Access { base, index } => {
            if let naga::Expression::LocalVariable(local) = &expressions[*base] {
                Some(PointerKey::LocalDynamic(*local, *index))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Per local, the maximum DFS position of a live load (no effective replacement `r < load_h`), so
/// each Store's later-live-load test is O(1).
fn build_max_live_load_positions(
    all_loads: &HandleMap<naga::LocalVariable, Vec<naga::Handle<naga::Expression>>>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    scope_idx: &ExpressionScopeIndex<'_>,
) -> HandleMap<naga::LocalVariable, u32> {
    let mut max_pos = HandleMap::default();
    for (&local, loads) in all_loads {
        for &load_h in loads {
            let live = replacements.get(load_h).is_none_or(|&r| r >= load_h);
            if live && let Some(pos) = scope_idx.handle_position(load_h) {
                max_pos
                    .entry(local)
                    .and_modify(|m: &mut u32| *m = (*m).max(pos))
                    .or_insert(pos);
            }
        }
    }
    max_pos
}

/// Ceiling on a store-seeded value's effective (post-forwarding) tree depth.  Forwarding a value
/// that absorbed the previous store's tree grows a flat reassignment chain (`a = a*2.0+1.0;`
/// repeated) into an unbounded tree that ships in the OUTPUT and overflows every recursive
/// consumer: `render_depth`, naga's writer, the wasm stack the CLI's big-stack worker does not
/// cover.  Far above hand-written depth, far below any consumer's budget.
const SUBSTITUTION_DEPTH_CAP: u32 = 128;

/// Depth of `value` read through `replacements`: a forwarded `Load` counts as its replacement's
/// tree, an un-forwarded one as its pointer chain, whose subscripts can absorb a previous
/// iteration's tree (`x = a[x & 3] + 1;`).  BFS saturating at `cap + 1`; its shared visited set
/// yields SHORTEST-path depth, under-counting a diamond, which forwarding never synthesises
/// (re-absorption grows both paths in lockstep) and the naga parser bounds in the input.
fn effective_forwarded_depth(
    value: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    replacements: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    cap: u32,
) -> u32 {
    let mut frontier = vec![value];
    let mut next = Vec::new();
    let mut seen = HandleSet::default();
    let mut budget = 8192usize;
    let mut depth = 0u32;
    while !frontier.is_empty() {
        depth += 1;
        if depth > cap {
            return depth;
        }
        for handle in frontier.drain(..) {
            if !seen.insert(handle) {
                continue;
            }
            budget -= 1;
            if budget == 0 {
                return cap + 1;
            }
            match &expressions[handle] {
                naga::Expression::Load { pointer } => {
                    if let Some(&replacement) = replacements.get(handle) {
                        next.push(replacement);
                    } else {
                        next.push(*pointer);
                    }
                }
                expr => visit_expression_children(expr, |child| next.push(child)),
            }
        }
        std::mem::swap(&mut frontier, &mut next);
    }
    depth
}

/// Locals whose pointer reaches a callee (`escaped`) and locals with
/// field / index writes (`partially_stored`), in one walk.
fn collect_escaped_and_partially_stored(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    escaped: &mut HandleSet<naga::LocalVariable>,
    partially_stored: &mut HandleSet<naga::LocalVariable>,
) {
    for_each_statement(block, &mut |stmt| match stmt {
        naga::Statement::Store { pointer, .. } => {
            if !matches!(expressions[*pointer], naga::Expression::LocalVariable(_))
                && let Some(local) = root_local_var(*pointer, expressions)
            {
                partially_stored.insert(local);
            }
        }
        // A cooperative write covers only part of the local; `target` is
        // the source value.
        naga::Statement::CooperativeStore { data, .. } => {
            if let Some(local) = root_local_var(data.pointer, expressions) {
                partially_stored.insert(local);
            }
        }
        // A callee (`Call`, `traceRay` payload) or the ray-query or hit-object
        // runtime may read or write through the pointer later; an atomic
        // pointer lands here too but never roots at a function local.
        other => visit_statement_write_pointers(other, &mut |p| {
            if let Some(local) = root_local_var(p, expressions) {
                escaped.insert(local);
            }
        }),
    });
}

#[cfg(test)]
fn count_local_stores(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
) -> HandleMap<naga::LocalVariable, usize> {
    let mut counts = Default::default();
    count_stores_recursive(block, expressions, &mut counts);
    counts
}

#[cfg(test)]
fn count_stores_recursive(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    counts: &mut HandleMap<naga::LocalVariable, usize>,
) {
    for stmt in block {
        match stmt {
            naga::Statement::Store { pointer, .. } => {
                if let Some(lh) = root_local_var(*pointer, expressions) {
                    *counts.entry(lh).or_insert(0) += 1;
                }
            }
            naga::Statement::Atomic { pointer, .. } => {
                if let Some(lh) = root_local_var(*pointer, expressions) {
                    *counts.entry(lh).or_insert(0) += 1;
                }
            }
            naga::Statement::RayQuery { query, .. } => {
                if let Some(lh) = root_local_var(*query, expressions) {
                    *counts.entry(lh).or_insert(0) += 1;
                }
            }
            _ => {}
        }
        for nested in nested_blocks(stmt) {
            count_stores_recursive(nested, expressions, counts);
        }
    }
}

/// Records a branch meet's entry in [`Forwards::meets`] when the rule is
/// on.
fn note_meet(fw: &mut Forwards, key: &PointerKey, value: naga::Handle<naga::Expression>) {
    let value = follow(&fw.replacements, value);
    if let Some(meets) = fw.meets.as_mut() {
        meets.insert((key.clone(), value));
    }
}

/// Records a meet for every place `cache` holds of a local an arm just re-stored with its held
/// value (`Forwards::restored` from `mark`).  That store writes nothing, but it survives while a
/// real write shares its identity, and tint then reads the whole local as written under the
/// branch's condition: a value-equal store after the branch is what makes it uniform again.
fn note_restored(
    fw: &mut Forwards,
    cache: &ScopedMap<PointerKey, naga::Handle<naga::Expression>>,
    mark: usize,
) {
    if fw.restored.len() == mark {
        return;
    }
    let locals: HandleSet<naga::LocalVariable> = fw.restored[mark..].iter().copied().collect();
    for (key, &value) in cache.as_map() {
        if pointer_key_involves_any_local(key, &locals) {
            note_meet(fw, key, value);
        }
    }
}

/// Dominance-aware walker: threads `cache` (`PointerKey` -> canonical value) through the statement
/// tree, accumulating into `fw`.  Each arm of a boundary starts from the pre-boundary state and
/// rolls back; then every local written in ANY arm is invalidated (logged, so an outer rollback
/// undoes it) but for the entries a total branch's arms agree on.  A loop's body and continuing
/// each start from an empty cache: an iteration cannot rely on pre-loop values, nor post-loop code
/// on in-loop ones.  `modified_out` receives every local `block` may write, collected in the walk.
fn collect_redundant_loads<'body>(
    block: &'body naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    scope_idx: &ExpressionScopeIndex<'body>,
    cache: &mut ScopedMap<PointerKey, naga::Handle<naga::Expression>>,
    fw: &mut Forwards,
    in_loop: bool,
    modified_out: &mut HandleSet<naga::LocalVariable>,
) {
    // Store-seeded keys -> their Store; block-local, so a plain map rather than a `ScopedMap`.
    let mut store_source: FxHashMap<PointerKey, StoreInfo> = Default::default();
    for statement in block {
        match statement {
            naga::Statement::Emit(range) => {
                for handle in range.clone() {
                    let naga::Expression::Load { pointer } = &expressions[handle] else {
                        // A cooperative load reads through its pointer like a
                        // `Load` but is never forwarded: it only keeps the
                        // local's stores alive.
                        if let naga::Expression::CooperativeLoad { data, .. } = &expressions[handle]
                            && let Some(local) = root_local_var(data.pointer, expressions)
                        {
                            fw.all_loads.entry(local).or_default().push(handle);
                        }
                        continue;
                    };
                    // Every rooted load feeds the liveness census, even a depth>=2 chain
                    // (`e.a.x`) `get_pointer_key` cannot forward, or its local could be judged
                    // dead and the load left reading the zero-default.
                    if let Some(local) = root_local_var(*pointer, expressions) {
                        fw.all_loads.entry(local).or_default().push(handle);
                    }
                    if let Some(key) = get_pointer_key(expressions, *pointer) {
                        if let Some(&canonical) = cache.get(&key) {
                            fw.replacements.insert(handle, canonical);
                            if let Some(&store_id) = store_source.get(&key) {
                                fw.seeded_by_store.insert(handle, store_id);
                            }
                            // Promote the cache to this Load, so later loads chain through a
                            // surviving `Emit`, unless the canonical IS a Load.  INVARIANT,
                            // with the later-live-load guard: a producer Load stays the
                            // canonical, out of `replacements`, or its Store is judged dead
                            // across a loop / branch boundary that cleared the cache.
                            if !matches!(expressions[canonical], naga::Expression::Load { .. }) {
                                cache.insert(key, handle);
                            }
                        } else {
                            cache.insert(key, handle);
                        }
                    }
                }
            }
            naga::Statement::Store { pointer, value } => {
                let tally = fw.stores.entry((*pointer, *value)).or_default();
                tally.seen += 1;
                let Some(local) = root_local_var(*pointer, expressions) else {
                    continue;
                };
                let key = get_pointer_key(expressions, *pointer);
                // A store of the value its place holds writes nothing: the cache stands, the
                // local is not modified, and the identity retires once all its statements prove
                // the same.  Compared through `follow`: a handle and its canonical are one value
                // whether or not the forward is applied.
                if let Some(key) = &key
                    && let Some(&held) = cache.get(key)
                    && let held = follow(&fw.replacements, held)
                    && held == follow(&fw.replacements, *value)
                    && !fw
                        .meets
                        .as_ref()
                        .is_some_and(|meets| meets.contains(&(key.clone(), held)))
                {
                    tally.identity += 1;
                    if fw.meets.is_some() {
                        fw.restored.push(local);
                    }
                    continue;
                }
                modified_out.insert(local);
                invalidate_cache_for_local(cache, local);
                invalidate_store_source_for_local(&mut store_source, local);
                // Seed with the stored value (pricing undoes complex forwards later); a value
                // deeper than `SUBSTITUTION_DEPTH_CAP` stays unseeded, so later loads read the
                // variable.
                if let Some(key) = key {
                    let resolved = follow(&fw.replacements, *value);
                    if effective_forwarded_depth(
                        resolved,
                        expressions,
                        &fw.replacements,
                        SUBSTITUTION_DEPTH_CAP,
                    ) <= SUBSTITUTION_DEPTH_CAP
                        && !has_negative_zero_leaf(expressions, resolved)
                    {
                        cache.insert(key.clone(), resolved);
                        store_source.insert(key, (*pointer, *value, in_loop));
                    }
                }
            }
            naga::Statement::Block(inner) => {
                // A nested `{ }` is a lexical scope in the output: a handle `let`-bound inside it
                // is out of scope after it, so `carry` keeps only values from outside it or
                // pre-emit ones (by statement position: this pass appends no expressions, so an
                // arena-index highwater would test nothing).  The rollback resurrects pre-block
                // entries the block made stale, init seeds included: `block_modified` invalidates
                // them, or a later `Load(F)` forwards to the init and drops the block's `F |= X`.
                let cp_pre_block = cache.checkpoint();

                // Own set: invalidate the block's writes, not siblings' in `modified_out`.
                let mut block_modified = Default::default();
                collect_redundant_loads(
                    inner,
                    expressions,
                    scope_idx,
                    cache,
                    fw,
                    in_loop,
                    &mut block_modified,
                );

                let carry: Vec<(PointerKey, naga::Handle<naga::Expression>)> = cache
                    .as_map()
                    .iter()
                    .filter(|(_, v)| {
                        !scope_idx.is_in_subtree(inner, **v) || expressions[**v].needs_pre_emit()
                    })
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                cache.rollback_to(cp_pre_block);

                for local in &block_modified {
                    invalidate_cache_for_local(cache, *local);
                }
                for (k, v) in carry {
                    cache.insert(k, v);
                }

                modified_out.extend(block_modified);
            }
            naga::Statement::If { accept, reject, .. } => {
                let cp_pre_if = cache.checkpoint();
                let restored_mark = fw.restored.len();

                // A handle `let`-bound inside a branch is out of scope after
                // the if; pre-emit values are in scope everywhere.
                let in_branches = |v: naga::Handle<naga::Expression>| {
                    scope_idx.is_in_subtree(accept, v) || scope_idx.is_in_subtree(reject, v)
                };

                let mut accept_modified = Default::default();
                collect_redundant_loads(
                    accept,
                    expressions,
                    scope_idx,
                    cache,
                    fw,
                    in_loop,
                    &mut accept_modified,
                );
                // Meet candidates: keys `accept` modified, at its final value; a key only
                // `reject` re-stored merely cache-misses later.
                let mut meet: FxHashMap<PointerKey, naga::Handle<naga::Expression>> = cache
                    .as_map()
                    .iter()
                    .filter(|(k, _)| pointer_key_involves_any_local(k, &accept_modified))
                    .filter(|(_, v)| !in_branches(**v) || expressions[**v].needs_pre_emit())
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                cache.rollback_to(cp_pre_if);

                let mut reject_modified = Default::default();
                collect_redundant_loads(
                    reject,
                    expressions,
                    scope_idx,
                    cache,
                    fw,
                    in_loop,
                    &mut reject_modified,
                );
                meet.retain(|k, v| cache.get(k) == Some(v));
                cache.rollback_to(cp_pre_if);

                // `union`, not `chain`: each invalidation is a full cache
                // scan.
                for local in accept_modified.union(&reject_modified) {
                    invalidate_cache_for_local(cache, *local);
                }

                // `if/else` is total, so an entry both arms end with is sound after it; an arm
                // that exits early is harmless, as only paths falling through the `if` read it.
                for (k, v) in meet {
                    note_meet(fw, &k, v);
                    cache.insert(k, v);
                }
                note_restored(fw, cache, restored_mark);

                modified_out.extend(accept_modified);
                modified_out.extend(reject_modified);
            }
            naga::Statement::Switch { cases, .. } => {
                let cp_pre_switch = cache.checkpoint();
                let restored_mark = fw.restored.len();
                let in_cases = |v: naga::Handle<naga::Expression>| {
                    cases
                        .iter()
                        .any(|case| scope_idx.is_in_subtree(&case.body, v))
                };

                // The meet needs one case per path and fall-off as the only exit: a `Default`, no
                // `fall_through` (a case's final state would hold later cases' writes), and no
                // bare `break`, which leaves with the PRE-break state: the SPIR-V structurizer's
                // `switch(0u){default:{if(c){x=1;break;} x=2;}}` exits with x=1, not the meet's.
                let has_default = cases
                    .iter()
                    .any(|c| matches!(c.value, naga::SwitchValue::Default));
                let any_fallthrough = cases.iter().any(|c| c.fall_through);
                let any_switch_break = cases
                    .iter()
                    .any(|c| crate::passes::dead_branch::contains_bare_break(&c.body));
                let meet_applicable = has_default && !any_fallthrough && !any_switch_break;

                let mut total_modified: HandleSet<naga::LocalVariable> = Default::default();
                let mut meet: Option<FxHashMap<PointerKey, naga::Handle<naga::Expression>>> = None;
                for case in cases {
                    let mut case_modified = Default::default();
                    collect_redundant_loads(
                        &case.body,
                        expressions,
                        scope_idx,
                        cache,
                        fw,
                        in_loop,
                        &mut case_modified,
                    );
                    if meet_applicable {
                        match meet.as_mut() {
                            None => {
                                // First case: candidates as in `If`; later
                                // cases intersect in place.
                                let initial: FxHashMap<_, _> = cache
                                    .as_map()
                                    .iter()
                                    .filter(|(k, _)| {
                                        pointer_key_involves_any_local(k, &case_modified)
                                    })
                                    .filter(|(_, v)| {
                                        !in_cases(**v) || expressions[**v].needs_pre_emit()
                                    })
                                    .map(|(k, &v)| (k.clone(), v))
                                    .collect();
                                meet = Some(initial);
                            }
                            Some(m) => {
                                // No scope filter: survivors of the first-case
                                // filter already live outside every case body.
                                m.retain(|k, v| cache.get(k) == Some(v));
                            }
                        }
                    }
                    cache.rollback_to(cp_pre_switch);
                    total_modified.extend(case_modified);
                }

                for local in &total_modified {
                    invalidate_cache_for_local(cache, *local);
                }

                if let Some(m) = meet {
                    // Bare breaks excluded, the other exits (`Return`, `Continue`; `Kill` is none)
                    // skip post-switch code: every path reaching it fell off a case end.
                    for (k, v) in m {
                        note_meet(fw, &k, v);
                        cache.insert(k, v);
                    }
                }
                note_restored(fw, cache, restored_mark);

                modified_out.extend(total_modified);
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                let cp_pre_loop = cache.checkpoint();
                cache.drain_logged();
                let cp_empty = cache.checkpoint();

                let mut loop_modified = Default::default();
                collect_redundant_loads(
                    body,
                    expressions,
                    scope_idx,
                    cache,
                    fw,
                    true,
                    &mut loop_modified,
                );
                cache.rollback_to(cp_empty);

                collect_redundant_loads(
                    continuing,
                    expressions,
                    scope_idx,
                    cache,
                    fw,
                    true,
                    &mut loop_modified,
                );
                cache.rollback_to(cp_pre_loop);

                for local in &loop_modified {
                    invalidate_cache_for_local(cache, *local);
                }

                modified_out.extend(loop_modified);
            }
            // A callee / atomic / ray / cooperative write: `store_source` goes with `cache`, or a
            // stale entry outliving a cache miss mis-classifies its Store's forwarded loads.
            other => visit_statement_write_pointers(other, &mut |p| {
                if let Some(local) = root_local_var(p, expressions) {
                    modified_out.insert(local);
                    invalidate_cache_for_local(cache, local);
                    invalidate_store_source_for_local(&mut store_source, local);
                }
            }),
        }
    }
}

fn invalidate_cache_for_local(
    cache: &mut ScopedMap<PointerKey, naga::Handle<naga::Expression>>,
    local: naga::Handle<naga::LocalVariable>,
) {
    cache.retain_logged(|k, _| match k {
        PointerKey::Local(l) | PointerKey::LocalField(l, _) | PointerKey::LocalDynamic(l, _) => {
            *l != local
        }
    });
}

/// Must stay in lockstep with `invalidate_cache_for_local`; the
/// exhaustive match makes a new `PointerKey` variant trip every site.
fn invalidate_store_source_for_local(
    store_source: &mut FxHashMap<PointerKey, StoreInfo>,
    local: naga::Handle<naga::LocalVariable>,
) {
    store_source.retain(|key, _| match key {
        PointerKey::Local(l) | PointerKey::LocalField(l, _) | PointerKey::LocalDynamic(l, _) => {
            *l != local
        }
    });
}

fn pointer_key_involves_any_local(
    key: &PointerKey,
    locals: &HandleSet<naga::LocalVariable>,
) -> bool {
    match key {
        PointerKey::Local(l) | PointerKey::LocalField(l, _) | PointerKey::LocalDynamic(l, _) => {
            locals.contains(l)
        }
    }
}

#[cfg(test)]
fn locals_passed_by_pointer(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
) -> HandleSet<naga::LocalVariable> {
    let mut escaped = Default::default();
    collect_escaped_locals(block, expressions, &mut escaped);
    escaped
}

#[cfg(test)]
fn collect_escaped_locals(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    escaped: &mut HandleSet<naga::LocalVariable>,
) {
    for stmt in block {
        match stmt {
            naga::Statement::Call { arguments, .. } => {
                for &arg in arguments {
                    if let Some(local) = root_local_var(arg, expressions) {
                        escaped.insert(local);
                    }
                }
            }
            naga::Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                payload,
                ..
            }) => {
                if let Some(local) = root_local_var(*payload, expressions) {
                    escaped.insert(local);
                }
            }
            naga::Statement::CooperativeStore { data, .. } => {
                if let Some(local) = root_local_var(data.pointer, expressions) {
                    escaped.insert(local);
                }
            }
            naga::Statement::RayQuery { query, .. } => {
                if let Some(local) = root_local_var(*query, expressions) {
                    escaped.insert(local);
                }
            }
            _ => {}
        }
        for nested in nested_blocks(stmt) {
            collect_escaped_locals(nested, expressions, escaped);
        }
    }
}

/// Locals any statement in `block` may write.
pub(crate) fn collect_modified_locals(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    modified: &mut HandleSet<naga::LocalVariable>,
) {
    for_each_statement(block, &mut |stmt| {
        visit_statement_write_pointers(stmt, &mut |p| {
            if let Some(lh) = root_local_var(p, expressions) {
                modified.insert(lh);
            }
        });
    });
}

// MARK: Replacement application

/// Drop the stores the plan retired: every store to a dead local, the identity stores anywhere
/// (every statement of the identity was judged one), and the dead `(pointer, value)` stores
/// outside loops only: an in-loop Store can share a retired identity (`x = e` before and inside
/// the loop), and the back edge reads it.
fn drop_retired_stores(
    block: &mut naga::Block,
    plan: &ForwardPlan,
    expressions: &naga::Arena<naga::Expression>,
) {
    rewrite_block(
        block,
        Scope::default(),
        &mut |statement, span, out, scope| {
            if let naga::Statement::Store { pointer, value } = &statement {
                let id = (*pointer, *value);
                if plan.identity_stores.contains(&id) {
                    return;
                }
                if let Some(lh) = root_local_var(*pointer, expressions)
                    && plan.dead_locals.contains(lh)
                {
                    return;
                }
                if !scope.in_loop() && plan.dead_store_ids.contains(&id) {
                    return;
                }
            }
            out.push(statement, span);
        },
    );
}

// MARK: Tests

#[cfg(test)]
#[path = "load_dedup_tests.rs"]
mod tests;
