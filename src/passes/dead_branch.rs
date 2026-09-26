//! Dead-branch elimination, five phases per function in this order:
//!
//! 1. Short-circuit re-sugaring folds the `if/else store` shapes naga's WGSL front-end emits for
//!    `&&` / `||` back into `LogicalAnd` / `LogicalOr`; first, as the later phases destroy the
//!    shape it matches.
//! 2. Register promotion (`forward_single_store_locals`) forwards a same-block single-store /
//!    single-load local to its value, which makes the re-sugar + const-fold collapse idempotent.
//! 3. Redundant else-store elimination drops stores of the literal the variable already holds on
//!    that branch.
//! 4. Constant-condition and structural cleanup (`eliminate_dead_branches`).
//! 5. Trailing return merging (`merge_trailing_returns`): `if c { return a; } return b;` with pure
//!    arms becomes `return select(b, a, c);`.
//!
//! A void function's tail is normalised first (`strip_tail_void_returns`): else-elision would
//! otherwise turn `if c { A; return; } else { B; return; }` into `if c { A; return; } B; return;`,
//! a guard the strip folds back.  Every fold that could delete, or by splicing a
//! never-falls-through arm make unreachable, what tint credits as a loop's only exit is guarded
//! (`contains_return`, `splice_loses_tint_loop_exit`).  Branch flipping (`if c {} else { x; }` ->
//! `if !c { x; }`) is the generator's, at emit time.

use rustc_hash::FxHashMap;

use super::expr_util::{
    RefCount, has_negative_zero_leaf, is_bool_false, is_bool_true, is_expensive_expr,
    is_uniformity_constrained_expr, literal_bit_eq, root_local_var,
};
use crate::analysis::ExprClass;
use crate::error::Error;
use crate::ir::rewrite::{Rewrite, rewrite_block};
use crate::ir::visit::{Scope, contains_return, nested_blocks};
use crate::pipeline::{Pass, PassContext};

/// Match a re-sugar accept arm `[Emit..] Store` (`{ let _e = a < b; d = _e; }`); the store's
/// `(pointer, value)`.  The fold hoists the `Emit`s into the parent block, unconditional in the
/// IR: sound, since `Emit` expressions have no effects (effectful constructs are statements,
/// rejected here), WGSL never traps on an out-of-range index, the operator discards the value
/// when the guard fails, and leaving a conditional only reduces non-uniformity.  On the GPU a
/// single-reference expression is forwarded into the right operand, guarded again, but a `let`
/// ahead of the operator runs unguarded: the fold declines where that `let` would hold an
/// [`is_expensive_expr`] ([`hoisted_fetch_stays_unconditional`]).
fn store_with_leading_emits(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    counts: &[RefCount],
) -> Option<(
    naga::Handle<naga::Expression>,
    naga::Handle<naga::Expression>,
)> {
    let mut store = None;
    let mut hoisted = Vec::new();
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Emit(range) => {
                if store.is_some() {
                    return None;
                }
                hoisted.extend(range.clone());
            }
            naga::Statement::Store { pointer, value } => {
                if store.is_some() {
                    return None;
                }
                store = Some((*pointer, *value));
            }
            _ => return None,
        }
    }
    if hoisted_fetch_stays_unconditional(&hoisted, expressions, counts) {
        return None;
    }
    store
}

/// The emitter would run a fetch among `hoisted` ahead of the operator: an
/// [`is_uniformity_constrained_expr`] binds at its `Emit` whatever its count, and an expression
/// with a second reference binds with every single-reference operand of the range inline in its
/// `let`.  The walk mirrors the emitter's `cone_repeats_work`: through single-reference operands
/// only, a multi-reference one being a binding judged as itself.
fn hoisted_fetch_stays_unconditional(
    hoisted: &[naga::Handle<naga::Expression>],
    expressions: &naga::Arena<naga::Expression>,
    counts: &[RefCount],
) -> bool {
    let count = |h: naga::Handle<naga::Expression>| counts.get(h.index()).copied().unwrap_or(0);
    let in_range: HandleSet<naga::Expression> = hoisted.iter().copied().collect();
    hoisted.iter().any(|&h| {
        if is_uniformity_constrained_expr(&expressions[h]) {
            return true;
        }
        if count(h) < 2 {
            return false;
        }
        let mut stack = vec![h];
        while let Some(e) = stack.pop() {
            if is_expensive_expr(&expressions[e]) {
                return true;
            }
            crate::ir::visit::visit_expression_children(&expressions[e], |c| {
                if in_range.contains(c) && count(c) == 1 {
                    stack.push(c);
                }
            });
        }
        false
    })
}

/// The re-sugar skips a constant-`bool` guard: phase 4 removes that `if` outright, and
/// `d = false && x` would block it, possibly keeping a dead loop gated on a zero-init bool.
fn is_const_bool(
    cond: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    matches!(
        expressions[cond],
        naga::Expression::Literal(naga::Literal::Bool(_))
    )
}

/// Hoist a matched accept arm's `Emit`s into the parent block, dropping its
/// `Store` (its value is now the operator's right operand).
fn hoist_leading_emits(rebuilt: &mut naga::Block, accept: naga::Block) {
    for (stmt, span) in accept.span_into_iter() {
        if matches!(stmt, naga::Statement::Emit(_)) {
            rebuilt.push(stmt, span);
        }
    }
}

// MARK: Single-store local forwarding (register promotion)

/// Forward a local with one whole-variable store, one load and no initialiser
/// (`var t; t = E; use(t)`): the load is redirected to `E` and the store dropped.  This collapses
/// the re-sugar chain `t1 = a && b; t2 = t1 && c; if t2` to `if (a && b && c)` and makes the
/// re-sugar idempotent: a re-parse re-lowers to single-use temps that fold straight back.
///
/// Sound: the reference census is exhaustive (built from the canonical handle visitors, so a
/// missed reference kind fails `total_refs == 2` and bails), and the store and the load's
/// materialising `Emit` are top-level statements of the SAME block, store first, so the load
/// never sees a pre-store value.  `E`'s `Emit` stays put, and the generator's `must_bind` still
/// guards load-versus-write hazards when it inlines `E`.  A static-error or sign-sensitive slot
/// answers to `load_dedup`'s gates ([`super::load_dedup::decline_static_error_forwards`],
/// [`super::load_dedup::decline_sign_sensitive_forwards`]); a declined load keeps its store.  The
/// dead `var t` and orphaned `Load(t)` are left to normalization.
fn forward_single_store_locals(
    function: &mut naga::Function,
    types: &naga::UniqueArena<naga::Type>,
    const_literals: &HandleMap<naga::Constant, naga::Literal>,
    access_lens: &[Option<super::expr_util::IndexBound>],
) -> bool {
    let nlocals = function.local_variables.len();
    if nlocals == 0 {
        return false;
    }

    let mut total_refs = vec![0u32; nlocals];
    let mut whole_stores = vec![0u32; nlocals];
    let mut store_value: Vec<Option<naga::Handle<naga::Expression>>> = vec![None; nlocals];
    let mut load_count = vec![0usize; nlocals];
    // Lowest-indexed EXPRESSION consuming each handle: forwarding a load to a value appended
    // behind a consumer makes a forward reference naga rejects (statement consumers rely on the
    // store-before-load-`Emit` gate).
    let mut min_consumer = vec![u32::MAX; function.expressions.len()];
    {
        let exprs = &function.expressions;
        let local_index = |h: naga::Handle<naga::Expression>| -> Option<usize> {
            match exprs[h] {
                naga::Expression::LocalVariable(l) => Some(l.index()),
                _ => None,
            }
        };
        for (hc, expr) in exprs.iter() {
            if let naga::Expression::Load { pointer } = expr
                && let Some(t) = local_index(*pointer)
            {
                load_count[t] += 1;
            }
            crate::ir::visit::visit_expression_children(expr, |child| {
                if let Some(t) = local_index(child) {
                    total_refs[t] += 1;
                }
                let slot = &mut min_consumer[child.index()];
                *slot = (*slot).min(hc.index() as u32);
            });
        }
        crate::ir::visit::visit_block_expression_handles(&function.body, false, &mut |h| {
            if let Some(t) = local_index(h) {
                total_refs[t] += 1;
            }
        });
        count_whole_stores(&function.body, exprs, &mut whole_stores, &mut store_value);
    }

    let mut candidate = vec![false; nlocals];
    for (lh, lvar) in function.local_variables.iter() {
        let t = lh.index();
        // One load only: forwarding then inlines `E` at a single site and
        // always shrinks; a multi-load forward could duplicate `E`.
        if whole_stores[t] == 1
            && load_count[t] == 1
            && total_refs[t] as usize == 2
            && lvar.init.is_none()
            && !store_value[t].is_some_and(|v| has_negative_zero_leaf(&function.expressions, v))
        {
            candidate[t] = true;
        }
    }
    if !candidate.iter().any(|&c| c) {
        return false;
    }

    let mut redirects: HandleMap<naga::Expression, naga::Handle<naga::Expression>> =
        Default::default();
    let mut remove_store = vec![false; nlocals];
    let census = ForwardCensus {
        candidate: &candidate,
        load_count: &load_count,
        store_value: &store_value,
        min_consumer: &min_consumer,
    };
    let mut scan = ForwardScan {
        store_idx: vec![None; nlocals],
        found: vec![Vec::new(); nlocals],
        counted: HandleSet::default(),
    };
    collect_forwards(
        &function.body,
        &function.expressions,
        &census,
        &mut scan,
        &mut redirects,
        &mut remove_store,
    );
    let declined = super::load_dedup::decline_static_error_forwards(
        &function.expressions,
        types,
        const_literals,
        access_lens,
        &mut redirects,
    )
    .into_iter()
    .chain(super::load_dedup::decline_sign_sensitive_forwards(
        &function.expressions,
        types,
        const_literals,
        &mut redirects,
    ));
    for handle in declined {
        if let naga::Expression::Load { pointer } = function.expressions[handle]
            && let naga::Expression::LocalVariable(l) = function.expressions[pointer]
        {
            remove_store[l.index()] = false;
        }
    }
    if redirects.is_empty() {
        return false;
    }

    Rewrite {
        map: &redirects,
        backward_only: false,
        retire_replaced: false,
    }
    .apply(function);
    remove_forwarded_stores(&mut function.body, &function.expressions, &remove_store);
    true
}

fn count_whole_stores(
    block: &naga::Block,
    exprs: &naga::Arena<naga::Expression>,
    whole_stores: &mut [u32],
    store_value: &mut [Option<naga::Handle<naga::Expression>>],
) {
    crate::ir::visit::for_each_statement(block, &mut |stmt| {
        if let naga::Statement::Store { pointer, value } = stmt
            && let naga::Expression::LocalVariable(l) = exprs[*pointer]
        {
            whole_stores[l.index()] += 1;
            store_value[l.index()] = Some(*value);
        }
    });
}

struct ForwardCensus<'a> {
    candidate: &'a [bool],
    load_count: &'a [usize],
    store_value: &'a [Option<naga::Handle<naga::Expression>>],
    min_consumer: &'a [u32],
}

/// `value` is a bare load of another candidate (`var t = c;`): forwarding both in one sweep
/// chains `Load(t) -> Load(c) -> E_c`, which the non-transitive rewrite cannot follow, leaving
/// `Load(t)` on the orphaned `Load(c)`, which reads zero-init once `c`'s store goes.  Such a `t`
/// waits a sweep.
fn is_candidate_copy(
    value: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    candidate: &[bool],
) -> bool {
    matches!(
        expressions[value],
        naga::Expression::Load { pointer }
            if matches!(
                expressions[pointer],
                naga::Expression::LocalVariable(c) if candidate[c.index()]
            )
    )
}

/// [`collect_forwards`]' per-local scratch, sized once per function and wiped per block over the
/// locals it stored: a candidate's store position in the block, the loads after it, and every
/// load a block already claimed.
struct ForwardScan {
    store_idx: Vec<Option<usize>>,
    found: Vec<Vec<naga::Handle<naga::Expression>>>,
    counted: HandleSet<naga::Expression>,
}

/// Per block, redirect a candidate's loads to its stored value when the store
/// and the materialising `Emit` of every load are top-level statements of
/// THIS block, store first.
fn collect_forwards(
    block: &naga::Block,
    exprs: &naga::Arena<naga::Expression>,
    census: &ForwardCensus<'_>,
    scan: &mut ForwardScan,
    redirects: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    remove_store: &mut [bool],
) {
    let mut stored: Vec<usize> = Vec::new();
    for (i, stmt) in block.iter().enumerate() {
        if let naga::Statement::Store { pointer, .. } = stmt
            && let naga::Expression::LocalVariable(l) = exprs[*pointer]
            && census.candidate[l.index()]
        {
            if scan.store_idx[l.index()].is_none() {
                stored.push(l.index());
            }
            scan.store_idx[l.index()] = Some(i);
        }
    }
    // Key on the load's MATERIALISATION (its `Emit`), never a consumer: `let snap = t; t = E;
    // use(snap)` emits `Load(t)` before the store and consumes it after.  Only this block's own
    // `Emit`s count, so a load in a nested loop / if never matches an enclosing store (folding a
    // loop-invariant into a guard can expose an infinite loop tint rejects).  `counted`, shared
    // with the nested walks, rejects a repeated handle and keeps the count below exact.
    for (i, stmt) in block.iter().enumerate() {
        let naga::Statement::Emit(range) = stmt else {
            continue;
        };
        for h in range.clone() {
            if let naga::Expression::Load { pointer } = exprs[h]
                && let naga::Expression::LocalVariable(l) = exprs[pointer]
                && let Some(si) = scan.store_idx[l.index()]
                && i > si
                && scan.counted.insert(h)
            {
                scan.found[l.index()].push(h);
            }
        }
    }
    for &t in &stored {
        let loads_here = &scan.found[t];
        if loads_here.len() == census.load_count[t]
            && census.load_count[t] > 0
            && let Some(e) = census.store_value[t]
            && loads_here
                .iter()
                .all(|&lh| (e.index() as u32) < census.min_consumer[lh.index()])
            && !is_candidate_copy(e, exprs, census.candidate)
        {
            for &lh in loads_here {
                redirects.insert(lh, e);
            }
            remove_store[t] = true;
        }
    }
    for &t in &stored {
        scan.store_idx[t] = None;
        scan.found[t].clear();
    }
    for stmt in block.iter() {
        for nested in nested_blocks(stmt) {
            collect_forwards(nested, exprs, census, scan, redirects, remove_store);
        }
    }
}

fn remove_forwarded_stores(
    block: &mut naga::Block,
    exprs: &naga::Arena<naga::Expression>,
    remove_store: &[bool],
) {
    rewrite_block(block, Scope::default(), &mut |stmt, span, out, _| {
        if let naga::Statement::Store { pointer, .. } = &stmt
            && let naga::Expression::LocalVariable(l) = exprs[*pointer]
            && remove_store[l.index()]
        {
            return;
        }
        out.push(stmt, span);
    });
}

use super::expr_util::is_zero_literal;
use super::load_dedup::collect_modified_locals;
use super::scoped_map::ScopedMap;
use crate::handle_set::{HandleMap, HandleSet};

/// Dead-branch elimination: the module's five phases, per function, every
/// sweep.
#[derive(Debug, Default)]
pub struct DeadBranchPass;

impl Pass for DeadBranchPass {
    fn name(&self) -> &'static str {
        "dead_branch_elimination"
    }

    fn run(&mut self, module: &mut naga::Module, ctx: &PassContext<'_>) -> Result<bool, Error> {
        let mut changed = 0usize;

        let const_lits = super::const_fold::constant_literals(module);
        crate::ir::visit::for_each_function_taken(module, &mut |body, function, module| {
            changed += run_phases(body, function, module, &const_lits, ctx);
        });

        Ok(changed > 0)
    }
}

/// The five phases over one function, in order; the count of rewrites.
fn run_phases(
    body: usize,
    function: &mut naga::Function,
    module: &naga::Module,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
    ctx: &PassContext<'_>,
) -> usize {
    let mut changed = 0usize;
    if function.result.is_none() {
        changed += strip_tail_void_returns(&mut function.body);
    }
    changed += resugar_short_circuits(function);
    // Sized after the re-sugar, whose arena rebuild renumbers every handle; an untouched function
    // is the one the shared analyses describe.
    let access_lens = if changed == 0 {
        ctx.access_lens(body, function, module)
    } else {
        super::expr_util::access_static_lengths(function, module, None).into()
    };
    changed += usize::from(forward_single_store_locals(
        function,
        &module.types,
        const_lits,
        &access_lens,
    ));
    changed += eliminate_redundant_else_stores_in_function(function, const_lits);
    changed += eliminate_dead_branches(
        &mut function.body,
        &function.expressions,
        const_lits,
        /*in_loop=*/ false,
        /*break_binds_to_loop=*/ false,
    );
    changed += merge_trailing_returns(function, module);
    changed
}

// MARK: Short-circuit re-sugaring

// naga's WGSL front-end lowers a short-circuit operator to a local and an if/else:
//
//   a && b  =>  var d: bool; if (a)  { d = b; } else { d = false; }
//   a || b  =>  var d: bool; if (!a) { d = b; } else { d = true; }

/// Re-sugar gate: only a local read somewhere folds; a never-read join is dead code the later
/// phases delete, and folding it first would only append a `Binary` for compaction to sweep.
fn compute_resugar_foldable(function: &naga::Function) -> Vec<bool> {
    let mut loaded = vec![false; function.local_variables.len()];
    for (_, expr) in function.expressions.iter() {
        if let naga::Expression::Load { pointer } = expr
            && let naga::Expression::LocalVariable(l) = function.expressions[*pointer]
        {
            loaded[l.index()] = true;
        }
    }
    loaded
}

/// Fold every lowered short-circuit join, then renumber the arena in emission order: a fold
/// appends its `Binary` behind the consumers of the join's load (`select(.., d)`, `!d`, the next
/// join's condition), past which register promotion refuses to forward.  The rebuild moves the
/// `Binary` to its `Emit`, ahead of them, so `d = a && b; use(d)` collapses into `use(a && b)`,
/// and drops the dead `LogicalNot` an `||` fold unwrapped, which would pin the same guard.
fn resugar_short_circuits(function: &mut naga::Function) -> usize {
    let foldable = compute_resugar_foldable(function);
    // Both shapes need an `else` that is one store to a foldable local; without one, skip the
    // counts and a rebuild that would change nothing.
    let mut candidate = false;
    crate::ir::visit::for_each_statement(&function.body, &mut |stmt| {
        if let naga::Statement::If { reject, .. } = stmt
            && let Some((pointer, _)) = single_store_info(reject)
        {
            candidate |= store_target_foldable(pointer, &function.expressions, &foldable);
        }
    });
    if !candidate {
        return 0;
    }
    // A fold appends only behind every handle it hoists, so the counts of
    // the hoisted expressions hold across the walk.
    let (counts, _) = super::expr_util::live_expression_ref_counts(function);
    let changed = desugar_short_circuit(
        &mut function.body,
        &mut function.expressions,
        &foldable,
        &counts,
    );
    if changed > 0 {
        crate::ir::rewrite::rebuild_function_expressions(function);
    }
    changed
}

fn store_target_foldable(
    pointer: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    foldable: &[bool],
) -> bool {
    matches!(
        expressions[pointer],
        naga::Expression::LocalVariable(l) if foldable[l.index()]
    )
}

fn desugar_short_circuit(
    block: &mut naga::Block,
    expressions: &mut naga::Arena<naga::Expression>,
    foldable: &[bool],
    counts: &[RefCount],
) -> usize {
    let mut changed = 0usize;
    rewrite_block(
        block,
        Scope::default(),
        &mut |statement, span, rebuilt, _| {
            match statement {
                naga::Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    // `&&`: `if cond { [emits..]; d = val; } else { d = false; }` -> the emits;
                    // `d = cond && val;`.  Both operands are in scope: `cond`'s Emit dominates
                    // the If, and `val`'s producers are the hoisted Emits, ahead of the Binary.
                    if !is_const_bool(condition, expressions)
                        && let Some((ptr_r, val_r)) = single_store_info(&reject)
                        && is_bool_false(expressions, val_r)
                        && let Some((ptr_a, val_a)) =
                            store_with_leading_emits(&accept, expressions, counts)
                        && same_local_pointer(ptr_a, ptr_r, expressions)
                        && store_target_foldable(ptr_a, expressions, foldable)
                    {
                        let binary = expressions.append(
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::LogicalAnd,
                                left: condition,
                                right: val_a,
                            },
                            naga::Span::default(),
                        );
                        drop(reject);
                        hoist_leading_emits(rebuilt, accept);
                        rebuilt.push(
                            naga::Statement::Emit(naga::Range::new_from_bounds(binary, binary)),
                            span,
                        );
                        rebuilt.push(
                            naga::Statement::Store {
                                pointer: ptr_a,
                                value: binary,
                            },
                            span,
                        );
                        changed += 1;
                        return;
                    }

                    // `||`: `if !cond { [emits..]; d = val; } else { d = true; }` -> the emits;
                    // `d = cond || val;`, scoped as for `&&`.  A `LogicalNot` unwraps; an `==` /
                    // `!=` (const_fold's De Morgan already turned `!(x == y)` into `x != y`)
                    // un-flips into a FRESH expression, NaN-safe for the equality pair unlike the
                    // ordered comparisons; it reads only `condition`'s operands, and the Emit
                    // range starts at it.  The structural guards run first, so a failed match
                    // appends nothing.
                    if let Some((ptr_r, val_r)) = single_store_info(&reject)
                        && is_bool_true(expressions, val_r)
                        && let Some((ptr_a, val_a)) =
                            store_with_leading_emits(&accept, expressions, counts)
                        && same_local_pointer(ptr_a, ptr_r, expressions)
                        && store_target_foldable(ptr_a, expressions, foldable)
                        && let Some((inner_cond, synthesized)) =
                            match unwrap_logical_not(condition, expressions) {
                                Some(inner) if !is_const_bool(inner, expressions) => {
                                    Some((inner, false))
                                }
                                Some(_) => None,
                                None => {
                                    let unflipped = match &expressions[condition] {
                                        naga::Expression::Binary {
                                            op: naga::BinaryOperator::Equal,
                                            left,
                                            right,
                                        } => Some((naga::BinaryOperator::NotEqual, *left, *right)),
                                        naga::Expression::Binary {
                                            op: naga::BinaryOperator::NotEqual,
                                            left,
                                            right,
                                        } => Some((naga::BinaryOperator::Equal, *left, *right)),
                                        _ => None,
                                    };
                                    unflipped.map(|(op, left, right)| {
                                        (
                                            expressions.append(
                                                naga::Expression::Binary { op, left, right },
                                                naga::Span::default(),
                                            ),
                                            true,
                                        )
                                    })
                                }
                            }
                    {
                        let binary = expressions.append(
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::LogicalOr,
                                left: inner_cond,
                                right: val_a,
                            },
                            naga::Span::default(),
                        );
                        drop(reject);
                        hoist_leading_emits(rebuilt, accept);
                        // A synthesized comparison sits directly before `binary`.
                        let emit_from = if synthesized { inner_cond } else { binary };
                        rebuilt.push(
                            naga::Statement::Emit(naga::Range::new_from_bounds(emit_from, binary)),
                            span,
                        );
                        rebuilt.push(
                            naga::Statement::Store {
                                pointer: ptr_a,
                                value: binary,
                            },
                            span,
                        );
                        changed += 1;
                        return;
                    }

                    rebuilt.push(
                        naga::Statement::If {
                            condition,
                            accept,
                            reject,
                        },
                        span,
                    );
                }
                other => {
                    rebuilt.push(other, span);
                }
            }
        },
    );
    changed
}

/// A block that is exactly one `Store`, the re-sugar's REJECT arm (`d = false` / `d = true`):
/// its literal needs no `Emit`, so any `Emit` rejects.
fn single_store_info(
    block: &naga::Block,
) -> Option<(
    naga::Handle<naga::Expression>,
    naga::Handle<naga::Expression>,
)> {
    let mut result = None;
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Emit(_) => return None,
            naga::Statement::Store { pointer, value } => {
                if result.is_some() {
                    return None;
                }
                result = Some((*pointer, *value));
            }
            _ => return None,
        }
    }
    result
}

fn same_local_pointer(
    a: naga::Handle<naga::Expression>,
    b: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    if let (naga::Expression::LocalVariable(la), naga::Expression::LocalVariable(lb)) =
        (&expressions[a], &expressions[b])
    {
        la == lb
    } else {
        false
    }
}

fn unwrap_logical_not(
    condition: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> Option<naga::Handle<naga::Expression>> {
    if let naga::Expression::Unary {
        op: naga::UnaryOperator::LogicalNot,
        expr: inner,
    } = &expressions[condition]
    {
        Some(*inner)
    } else {
        None
    }
}

// MARK: Constant-condition elimination

/// `block` (recursively) holds a [`produces_result`] statement.  Constant-condition collapses keep
/// such a branch: dropping the producer orphans its result, which fails validation and rolls the
/// whole pass back every sweep.
fn block_has_result_producer(block: &naga::Block) -> bool {
    crate::ir::visit::any_statement(block, &mut produces_result)
}

/// Empty, or a lone bare `Break` (which targets the switch itself).
fn case_body_is_switch_local_noop(body: &naga::Block) -> bool {
    let mut statements = body.iter();
    matches!(
        (statements.next(), statements.next()),
        (None, _) | (Some(naga::Statement::Break), None)
    )
}

fn statement_has_result_producer(stmt: &naga::Statement) -> bool {
    crate::ir::visit::any_in_statement(stmt, &mut produces_result)
}

/// The statement itself produces a result (its nested blocks aside).
fn produces_result(stmt: &naga::Statement) -> bool {
    use naga::Statement as S;
    matches!(
        stmt,
        S::Call {
            result: Some(_),
            ..
        } | S::Atomic {
            result: Some(_),
            ..
        } | S::WorkGroupUniformLoad { .. }
            | S::RayQuery {
                fun: naga::RayQueryFunction::Proceed { .. },
                ..
            }
            | S::SubgroupBallot { .. }
            | S::SubgroupGather { .. }
            | S::SubgroupCollectiveOperation { .. }
    )
}

/// Fold constant `If` / `Switch` / `break if` conditions and, in the same walk, elide empty
/// If / Block / Switch, an all-no-op Switch, `else` after an always-terminating accept arm, code
/// after a terminator and a single-default-case Switch; the count of rewrites.
///
/// `in_loop` holds anywhere inside a loop (a dropped `Return` exits it from any depth);
/// `break_binds_to_loop` only where a bare `Break` targets that loop (not in a switch case).  Both
/// feed the guards that keep what tint counts as the enclosing loop's only exit.
fn eliminate_dead_branches(
    block: &mut naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
    in_loop: bool,
    break_binds_to_loop: bool,
) -> usize {
    let original = std::mem::take(block);
    let mut rebuilt = naga::Block::with_capacity(original.len());
    let mut changed = 0usize;

    let mut statements = original.span_into_iter();
    while let Some((mut statement, span)) = statements.next() {
        // Leaves are enumerated (no catch-all) so a new block-bearing naga
        // variant fails to compile rather than skipping recursion.
        match &mut statement {
            naga::Statement::Block(inner) => {
                changed += eliminate_dead_branches(
                    inner,
                    expressions,
                    const_lits,
                    in_loop,
                    break_binds_to_loop,
                );
            }
            naga::Statement::If { accept, reject, .. } => {
                changed += eliminate_dead_branches(
                    accept,
                    expressions,
                    const_lits,
                    in_loop,
                    break_binds_to_loop,
                );
                changed += eliminate_dead_branches(
                    reject,
                    expressions,
                    const_lits,
                    in_loop,
                    break_binds_to_loop,
                );
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases.iter_mut() {
                    // A case captures bare `Break`; `Return` still exits the
                    // loop.
                    changed += eliminate_dead_branches(
                        &mut case.body,
                        expressions,
                        const_lits,
                        in_loop,
                        false,
                    );
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                changed += eliminate_dead_branches(body, expressions, const_lits, true, true);
                // Valid IR bars a bare `Break` in `continuing`.
                changed +=
                    eliminate_dead_branches(continuing, expressions, const_lits, true, false);
            }
            naga::Statement::Emit(_)
            | naga::Statement::Store { .. }
            | naga::Statement::Break
            | naga::Statement::Continue
            | naga::Statement::Return { .. }
            | naga::Statement::Kill
            | naga::Statement::ControlBarrier(_)
            | naga::Statement::MemoryBarrier(_)
            | naga::Statement::ImageStore { .. }
            | naga::Statement::ImageAtomic { .. }
            | naga::Statement::Call { .. }
            | naga::Statement::Atomic { .. }
            | naga::Statement::RayQuery { .. }
            | naga::Statement::RayPipelineFunction(_)
            | naga::Statement::WorkGroupUniformLoad { .. }
            | naga::Statement::SubgroupBallot { .. }
            | naga::Statement::SubgroupGather { .. }
            | naga::Statement::SubgroupCollectiveOperation { .. }
            | naga::Statement::CooperativeStore { .. } => {}
        }

        match statement {
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => match resolve_to_literal(expressions, condition, const_lits) {
                Some(naga::Literal::Bool(taken)) => {
                    // Keep the `if` when dropping the untaken arm would orphan a statement result
                    // or lose a loop exit under tint's analysis, which sequences reachability
                    // without const-evaluating conditions: the dropped arm may carry the loop's
                    // only exit, and a spliced arm that never falls through strands the rest of
                    // the block, un-crediting a trailing `break` / `return`.
                    let (kept, dropped) = if taken {
                        (&accept, &reject)
                    } else {
                        (&reject, &accept)
                    };
                    if block_has_result_producer(dropped)
                        || (in_loop && contains_return(dropped))
                        || (break_binds_to_loop && contains_bare_break(dropped))
                        || (in_loop && splice_loses_tint_loop_exit(kept, break_binds_to_loop))
                    {
                        rebuilt.push(
                            naga::Statement::If {
                                condition,
                                accept,
                                reject,
                            },
                            span,
                        );
                    } else {
                        rebuilt.extend_block(if taken { accept } else { reject });
                        changed += 1;
                    }
                }
                _ => {
                    if accept.is_empty() && reject.is_empty() {
                        changed += 1;
                    } else if !reject.is_empty() && block_definitely_terminates(&accept) {
                        // `if c { return; } else { x; }` -> `if c { return; } x;`, also when
                        // `reject` terminates: `if c { return a; } return b;` is shorter.
                        let hoisted = reject;
                        rebuilt.push(
                            naga::Statement::If {
                                condition,
                                accept,
                                reject: naga::Block::new(),
                            },
                            span,
                        );
                        rebuilt.extend_block(hoisted);
                        changed += 1;
                    } else {
                        rebuilt.push(
                            naga::Statement::If {
                                condition,
                                accept,
                                reject,
                            },
                            span,
                        );
                    }
                }
            },

            naga::Statement::Switch { selector, cases } => {
                // All arms no-ops: the switch is dead, selector included (naga expressions carry
                // no effects).  Before the constant-selector path, whose bare-break guard would
                // keep a `case: { break; }` forever.
                if cases
                    .iter()
                    .all(|c| case_body_is_switch_local_noop(&c.body))
                {
                    changed += 1;
                    continue;
                }
                if let Some(value) = resolve_switch_value(selector, expressions, const_lits) {
                    // Splicing the matched chain drops the other cases: keep the switch when any
                    // case holds a result producer or, in a loop, a `Return` tint may credit as
                    // the loop's exit (bare `Break`s here target the switch).  Checking ALL cases
                    // over-keeps when the matched chain owns the Return, at the cost of a dead
                    // wrapper; the degenerate splice below, dropping only empty cases, needs none.
                    if cases.iter().any(|c| block_has_result_producer(&c.body))
                        || (in_loop && cases.iter().any(|c| contains_return(&c.body)))
                    {
                        rebuilt.push(naga::Statement::Switch { selector, cases }, span);
                    } else {
                        match find_matching_case_index(&cases, value) {
                            Some(start_idx)
                                if !(case_body_has_bare_break(&cases, start_idx)
                                    || (in_loop
                                        && switch_chain_splice_loses_tint_loop_exit(
                                            &cases,
                                            start_idx,
                                            break_binds_to_loop,
                                        ))) =>
                            {
                                let body = collect_case_body(cases, start_idx);
                                rebuilt.extend_block(body);
                                changed += 1;
                            }
                            None => {
                                // No match, no default: nothing runs.
                                changed += 1;
                            }
                            // A bare `Break` in the chain would mis-target, or the splice
                            // would shade the loop's trailing exit.
                            Some(_) => {
                                rebuilt.push(naga::Statement::Switch { selector, cases }, span);
                            }
                        }
                    }
                } else {
                    // naga lowers `case X, Y, default: { body }` (and a lone `default`) to empty
                    // fall-through cases before a `default` holding the body, which always runs
                    // once: splice it, unless a bare `Break` in it would mis-target.
                    let degenerate = cases.split_last().is_some_and(|(last, prefix)| {
                        last.value == naga::SwitchValue::Default
                            && !last.fall_through
                            && prefix.iter().all(|c| c.fall_through && c.body.is_empty())
                    });
                    if degenerate && !contains_bare_break(&cases.last().unwrap().body) {
                        let body = cases.into_iter().next_back().unwrap().body;
                        rebuilt.extend_block(body);
                        changed += 1;
                    } else {
                        rebuilt.push(naga::Statement::Switch { selector, cases }, span);
                    }
                }
            }

            naga::Statement::Loop {
                body,
                continuing,
                break_if: Some(bi),
            } => match resolve_to_literal(expressions, bi, const_lits) {
                Some(naga::Literal::Bool(true)) => {
                    // `break if true`: body + continuing run once; unwrap unless a bare Break /
                    // Continue targets this loop (it would mis-target).
                    if !contains_bare_loop_control(&body)
                        && !contains_bare_loop_control(&continuing)
                    {
                        rebuilt.extend_block(body);
                        rebuilt.extend_block(continuing);
                        changed += 1;
                    } else {
                        rebuilt.push(
                            naga::Statement::Loop {
                                body,
                                continuing,
                                break_if: Some(bi),
                            },
                            span,
                        );
                    }
                }
                // `break if false` never fires, but tint's loop-exit analysis is syntactic: as the
                // loop's only lexical exit, dropping it turns tint-valid input into "loop does not
                // exit" (naga validates an exit-less `loop {}`).  Drop it only when the body has
                // another; valid IR bars a bare Break or Return in `continuing`.
                Some(naga::Literal::Bool(false))
                    if contains_bare_break(&body) || contains_return(&body) =>
                {
                    rebuilt.push(
                        naga::Statement::Loop {
                            body,
                            continuing,
                            break_if: None,
                        },
                        span,
                    );
                    changed += 1;
                }
                _ => {
                    rebuilt.push(
                        naga::Statement::Loop {
                            body,
                            continuing,
                            break_if: Some(bi),
                        },
                        span,
                    );
                }
            },

            naga::Statement::Block(inner) if inner.is_empty() => {
                changed += 1;
            }

            naga::Statement::Block(inner) => {
                rebuilt.push(naga::Statement::Block(inner), span);
            }

            other => {
                rebuilt.push(other, span);
            }
        }

        // Everything after a terminator is dead, but an unreachable result producer must stay, and
        // with it the WHOLE tail: dropping its neighbours could strip an `Emit` of its operands.
        if block_definitely_terminates(&rebuilt) {
            let tail: Vec<_> = statements.by_ref().collect();
            if tail
                .iter()
                .any(|(stmt, _)| statement_has_result_producer(stmt))
            {
                for (stmt, sp) in tail {
                    rebuilt.push(stmt, sp);
                }
            } else {
                changed += tail.len();
            }
            break;
        }
    }

    *block = rebuilt;
    changed
}

/// Control never falls off the end of `stmt`.  `bare_break_terminates` is all the two callers
/// differ on: in a plain block a `Break` leaves the construct, in a switch case it resumes after
/// the switch.  `Kill` is NOT a terminator: under demote-to-helper execution continues past
/// `discard`, and tint requires what follows (a trailing `return`, a loop's exit) to stay, or it
/// rejects with "missing return" / "loop does not exit".
fn tail_terminates(stmt: &naga::Statement, bare_break_terminates: bool) -> bool {
    let block = |b: &naga::Block| block_tail_terminates(b, bare_break_terminates);
    match stmt {
        naga::Statement::Return { .. } | naga::Statement::Continue => true,
        naga::Statement::Break => bare_break_terminates,
        naga::Statement::Block(inner) => block(inner),
        naga::Statement::If { accept, reject, .. } => block(accept) && block(reject),
        // naga admits two loop exits: a bare `Break` in `body`, or `break_if` (`continuing` may
        // carry neither by IR contract; a `Return` leaves the function).  `break_if` is armed only
        // from the end of `body` or a bare `Continue`, so a body reaching neither disarms it.
        // Without `break_if` the body's tail is irrelevant (falling off it goes around again);
        // demanding it would keep naga's appended `return` after `loop { ... return v; ... }`,
        // which fails validation.  A `Break` here binds to THIS loop, so the flag is moot.
        naga::Statement::Loop { body, break_if, .. } => {
            !contains_bare_break(body)
                && (break_if.is_none()
                    || (block_definitely_terminates(body) && !contains_bare_continue(body)))
        }
        // Terminates iff every non-fall-through case exits BEYOND the switch (a bare Break only
        // resumes after it), a Default exists, and the last case does not fall through (naga's
        // front-end never emits that shape; falling off the end is Break-equivalent).  Cases are
        // always asked the beyond-switch question, so the flag is moot here too.
        naga::Statement::Switch { cases, .. } => {
            let last_falls_through = cases.last().is_some_and(|c| c.fall_through);
            cases
                .iter()
                .all(|c| c.fall_through || case_body_terminates_beyond_switch(&c.body))
                && cases.iter().any(|c| c.value == naga::SwitchValue::Default)
                && !last_falls_through
                // A bare `break` anywhere in a case (`case 1: { if (c) { break; } return; }`)
                // resumes after the switch; the per-case tail check cannot see it.
                && !cases.iter().any(|c| contains_bare_break(&c.body))
        }
        _ => false,
    }
}

fn block_tail_terminates(block: &naga::Block, bare_break_terminates: bool) -> bool {
    block
        .last()
        .is_some_and(|stmt| tail_terminates(stmt, bare_break_terminates))
}

/// Control never falls off the end of `block`; the generator's synthesised trailing `return`
/// shares this judgement, so the two stay in lockstep.
pub(crate) fn block_definitely_terminates(block: &naga::Block) -> bool {
    block_tail_terminates(block, /*bare_break_terminates=*/ true)
}

/// The case body's tail exits BEYOND the switch: a `Break` only resumes after it and does not
/// count, a `Continue` reaches the loop's `continuing` and does.
fn case_body_terminates_beyond_switch(block: &naga::Block) -> bool {
    block_tail_terminates(block, /*bare_break_terminates=*/ false)
}

fn resolve_switch_value(
    handle: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
) -> Option<naga::SwitchValue> {
    match resolve_to_literal(expressions, handle, const_lits)? {
        naga::Literal::I32(v) => Some(naga::SwitchValue::I32(v)),
        naga::Literal::U32(v) => Some(naga::SwitchValue::U32(v)),
        _ => None,
    }
}

/// Index of the case matching `value`, else of the `Default` case.
fn find_matching_case_index(cases: &[naga::SwitchCase], value: naga::SwitchValue) -> Option<usize> {
    cases.iter().position(|c| c.value == value).or_else(|| {
        cases
            .iter()
            .position(|c| c.value == naga::SwitchValue::Default)
    })
}

/// The statements entering case `start_idx` runs: its body plus each
/// fall-through successor (naga encodes `case 1, 2:` as an empty
/// fall-through case) up to the first non-fall-through case.
fn collect_case_body(cases: Vec<naga::SwitchCase>, start_idx: usize) -> naga::Block {
    let mut combined = naga::Block::new();
    for case in cases.into_iter().skip(start_idx) {
        let done = !case.fall_through;
        combined.extend_block(case.body);
        if done {
            break;
        }
    }
    combined
}

/// A bare `Break` anywhere in the fall-through chain starting at `start_idx`.
fn case_body_has_bare_break(cases: &[naga::SwitchCase], start_idx: usize) -> bool {
    for case in &cases[start_idx..] {
        if contains_bare_break(&case.body) {
            return true;
        }
        if !case.fall_through {
            break;
        }
    }
    false
}

/// A bare `Break` / `Continue` in `block` bound to the construct enclosing it: a `Loop` rebinds
/// both, a `Switch` only `Break`, and everything else descends through `nested_blocks`, so a new
/// block-bearing naga variant is entered by construction.
fn contains_loop_control(block: &naga::Block, want_break: bool, want_continue: bool) -> bool {
    block.iter().any(|stmt| match stmt {
        naga::Statement::Break => want_break,
        naga::Statement::Continue => want_continue,
        naga::Statement::Loop { .. } => false,
        naga::Statement::Switch { cases, .. } => {
            want_continue
                && cases
                    .iter()
                    .any(|case| contains_loop_control(&case.body, false, true))
        }
        _ => nested_blocks(stmt)
            .any(|nested| contains_loop_control(nested, want_break, want_continue)),
    })
}

/// A bare `Continue` targeting the enclosing loop, which reaches its
/// `continuing` block and so arms `break_if`.
fn contains_bare_continue(block: &naga::Block) -> bool {
    contains_loop_control(
        block, /*want_break=*/ false, /*want_continue=*/ true,
    )
}

fn contains_bare_loop_control(block: &naga::Block) -> bool {
    contains_loop_control(
        block, /*want_break=*/ true, /*want_continue=*/ true,
    )
}

/// A bare `Break` targeting the immediately enclosing `Switch` or `Loop`.
pub(crate) fn contains_bare_break(block: &naga::Block) -> bool {
    contains_loop_control(
        block, /*want_break=*/ true, /*want_continue=*/ false,
    )
}

/// A construct's WGSL behavior set (which of Next, Return, Break, Continue it can produce) as
/// tint computes it, WITHOUT const-evaluating conditions.  `brk` / `cont` are bare at the
/// construct's own level; `Switch` and `Loop` absorb them, so no binding context is threaded.
#[derive(Clone, Copy)]
struct TintBehavior {
    next: bool,
    ret: bool,
    brk: bool,
    cont: bool,
}

impl TintBehavior {
    const NEXT_ONLY: Self = Self {
        next: true,
        ret: false,
        brk: false,
        cont: false,
    };

    /// `self` followed by `then`, which contributes only if `self` can fall through.
    fn then(self, then: Self) -> Self {
        if !self.next {
            return self;
        }
        Self {
            next: then.next,
            ret: self.ret || then.ret,
            brk: self.brk || then.brk,
            cont: self.cont || then.cont,
        }
    }

    /// Exclusive alternatives, an `If`'s arms.
    fn union(self, other: Self) -> Self {
        Self {
            next: self.next || other.next,
            ret: self.ret || other.ret,
            brk: self.brk || other.brk,
            cont: self.cont || other.cont,
        }
    }
}

/// A block's sequenced behavior: statements after one that cannot fall through contribute
/// nothing, which the reachability-blind `contains_*` scans cannot express.
fn tint_block_behavior(block: &naga::Block) -> TintBehavior {
    let mut acc = TintBehavior::NEXT_ONLY;
    for stmt in block.iter() {
        if !acc.next {
            break;
        }
        acc = acc.then(tint_stmt_behavior(stmt));
    }
    acc
}

fn tint_stmt_behavior(stmt: &naga::Statement) -> TintBehavior {
    match stmt {
        naga::Statement::Return { .. } => TintBehavior {
            next: false,
            ret: true,
            brk: false,
            cont: false,
        },
        naga::Statement::Break => TintBehavior {
            next: false,
            ret: false,
            brk: true,
            cont: false,
        },
        naga::Statement::Continue => TintBehavior {
            next: false,
            ret: false,
            brk: false,
            cont: true,
        },
        naga::Statement::Block(inner) => tint_block_behavior(inner),
        naga::Statement::If { accept, reject, .. } => {
            tint_block_behavior(accept).union(tint_block_behavior(reject))
        }
        naga::Statement::Switch { cases, .. } => {
            // Case `i` runs its body then, on `fall_through`, case `i + 1`'s: fold right-to-left.
            // Falling past the last case, a case-level Break, and a selector matching no case
            // (no Default) all yield Next.
            let mut union = TintBehavior {
                next: false,
                ret: false,
                brk: false,
                cont: false,
            };
            let mut next_case = TintBehavior::NEXT_ONLY;
            for case in cases.iter().rev() {
                let body = tint_block_behavior(&case.body);
                let effective = if case.fall_through {
                    body.then(next_case)
                } else {
                    body
                };
                union = union.union(effective);
                next_case = effective;
            }
            let has_default = cases.iter().any(|c| c.value == naga::SwitchValue::Default);
            TintBehavior {
                next: union.next || union.brk || !has_default,
                ret: union.ret,
                brk: false,
                cont: union.cont,
            }
        }
        naga::Statement::Loop {
            body,
            continuing,
            break_if,
        } => {
            // A loop falls through only via a bare Break or `break if`
            // (valid IR bars Break in `continuing`; including it costs
            // nothing) and propagates only Return.
            let body = tint_block_behavior(body);
            let continuing = tint_block_behavior(continuing);
            TintBehavior {
                next: body.brk || continuing.brk || break_if.is_some(),
                ret: body.ret || continuing.ret,
                brk: false,
                cont: false,
            }
        }
        // Straight-line, `Kill` included: demote-to-helper continues past it.
        naga::Statement::Emit(_)
        | naga::Statement::Store { .. }
        | naga::Statement::Kill
        | naga::Statement::ControlBarrier(_)
        | naga::Statement::MemoryBarrier(_)
        | naga::Statement::ImageStore { .. }
        | naga::Statement::ImageAtomic { .. }
        | naga::Statement::Call { .. }
        | naga::Statement::Atomic { .. }
        | naga::Statement::RayQuery { .. }
        | naga::Statement::RayPipelineFunction(_)
        | naga::Statement::WorkGroupUniformLoad { .. }
        | naga::Statement::SubgroupBallot { .. }
        | naga::Statement::SubgroupGather { .. }
        | naga::Statement::SubgroupCollectiveOperation { .. }
        | naga::Statement::CooperativeStore { .. } => TintBehavior::NEXT_ONLY,
    }
}

/// Splicing `spliced` in place of a const-folded wrapper would deny the enclosing loop its
/// tint-credited exit: the wrapper's dead arm kept `Next` alive under tint's no-const-eval
/// sequencing, so the bare content must still fall through (keeping a trailing `break` reachable)
/// or carry a credited exit itself, a `Return` or a bare `Break` bound to the loop.  A `return`
/// behind a `continue` is never credited.
fn splice_loses_tint_loop_exit(spliced: &naga::Block, break_binds_to_loop: bool) -> bool {
    let b = tint_block_behavior(spliced);
    !(b.next || b.ret || (break_binds_to_loop && b.brk))
}

/// [`splice_loses_tint_loop_exit`] over the fall-through chain a constant
/// selector would splice.
fn switch_chain_splice_loses_tint_loop_exit(
    cases: &[naga::SwitchCase],
    start_idx: usize,
    break_binds_to_loop: bool,
) -> bool {
    let mut b = TintBehavior::NEXT_ONLY;
    for case in &cases[start_idx..] {
        if !b.next {
            break;
        }
        b = b.then(tint_block_behavior(&case.body));
        if !case.fall_through {
            break;
        }
    }
    !(b.next || b.ret || (break_binds_to_loop && b.brk))
}

// MARK: Redundant else-store elimination

/// A value a local is known to hold at a program point.
#[derive(Clone, Debug, PartialEq)]
enum KnownValue {
    /// The type's zero/default value (matches any zero literal or `ZeroValue`).
    Zero,
    Literal(naga::Literal),
}

/// WGSL zero-initialises locals without an initialiser; literal inits are
/// known outright.
fn init_known_values<'a>(
    locals: &'a naga::Arena<naga::LocalVariable>,
    expressions: &'a naga::Arena<naga::Expression>,
    const_lits: &'a HandleMap<naga::Constant, naga::Literal>,
) -> impl Iterator<Item = (naga::Handle<naga::LocalVariable>, KnownValue)> + 'a {
    locals.iter().filter_map(move |(lh, lv)| match lv.init {
        None => Some((lh, KnownValue::Zero)),
        Some(init_h) => {
            let lit = resolve_to_literal(expressions, init_h, const_lits)?;
            if is_zero_literal(&lit) {
                Some((lh, KnownValue::Zero))
            } else {
                Some((lh, KnownValue::Literal(lit)))
            }
        }
    })
}

fn eliminate_redundant_else_stores_in_function(
    function: &mut naga::Function,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
) -> usize {
    let mut known_values = ScopedMap::new();
    for (lh, kv) in init_known_values(&function.local_variables, &function.expressions, const_lits)
    {
        known_values.insert(lh, kv);
    }
    // Per local, its latest materialised `Load` with no store since.  Narrowing is sound only on
    // such a load: a stale one (`let t = d; d = false; if t {..}`) holds the pre-store value, and
    // narrowing on it would clobber the post-store known value and drop a live branch.
    let mut fresh_loads = Default::default();
    eliminate_redundant_else_stores(
        &mut function.body,
        &function.expressions,
        const_lits,
        &mut known_values,
        &mut fresh_loads,
    )
}

/// `condition` is `Load(d)` or `!Load(d)` and that load is the freshest
/// recorded for `d` (no store since), so it equals `d`'s current value.
fn condition_load_is_fresh(
    condition: &naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    fresh_loads: &HandleMap<naga::LocalVariable, naga::Handle<naga::Expression>>,
) -> bool {
    match &expressions[*condition] {
        naga::Expression::Load { pointer } => {
            if let naga::Expression::LocalVariable(d) = expressions[*pointer] {
                fresh_loads.get(d) == Some(condition)
            } else {
                false
            }
        }
        naga::Expression::Unary {
            op: naga::UnaryOperator::LogicalNot,
            expr: inner,
        } => {
            if let naga::Expression::Load { pointer } = &expressions[*inner]
                && let naga::Expression::LocalVariable(d) = expressions[*pointer]
            {
                fresh_loads.get(d) == Some(inner)
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Empty every `if` arm that only stores values its locals already hold; the count of rewrites.
fn eliminate_redundant_else_stores(
    block: &mut naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
    known_values: &mut ScopedMap<naga::Handle<naga::LocalVariable>, KnownValue>,
    fresh_loads: &mut HandleMap<naga::LocalVariable, naga::Handle<naga::Expression>>,
) -> usize {
    let mut changed = 0usize;

    for stmt in block.iter_mut() {
        match stmt {
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                // An arm is judged against its narrowed entry state, not what its own stores
                // left; `cond_fresh` is decided up front, so an accept-arm store cannot perturb
                // the reject decision.
                let cond_fresh = condition_load_is_fresh(condition, expressions, fresh_loads);
                let cp_pre_if = known_values.checkpoint();

                if cond_fresh {
                    narrow_for_accept(condition, expressions, known_values);
                }
                let cp_accept_entry = known_values.checkpoint();
                changed += eliminate_redundant_else_stores(
                    accept,
                    expressions,
                    const_lits,
                    known_values,
                    fresh_loads,
                );
                known_values.rollback_to(cp_accept_entry);
                let accept_redundant = !accept.is_empty()
                    && block_only_has_redundant_known_stores(
                        accept,
                        expressions,
                        known_values.as_map(),
                        const_lits,
                    );
                known_values.rollback_to(cp_pre_if);

                if cond_fresh {
                    narrow_for_reject(condition, expressions, known_values);
                }
                let cp_reject_entry = known_values.checkpoint();
                changed += eliminate_redundant_else_stores(
                    reject,
                    expressions,
                    const_lits,
                    known_values,
                    fresh_loads,
                );
                known_values.rollback_to(cp_reject_entry);
                let reject_redundant = !reject.is_empty()
                    && block_only_has_redundant_known_stores(
                        reject,
                        expressions,
                        known_values.as_map(),
                        const_lits,
                    );
                known_values.rollback_to(cp_pre_if);

                if reject_redundant {
                    *reject = naga::Block::new();
                    changed += 1;
                }
                if accept_redundant {
                    *accept = naga::Block::new();
                    changed += 1;
                }

                // A conditional store leaves its local unknown and its prior load stale.
                let mut modified = Default::default();
                collect_modified_locals(accept, expressions, &mut modified);
                collect_modified_locals(reject, expressions, &mut modified);
                for lh in modified {
                    known_values.remove(&lh);
                    fresh_loads.remove(lh);
                }
            }

            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    if let naga::Expression::Load { pointer } = expressions[h]
                        && let naga::Expression::LocalVariable(d) = expressions[pointer]
                    {
                        fresh_loads.insert(d, h);
                    }
                }
            }

            naga::Statement::Store { pointer, value } => {
                if let naga::Expression::LocalVariable(lh) = expressions[*pointer] {
                    fresh_loads.remove(lh);
                    if let Some(lit) = resolve_to_literal(expressions, *value, const_lits) {
                        if is_zero_literal(&lit) {
                            known_values.insert(lh, KnownValue::Zero);
                        } else {
                            known_values.insert(lh, KnownValue::Literal(lit));
                        }
                    } else if is_zero_value(expressions, *value, const_lits) {
                        known_values.insert(lh, KnownValue::Zero);
                    } else {
                        known_values.remove(&lh);
                    }
                } else if let Some(lh) = root_local_var(*pointer, expressions) {
                    known_values.remove(&lh);
                    fresh_loads.remove(lh);
                }
            }

            naga::Statement::Switch { cases, .. } => {
                let cp = known_values.checkpoint();
                for case in cases.iter_mut() {
                    changed += eliminate_redundant_else_stores(
                        &mut case.body,
                        expressions,
                        const_lits,
                        known_values,
                        fresh_loads,
                    );
                    known_values.rollback_to(cp);
                }
                let mut modified = Default::default();
                for case in cases.iter() {
                    collect_modified_locals(&case.body, expressions, &mut modified);
                }
                for lh in modified {
                    known_values.remove(&lh);
                    fresh_loads.remove(lh);
                }
            }

            naga::Statement::Loop {
                body, continuing, ..
            } => {
                // Loop-carried locals are unknown on the back edge: wipe them
                // (permanently) before entering.
                let mut modified = Default::default();
                collect_modified_locals(body, expressions, &mut modified);
                collect_modified_locals(continuing, expressions, &mut modified);

                for lh in &modified {
                    known_values.remove(lh);
                    fresh_loads.remove(lh);
                }
                let cp_loop = known_values.checkpoint();
                changed += eliminate_redundant_else_stores(
                    body,
                    expressions,
                    const_lits,
                    known_values,
                    fresh_loads,
                );
                // `continuing` is entered from every `continue` and the body's fall-through, so a
                // fact the body walk ends with (`known[d] = true` before a `break`) may not hold
                // there: restart from the post-wipe state.  `fresh_loads` needs no reset: a
                // surviving entry means `d` is unwritten since that load, emitted on every path
                // into `continuing`.
                known_values.rollback_to(cp_loop);
                changed += eliminate_redundant_else_stores(
                    continuing,
                    expressions,
                    const_lits,
                    known_values,
                    fresh_loads,
                );
                known_values.rollback_to(cp_loop);
            }

            naga::Statement::Block(inner) => {
                changed += eliminate_redundant_else_stores(
                    inner,
                    expressions,
                    const_lits,
                    known_values,
                    fresh_loads,
                );
            }

            other => crate::ir::visit::visit_statement_write_pointers(other, &mut |p| {
                if let Some(lh) = root_local_var(p, expressions) {
                    known_values.remove(&lh);
                    fresh_loads.remove(lh);
                }
            }),
        }
    }

    changed
}

/// Accept-arm narrowing: `Load(d)` implies `d == true`, `!Load(d)` implies `d == false`.
fn narrow_for_accept(
    condition: &naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    known_values: &mut ScopedMap<naga::Handle<naga::LocalVariable>, KnownValue>,
) {
    if let naga::Expression::Load { pointer } = &expressions[*condition]
        && let naga::Expression::LocalVariable(cond_local) = expressions[*pointer]
    {
        known_values.insert(cond_local, KnownValue::Literal(naga::Literal::Bool(true)));
    }
    if let naga::Expression::Unary {
        op: naga::UnaryOperator::LogicalNot,
        expr: inner,
    } = &expressions[*condition]
        && let naga::Expression::Load { pointer } = &expressions[*inner]
        && let naga::Expression::LocalVariable(cond_local) = expressions[*pointer]
    {
        known_values.insert(cond_local, KnownValue::Zero);
    }
}

/// Reject-arm narrowing: `Load(d)` implies `d == false`, `!Load(d)` implies `d == true`.
fn narrow_for_reject(
    condition: &naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    known_values: &mut ScopedMap<naga::Handle<naga::LocalVariable>, KnownValue>,
) {
    if let naga::Expression::Load { pointer } = &expressions[*condition]
        && let naga::Expression::LocalVariable(cond_local) = expressions[*pointer]
    {
        known_values.insert(cond_local, KnownValue::Zero);
    }
    if let naga::Expression::Unary {
        op: naga::UnaryOperator::LogicalNot,
        expr: inner,
    } = &expressions[*condition]
        && let naga::Expression::Load { pointer } = &expressions[*inner]
        && let naga::Expression::LocalVariable(cond_local) = expressions[*pointer]
    {
        known_values.insert(cond_local, KnownValue::Literal(naga::Literal::Bool(true)));
    }
}

/// Every statement is an `Emit` or a `Store` of the value its local is
/// known to hold, with at least one such `Store`.
fn block_only_has_redundant_known_stores(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    known_values: &FxHashMap<naga::Handle<naga::LocalVariable>, KnownValue>,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
) -> bool {
    let mut has_store = false;
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Emit(_) => continue,
            naga::Statement::Store { pointer, value } => {
                if let naga::Expression::LocalVariable(lh) = expressions[*pointer]
                    && let Some(known) = known_values.get(&lh)
                    && expr_matches_known(expressions, *value, known, const_lits)
                {
                    has_store = true;
                    continue;
                }
                return false;
            }
            // A brace-wrapped sub-block is a flat passthrough; its own
            // at-least-one-store rule keeps an empty inner block `false`.
            naga::Statement::Block(inner) => {
                if block_only_has_redundant_known_stores(
                    inner,
                    expressions,
                    known_values,
                    const_lits,
                ) {
                    has_store = true;
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    has_store
}

fn expr_matches_known(
    expressions: &naga::Arena<naga::Expression>,
    handle: naga::Handle<naga::Expression>,
    known: &KnownValue,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
) -> bool {
    match known {
        KnownValue::Zero => is_zero_value(expressions, handle, const_lits),
        KnownValue::Literal(lit) => resolve_to_literal(expressions, handle, const_lits)
            .is_some_and(|resolved| literal_bit_eq(&resolved, lit)),
    }
}

/// Literal value of `handle`, a `Constant` resolved through `const_lits` (so folds fire before
/// `const_fold` inlines named constants).  Never an `Override`: its init is a default the
/// pipeline can replace, and folding it would erase code on a value set after compilation.
fn resolve_to_literal(
    expressions: &naga::Arena<naga::Expression>,
    handle: naga::Handle<naga::Expression>,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
) -> Option<naga::Literal> {
    match &expressions[handle] {
        naga::Expression::Literal(lit) => Some(*lit),
        naga::Expression::Constant(c) => const_lits.get(c).copied(),
        _ => None,
    }
}

fn is_zero_value(
    expressions: &naga::Arena<naga::Expression>,
    handle: naga::Handle<naga::Expression>,
    const_lits: &HandleMap<naga::Constant, naga::Literal>,
) -> bool {
    match &expressions[handle] {
        naga::Expression::Literal(lit) => is_zero_literal(lit),
        naga::Expression::ZeroValue(_) => true,
        naga::Expression::Constant(c) => const_lits.get(c).is_some_and(is_zero_literal),
        _ => false,
    }
}

// MARK: Tail void returns

/// Normalise a void function's tail, `block` being in tail position: drop the trailing
/// `return;`s, fold the rest of the block after the first guard `if c { S; return; } T` into its
/// else (`if c { S } else { T }`: `T` ran only when the guard did not return), then recurse into
/// the last statement's tails, those the generator's `elide_tail_void_returns` prints without
/// their returns (never a loop's: a return inside one exits it, falling off the body does not).
/// naga's front-end re-synthesises the returns on every parse, so this keeps the IR the passes
/// read equal to the text (the inliner's single-return splice included).  The count of rewrites.
fn strip_tail_void_returns(block: &mut naga::Block) -> usize {
    let mut rewritten = 0;
    while let Some(naga::Statement::Return { value: None }) = block.last() {
        block.cull(block.len() - 1..);
        rewritten += 1;
    }
    let guard = block.iter().position(|statement| {
        matches!(statement, naga::Statement::If { accept, reject, .. }
            if reject.is_empty()
                && matches!(accept.last(), Some(naga::Statement::Return { value: None })))
    });
    if let Some(at) = guard
        && at + 1 < block.len()
    {
        let mut statements: Vec<_> = std::mem::take(block).span_into_iter().collect();
        let tail = statements.split_off(at + 1);
        let mut rebuilt = naga::Block::with_capacity(at + 1);
        match statements.pop() {
            Some((
                naga::Statement::If {
                    condition,
                    mut accept,
                    ..
                },
                span,
            )) => {
                accept.cull(accept.len() - 1..);
                let mut reject = naga::Block::with_capacity(tail.len());
                for (statement, span) in tail {
                    reject.push(statement, span);
                }
                for (statement, span) in statements {
                    rebuilt.push(statement, span);
                }
                rebuilt.push(
                    naga::Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            _ => unreachable!("the guard was matched above"),
        }
        *block = rebuilt;
        rewritten += 1;
    }
    match block.last_mut() {
        Some(naga::Statement::If { accept, reject, .. }) => {
            rewritten += strip_tail_void_returns(accept);
            rewritten += strip_tail_void_returns(reject);
        }
        Some(naga::Statement::Block(inner)) => rewritten += strip_tail_void_returns(inner),
        Some(naga::Statement::Switch { cases, .. }) => {
            for case in cases.iter_mut().filter(|case| !case.fall_through) {
                rewritten += strip_tail_void_returns(&mut case.body);
            }
        }
        _ => {}
    }
    rewritten
}

// MARK: Trailing return merging

/// `[.., If { c, accept: [Emit*, Return a], reject: [] }, Emit*, Return b]` at a function's top
/// level becomes `[.., Emit*, Emit*, Emit(s), Return s]` with `s = select(b, a, c)`, repeated
/// inward while the shape holds; the count merged.  Shorter, and a lone trailing `Return` is the
/// shape the single-call splice takes.  Both `Emit` runs become unconditional, so they must be
/// safe to speculate ([`emits_speculatable`]) and cheap ([`SPECULATED_ARITHMETIC_BOUND`]); what
/// they read was emitted before the guard, earlier on their own side, or needs no `Emit`, so
/// naga's block scoping holds.  `select` takes scalars and vectors only.
fn merge_trailing_returns(function: &mut naga::Function, module: &naga::Module) -> usize {
    let selectable = function.result.as_ref().is_some_and(|result| {
        matches!(
            module.types[result.ty].inner,
            naga::TypeInner::Scalar(_) | naga::TypeInner::Vector { .. }
        )
    });
    if !selectable {
        return 0;
    }
    let mut merged = 0;
    loop {
        let body = &function.body;
        let Some(&naga::Statement::Return {
            value: Some(reject),
        }) = body.last()
        else {
            break;
        };
        let mut run = body.len() - 1;
        while run > 0 && matches!(body[run - 1], naga::Statement::Emit(_)) {
            run -= 1;
        }
        let Some(guard) = run.checked_sub(1) else {
            break;
        };
        let naga::Statement::If {
            condition,
            accept,
            reject: reject_arm,
        } = &body[guard]
        else {
            break;
        };
        let Some(&naga::Statement::Return {
            value: Some(accept_value),
        }) = accept.last()
        else {
            break;
        };
        let accept_emits = &accept[..accept.len() - 1];
        if !reject_arm.is_empty()
            || !accept_emits
                .iter()
                .all(|s| matches!(s, naga::Statement::Emit(_)))
            || !emits_speculatable(
                accept_emits.iter().chain(&body[run..body.len() - 1]),
                function,
                module,
            )
            || arithmetic_nodes(accept_emits.iter(), &function.expressions)
                > SPECULATED_ARITHMETIC_BOUND
            || arithmetic_nodes(body[run..body.len() - 1].iter(), &function.expressions)
                > SPECULATED_ARITHMETIC_BOUND
        {
            break;
        }
        let condition = *condition;
        let span = naga::Span::UNDEFINED;
        let select = function.expressions.append(
            naga::Expression::Select {
                condition,
                accept: accept_value,
                reject,
            },
            span,
        );
        let mut statements: Vec<_> = std::mem::take(&mut function.body)
            .span_into_iter()
            .collect();
        statements.pop();
        let tail = statements.split_off(run);
        let accept = match statements.pop() {
            Some((naga::Statement::If { accept, .. }, _)) => accept,
            _ => unreachable!("the guard matched above"),
        };
        let mut body = naga::Block::with_capacity(statements.len() + accept.len() + tail.len() + 1);
        for (statement, span) in statements {
            body.push(statement, span);
        }
        let mut accept = accept;
        accept.cull(accept.len() - 1..);
        body.extend_block(accept);
        for (statement, span) in tail {
            body.push(statement, span);
        }
        body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(select, select)),
            span,
        );
        body.push(
            naga::Statement::Return {
                value: Some(select),
            },
            span,
        );
        function.body = body;
        merged += 1;
    }
    merged
}

/// Every expression the `Emit`s in `statements` introduce may run where its guard no longer
/// decides.  naga expressions carry no effects, so only these answer no: the
/// [`ExprClass::NOT_SPECULATABLE`] classes (a convergent or cooperative-matrix op, tied to the
/// guard's control flow by the uniformity rules; a ray-query read, tied to its object's state; an
/// expensive op, the evaluation the guard saves) and an integer `/` `%` `<<` `>>` by a runtime
/// operand: defined by WGSL, but a guarded division by zero is what such a guard exists for.
/// Float `/` `%` are IEEE on any operand.  The divisor test reads the LEAF's const-ness, not the
/// cone's.
fn emits_speculatable<'a>(
    statements: impl Iterator<Item = &'a naga::Statement>,
    function: &naga::Function,
    module: &naga::Module,
) -> bool {
    let arena = &function.expressions;
    let mut typifier = naga::front::Typifier::new();
    let resolve = naga::proc::ResolveContext::with_locals(
        module,
        &function.local_variables,
        &function.arguments,
    );
    let is_const =
        |h: naga::Handle<naga::Expression>| ExprClass::node(&arena[h]).any(ExprClass::CONST_LEAF);
    let mut is_float = |h: naga::Handle<naga::Expression>| {
        typifier.grow(h, arena, &resolve).is_ok()
            && matches!(
                typifier[h].inner_with(&module.types).scalar(),
                Some(naga::Scalar {
                    kind: naga::ScalarKind::Float,
                    ..
                })
            )
    };
    let mut speculatable = |h: naga::Handle<naga::Expression>| match arena[h] {
        ref e if ExprClass::node(e).any(ExprClass::NOT_SPECULATABLE) => false,
        naga::Expression::Binary {
            op: naga::BinaryOperator::Divide | naga::BinaryOperator::Modulo,
            left,
            right,
        } => is_const(right) || is_float(left),
        naga::Expression::Binary {
            op: naga::BinaryOperator::ShiftLeft | naga::BinaryOperator::ShiftRight,
            right,
            ..
        } => is_const(right),
        _ => true,
    };
    let mut statements = statements;
    statements.all(|statement| match statement {
        naga::Statement::Emit(range) => range.clone().all(&mut speculatable),
        _ => false,
    })
}

/// Arithmetic a merge may make unconditional on either side: no backend turns a `select` back
/// into a branch, so the arm a uniform guard skipped is work every invocation pays.  Comparisons,
/// logical operators and earlier merges' `select`s are the guards' own work and do not count; the
/// bound passes chains of cheap guarded returns and stops polynomial arms.
const SPECULATED_ARITHMETIC_BOUND: usize = 16;

/// The [`ExprClass::ARITHMETIC`] nodes the `Emit`s in `statements`
/// introduce.
fn arithmetic_nodes<'a>(
    statements: impl Iterator<Item = &'a naga::Statement>,
    arena: &naga::Arena<naga::Expression>,
) -> usize {
    statements
        .filter_map(|statement| match statement {
            naga::Statement::Emit(range) => Some(range.clone()),
            _ => None,
        })
        .flatten()
        .filter(|&h| ExprClass::node(&arena[h]).any(ExprClass::ARITHMETIC))
        .count()
}

// MARK: Tests

#[cfg(test)]
#[path = "dead_branch_tests.rs"]
mod tests;
