//! The expressions that must bind a `let` whatever the bytes say: loads whose place is written
//! before a use, and work a use would drag into a loop.

use super::twins::Twins;
use crate::analysis::{Effect, FnEffects, statement_effects};
use crate::handle_set::{HandleMap, HandleSet};
use crate::ir::visit::visit_expression_children;
use crate::ir::visit::{Scope, Slot, Visitor, walk_block};
use crate::passes::expr_util::{RefCount, const_index_value, is_expensive_expr};
use rustc_hash::FxHashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlaceRoot {
    Local(naga::Handle<naga::LocalVariable>),
    Global(naga::Handle<naga::GlobalVariable>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Refine {
    Whole,
    /// A statically known field / element index off the root.
    Field(u32),
    /// A dynamic or otherwise unknown index.
    Opaque,
}

/// A pointer's memory location: its root variable plus one level of refinement.
#[derive(Clone, Copy)]
struct Place {
    root: PlaceRoot,
    refine: Refine,
}

/// `false` only for proven-disjoint places: other roots, or one root at distinct constant indices.
fn places_may_alias(a: Place, b: Place) -> bool {
    if a.root != b.root {
        return false;
    }
    match (a.refine, b.refine) {
        (Refine::Field(x), Refine::Field(y)) => x == y,
        _ => true,
    }
}

/// The [`Place`] of `pointer`; deeper accesses keep the first level's refinement (sub-locations
/// of one component alias).  `None` when the root is no variable (a function-argument pointer).
fn resolve_place(
    pointer: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> Option<Place> {
    match &expressions[pointer] {
        naga::Expression::LocalVariable(l) => Some(Place {
            root: PlaceRoot::Local(*l),
            refine: Refine::Whole,
        }),
        naga::Expression::GlobalVariable(g) => Some(Place {
            root: PlaceRoot::Global(*g),
            refine: Refine::Whole,
        }),
        naga::Expression::AccessIndex { base, index } => {
            let base_place = resolve_place(*base, expressions)?;
            if matches!(base_place.refine, Refine::Whole) {
                Some(Place {
                    root: base_place.root,
                    refine: Refine::Field(*index),
                })
            } else {
                Some(base_place)
            }
        }
        naga::Expression::Access { base, index } => {
            let base_place = resolve_place(*base, expressions)?;
            if matches!(base_place.refine, Refine::Whole) {
                let refine = const_index_value(*index, expressions)
                    .and_then(|v| u32::try_from(v).ok())
                    .map(Refine::Field)
                    .unwrap_or(Refine::Opaque);
                Some(Place {
                    root: base_place.root,
                    refine,
                })
            } else {
                Some(base_place)
            }
        }
        _ => None,
    }
}

/// Whether a callee or another invocation can write `g`, staling a load of it.
fn global_is_writable(module: &naga::Module, g: naga::Handle<naga::GlobalVariable>) -> bool {
    match module.global_variables[g].space {
        naga::AddressSpace::Uniform
        | naga::AddressSpace::Handle
        | naga::AddressSpace::Immediate => false,
        naga::AddressSpace::Storage { access } => access.contains(naga::StorageAccess::STORE),
        _ => true,
    }
}

/// Whether texture global `g` is a STORE-access storage texture, whose `textureLoad` a
/// `textureStore` / `textureAtomic` (here or in a callee) can stale; [`global_is_writable`]
/// reports every `Handle`-space global immutable.  A binding array of them is peeled one level
/// (binding arrays do not nest).
fn image_is_writable_storage(module: &naga::Module, g: naga::Handle<naga::GlobalVariable>) -> bool {
    let mut inner = &module.types[module.global_variables[g].ty].inner;
    if let naga::TypeInner::BindingArray { base, .. } = inner {
        inner = &module.types[*base].inner;
    }
    matches!(
        inner,
        naga::TypeInner::Image {
            class: naga::ImageClass::Storage { access, .. },
            ..
        } if access.contains(naga::StorageAccess::STORE)
    )
}

/// A statement's write: to a [`Place`], or to any writable global.
enum WriteEffect {
    Place(Place),
    /// A callee, a barrier or a store through a parameter pointer: stales every global-rooted
    /// load and every placeless one, a parameter pointer possibly targeting a global.
    Globals,
}

impl WriteEffect {
    fn invalidates(&self, load: &Option<Place>) -> bool {
        match self {
            WriteEffect::Globals => match load {
                None => true,
                Some(p) => matches!(p.root, PlaceRoot::Global(_)),
            },
            WriteEffect::Place(w) => match load {
                // A placeless load (a parameter pointer) reads caller memory or a global, never
                // a local of this function.
                None => !matches!(w.root, PlaceRoot::Local(_)),
                Some(p) => places_may_alias(*w, *p),
            },
        }
    }
}

/// An emitted load still in flight, and whether its place was written since its `Emit`.
#[derive(Clone)]
struct PendingLoad {
    place: Option<Place>,
    written: bool,
}

#[derive(Clone, Default)]
struct Pending {
    loads: FxHashMap<naga::Handle<naga::Expression>, PendingLoad>,
    /// Whether any load is written; exact, since `written` only flips on and no load leaves.
    any_written: bool,
}

/// Visit marks as generation stamps, so starting a walk is a counter bump, not a fresh set.
struct Visited {
    stamps: Vec<u32>,
    generation: u32,
}

impl Visited {
    fn new(expression_count: usize) -> Self {
        Self {
            stamps: vec![0; expression_count],
            generation: 0,
        }
    }

    fn walk(&mut self) -> Walk<'_> {
        self.generation += 1;
        Walk(self)
    }
}

/// One walk's marks; only [`Visited::walk`] makes one, so none starts on stale marks.
struct Walk<'a>(&'a mut Visited);

impl Walk<'_> {
    /// `true` the first time `h` is entered in this walk.
    fn enter(&mut self, h: naga::Handle<naga::Expression>) -> bool {
        let slot = &mut self.0.stamps[h.index()];
        if *slot == self.0.generation {
            false
        } else {
            *slot = self.0.generation;
            true
        }
    }
}

/// Joins two successor states into `a`: written on either path is written after the join, and
/// a branch-local load outliving its branch stays tracked.  Commutative, so a caller may run one
/// successor over the pre-branch state in place and fold the other in.
fn merge_pending_into(a: &mut Pending, b: Pending) {
    a.any_written |= b.any_written;
    for (h, pl) in b.loads {
        a.loads
            .entry(h)
            .and_modify(|e| e.written |= pl.written)
            .or_insert(pl);
    }
}

/// Binds every written in-flight load in `root`'s cone: it is read after its place was
/// overwritten.  An explicit stack: a cone is as deep as a chain of dependent `let`s, which can
/// outrun the wasm build's call stack.
fn flag_used_loads(
    root: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    pending: &Pending,
    must_bind: &mut HandleSet<naga::Expression>,
    walk: &mut Walk<'_>,
) {
    let mut stack = vec![root];
    while let Some(h) = stack.pop() {
        if !walk.enter(h) {
            continue;
        }
        if let Some(pl) = pending.loads.get(&h)
            && pl.written
        {
            must_bind.insert(h);
            // Its `let` at its own `Emit` freezes its whole cone before the write, so no child
            // needs pinning here; a child used elsewhere is pinned at that use (each statement
            // walks afresh).
            continue;
        }
        visit_expression_children(&expressions[h], |child| stack.push(child));
    }
}

/// A use is flagged only when some load is written; skipping the walk otherwise keeps a chain
/// of dependent `let`s linear.
fn any_written(pending: &Pending) -> bool {
    pending.any_written
}

/// One function's in-flight-load analysis; the pending state is an argument because branches
/// fork it.
struct LoadAnalysis<'a> {
    expressions: &'a naga::Arena<naga::Expression>,
    module: &'a naga::Module,
    fn_effects: &'a [FnEffects],
    must_bind: HandleSet<naga::Expression>,
    visited: Visited,
}

impl LoadAnalysis<'_> {
    /// Every [`WriteEffect`] of one statement, nested blocks aside: [`statement_effects`]
    /// resolved to places, a placeless pointer or texture being a parameter's (any global, never
    /// a local).  `Globals` also stales private-space loads, a harmless over-binding.
    fn write_effects(&self, stmt: &naga::Statement, out: &mut Vec<WriteEffect>) {
        statement_effects(
            stmt,
            &mut |callee| self.fn_effects[callee.index()],
            &mut |effect| match effect {
                Effect::Write(pointer) | Effect::ImageWrite(pointer) => {
                    out.push(match resolve_place(pointer, self.expressions) {
                        Some(p) => WriteEffect::Place(p),
                        None => WriteEffect::Globals,
                    })
                }
                Effect::Globals => out.push(WriteEffect::Globals),
                Effect::Observable => {}
            },
        );
    }

    /// Marks written every in-flight load one of `effects` may alias; monotone, so idempotent
    /// across the loop pre-mark and the linear pass.
    fn apply_writes(effects: &[WriteEffect], pending: &mut Pending) {
        if effects.is_empty() {
            return;
        }
        for pl in pending.loads.values_mut() {
            if !pl.written && effects.iter().any(|e| e.invalidates(&pl.place)) {
                pl.written = true;
                pending.any_written = true;
            }
        }
    }

    fn flag_used(&mut self, root: naga::Handle<naga::Expression>, pending: &Pending) {
        if !any_written(pending) {
            return;
        }
        let mut walk = self.visited.walk();
        flag_used_loads(
            root,
            self.expressions,
            pending,
            &mut self.must_bind,
            &mut walk,
        );
    }

    fn block(&mut self, block: &naga::Block, pending: &mut Pending) {
        for stmt in block.iter() {
            self.statement(stmt, pending);
        }
    }

    fn statement(&mut self, stmt: &naga::Statement, pending: &mut Pending) {
        use naga::Statement as S;
        match stmt {
            S::Emit(range) => {
                // Uses first: no write occurs within an `Emit`, and a load defined in this range
                // is not pending yet, so a sibling consuming it is rightly not flagged.
                if any_written(pending) {
                    let mut walk = self.visited.walk();
                    for h in range.clone() {
                        flag_used_loads(
                            h,
                            self.expressions,
                            pending,
                            &mut self.must_bind,
                            &mut walk,
                        );
                    }
                }
                for h in range.clone() {
                    // Only a read-only global's load is never staled.
                    let global_root = |place: &Option<Place>| match place {
                        Some(Place {
                            root: PlaceRoot::Global(g),
                            ..
                        }) => Some(*g),
                        _ => None,
                    };
                    let place = match &self.expressions[h] {
                        naga::Expression::Load { pointer } => {
                            let place = resolve_place(*pointer, self.expressions);
                            if global_root(&place)
                                .is_some_and(|g| !global_is_writable(self.module, g))
                            {
                                continue;
                            }
                            place
                        }
                        // A texture parameter resolves to no place and stays tracked: a
                        // callee may store to it.
                        naga::Expression::ImageLoad { image, .. } => {
                            let place = resolve_place(*image, self.expressions);
                            if global_root(&place)
                                .is_some_and(|g| !image_is_writable_storage(self.module, g))
                            {
                                continue;
                            }
                            place
                        }
                        // The query's current traversal state, which a later
                        // `Statement::RayQuery` writes; always function-space, so no gate.
                        naga::Expression::RayQueryGetIntersection { query, .. }
                        | naga::Expression::RayQueryVertexPositions { query, .. } => {
                            resolve_place(*query, self.expressions)
                        }
                        _ => continue,
                    };
                    pending.loads.insert(
                        h,
                        PendingLoad {
                            place,
                            written: false,
                        },
                    );
                }
            }
            S::Block(inner) => self.block(inner, pending),
            S::If {
                condition,
                accept,
                reject,
            } => {
                self.flag_used(*condition, pending);
                let mut accept_state = pending.clone();
                self.block(accept, &mut accept_state);
                self.block(reject, pending);
                merge_pending_into(pending, accept_state);
            }
            S::Switch { selector, cases } => {
                self.flag_used(*selector, pending);
                if cases.iter().any(|c| c.fall_through) {
                    // One state threaded through the cases: assuming a directly entered case
                    // ran after its predecessors only over-binds.
                    for case in cases {
                        self.block(&case.body, pending);
                    }
                } else {
                    // Exclusive cases: each from the pre-switch state, the last in place, then
                    // the union of the post-states.
                    let mut merged: Option<Pending> = None;
                    for case in &cases[..cases.len().saturating_sub(1)] {
                        let mut case_state = pending.clone();
                        self.block(&case.body, &mut case_state);
                        match &mut merged {
                            None => merged = Some(case_state),
                            Some(m) => merge_pending_into(m, case_state),
                        }
                    }
                    if let Some(last) = cases.last() {
                        self.block(&last.body, pending);
                    }
                    if let Some(m) = merged {
                        merge_pending_into(pending, m);
                    }
                }
            }
            S::Loop {
                body,
                continuing,
                break_if,
            } => {
                // Back-edge: a write anywhere in the loop runs between an outer load and a
                // next-iteration use, so pre-mark every outer load the loop may write.
                let mut loop_writes = Vec::new();
                for block in [body, continuing] {
                    crate::ir::visit::for_each_statement(block, &mut |stmt| {
                        self.write_effects(stmt, &mut loop_writes)
                    });
                }
                Self::apply_writes(&loop_writes, pending);
                // A load emitted inside re-evaluates each iteration (only memory crosses the
                // back-edge), so one linear pass is exact for it.
                self.block(body, pending);
                self.block(continuing, pending);
                if let Some(h) = break_if {
                    self.flag_used(*h, pending);
                }
            }
            // Leaf statement: operands are uses, then its writes apply.
            _ => {
                if any_written(pending) {
                    let mut walk = self.visited.walk();
                    crate::ir::visit::visit_statement_expression_handles(stmt, false, &mut |h| {
                        flag_used_loads(
                            h,
                            self.expressions,
                            pending,
                            &mut self.must_bind,
                            &mut walk,
                        );
                    });
                }
                let mut effects = Vec::new();
                self.write_effects(stmt, &mut effects);
                Self::apply_writes(&effects, pending);
            }
        }
    }
}

/// Every expression of `func` that must bind a `let`: a `Load` whose place is written between
/// its `Emit` and a use (inlined, it would read the post-write value), and [`loop_sunk_work`].
/// The load analysis is one forward pass over the statement tree that over-approximates the
/// hazard, binding being always safe: unresolved places, branches, loops and barriers bind
/// conservatively, and a call writes what its summary says.  `ref_counts`: the census with the
/// twins merged, before the compose and initializer discounts.
pub(super) fn compute_must_bind(
    func: &naga::Function,
    module: &naga::Module,
    fn_effects: &[FnEffects],
    ref_counts: &[RefCount],
) -> HandleSet<naga::Expression> {
    let mut analysis = LoadAnalysis {
        expressions: &func.expressions,
        module,
        fn_effects,
        must_bind: Default::default(),
        visited: Visited::new(func.expressions.len()),
    };
    analysis.block(&func.body, &mut Pending::default());
    let mut must_bind = analysis.must_bind;
    let mut sunk = HandleSet::default();
    loop_sunk_work(func, module, &Bindings::Modelled { ref_counts }, &mut sunk);
    must_bind.extend(sunk.iter().copied());
    must_bind
}

// MARK: Loop-sunk work

/// Whether re-running `h` each iteration of a loop it was emitted outside costs: an image op,
/// arithmetic, a load of a buffer, uniform, workgroup or immediate variable, or an array or struct
/// constructor (storage per evaluation).  A private load is register-promoted downstream and
/// moves freely; derivatives and implicit-LOD samples are pinned by uniformity anyway.
fn is_loop_sinkable_work(
    h: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    module: &naga::Module,
) -> bool {
    match &expressions[h] {
        e if is_expensive_expr(e) => true,
        naga::Expression::Binary { .. }
        | naga::Expression::Math { .. }
        | naga::Expression::Select { .. }
        | naga::Expression::Relational { .. } => true,
        naga::Expression::Load { pointer } => match resolve_place(*pointer, expressions) {
            Some(Place {
                root: PlaceRoot::Global(g),
                ..
            }) => matches!(
                module.global_variables[g].space,
                naga::AddressSpace::Storage { .. }
                    | naga::AddressSpace::Uniform
                    | naga::AddressSpace::WorkGroup
                    | naga::AddressSpace::Immediate
            ),
            _ => false,
        },
        naga::Expression::Compose { ty, .. } => matches!(
            module.types[*ty].inner,
            naga::TypeInner::Array { .. } | naga::TypeInner::Struct { .. }
        ),
        _ => false,
    }
}

pub(super) fn has_loop(func: &naga::Function) -> bool {
    crate::ir::visit::any_statement(&func.body, &mut |s| {
        matches!(s, naga::Statement::Loop { .. })
    })
}

/// What [`loop_sunk_work`] knows of where each expression renders.
pub(super) enum Bindings<'a> {
    /// Before the render: a consumer of two or more references binds (its cone walked at its
    /// `Emit`) unless it is a variable-rooted pointer chain; the bytes may still inline it, so
    /// work it holds is pinned when reached from a loop all the same.
    Modelled { ref_counts: &'a [RefCount] },
    /// After the render: the names the emitter gave, a stashed call's text being none; exact, so
    /// what renders as a name is never reported.
    Rendered {
        names: &'a HandleMap<naga::Expression, String>,
        stashed: &'a HandleSet<naga::Expression>,
        twins: &'a Twins,
    },
}

impl Bindings<'_> {
    /// Whether `h` is known to render as a name.
    fn certain(&self, h: naga::Handle<naga::Expression>) -> bool {
        match self {
            Bindings::Modelled { .. } => false,
            Bindings::Rendered { names, stashed, .. } => {
                names.contains_key(h) && !stashed.contains(h)
            }
        }
    }

    /// Whether `h` is a twin rendering as its first spelling's name: none of its cone renders.
    fn reuses(&self, h: naga::Handle<naga::Expression>) -> bool {
        match self {
            Bindings::Modelled { .. } => false,
            Bindings::Rendered { names, twins, .. } => twins.is_twin(h) && names.contains_key(h),
        }
    }

    /// Whether `h` renders at its `Emit`, its cone walked there.
    fn bound(
        &self,
        h: naga::Handle<naga::Expression>,
        expressions: &naga::Arena<naga::Expression>,
    ) -> bool {
        match self {
            Bindings::Modelled { ref_counts } => {
                ref_counts[h.index()] >= 2 && resolve_place(h, expressions).is_none()
            }
            Bindings::Rendered { .. } => self.certain(h),
        }
    }

    /// Whether `h`'s `Emit` starts a walk (a single-consumer value is reached from its consumer).
    fn walked_from_emit(&self, h: naga::Handle<naga::Expression>) -> bool {
        match self {
            Bindings::Modelled { ref_counts } => ref_counts[h.index()] >= 2,
            Bindings::Rendered { .. } => self.certain(h),
        }
    }
}

/// Work ([`is_loop_sinkable_work`]) emitted outside a loop and consumed inside it, into `sunk`:
/// rendered at its use it re-runs every iteration, and platform compilers do not hoist it back
/// (Apple's front-end keeps sunk uniform loads and `normalize`, a fetch never crosses a loop with
/// other memory traffic), so a `let` keeps the input's loop depth.
///
/// Render position follows `bindings`: a bound consumer's cone renders at its `Emit`, an inlined
/// one's at its use, a pinned node at its `Emit` whatever its count (valid: its operands are in
/// scope there and naga's `Load` reads at the `Emit`).  Modelled, the walk pins what the model
/// guesses; rendered, it reports what the bytes inlined into a loop after all, and the function
/// renders again with those pinned.
pub(super) fn loop_sunk_work(
    func: &naga::Function,
    module: &naga::Module,
    bindings: &Bindings<'_>,
    sunk: &mut HandleSet<naga::Expression>,
) {
    let expressions = &func.expressions;
    if !has_loop(func) {
        return;
    }
    // Loop depth of each `Emit`; `u16::MAX` where none covers the handle (no cone to sink).
    struct EmitDepths(Vec<u16>, u16);
    impl Visitor for EmitDepths {
        fn stmt(&mut self, _: &naga::Statement, scope: Scope) -> bool {
            self.1 = scope.loop_depth;
            true
        }
        fn handle(&mut self, h: naga::Handle<naga::Expression>, slot: Slot) {
            if slot == Slot::Emitted {
                self.0[h.index()] = self.1;
            }
        }
    }
    let mut depths = EmitDepths(vec![u16::MAX; expressions.len()], 0);
    walk_block(&func.body, Scope::default(), &mut depths);
    let emit_depth = depths.0;

    struct Walk<'a> {
        expressions: &'a naga::Arena<naga::Expression>,
        module: &'a naga::Module,
        bindings: &'a Bindings<'a>,
        emit_depth: &'a [u16],
        /// Bound consumers descend once, at their own `Emit` depth.
        entered: Vec<bool>,
        sunk: &'a mut HandleSet<naga::Expression>,
        /// The walked statement's loop depth, and its `break if`, which runs once per iteration
        /// of the loop it ends: that loop's depth, not the enclosing one.
        depth: u16,
        break_if: Option<naga::Handle<naga::Expression>>,
    }
    impl Walk<'_> {
        /// `h`, reached from loop depth `depth`, renders there unless bound; descends where it
        /// renders.
        fn render(&mut self, h: naga::Handle<naga::Expression>, depth: u16) {
            let i = h.index();
            let emitted = self.emit_depth[i] != u16::MAX;
            if !emitted || self.bindings.reuses(h) {
                return;
            }
            let sinks = depth > self.emit_depth[i]
                && !self.bindings.certain(h)
                && is_loop_sinkable_work(h, self.expressions, self.module);
            if sinks {
                self.sunk.insert(h);
            }
            let bound = sinks || self.bindings.bound(h, self.expressions);
            let depth = if bound {
                if std::mem::replace(&mut self.entered[i], true) {
                    return;
                }
                self.emit_depth[i]
            } else {
                depth
            };
            visit_expression_children(&self.expressions[h], |c| self.render(c, depth));
        }
    }
    impl Visitor for Walk<'_> {
        fn stmt(&mut self, stmt: &naga::Statement, scope: Scope) -> bool {
            self.depth = scope.loop_depth;
            self.break_if = match stmt {
                naga::Statement::Loop { break_if, .. } => *break_if,
                _ => None,
            };
            true
        }
        fn handle(&mut self, h: naga::Handle<naga::Expression>, slot: Slot) {
            match slot {
                Slot::Emitted if self.bindings.walked_from_emit(h) => self.render(h, self.depth),
                Slot::Operand => {
                    let depth = self.depth + u16::from(Some(h) == self.break_if);
                    self.render(h, depth);
                }
                Slot::Emitted | Slot::Result | Slot::WritePointer => {}
            }
        }
    }
    walk_block(
        &func.body,
        Scope::default(),
        &mut Walk {
            expressions,
            module,
            bindings,
            emit_depth: &emit_depth,
            entered: vec![false; expressions.len()],
            sunk,
            depth: 0,
            break_if: None,
        },
    );
}
