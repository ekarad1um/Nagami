//! Statement emission: each [`naga::Block`] in source order, `Loop`s rebuilt as `for` where the
//! header gates allow, and the use-detection those gates read.

use crate::error::Error;

use super::core::{ByteDecision, FunctionCtx, Generator};
use super::literal_site::{LiteralSite, stmt_hint};
use super::syntax::{expression_kind, statement_kind};
use crate::handle_set::{HandleMap, HandleSet};

/// A function-tail statement without the void `return;` its arms end in (`None` when unchanged):
/// falling off an if-arm, a switch case or a block in tail position ends the function, and naga's
/// `ensure_block_returns` re-adds the returns on every re-parse, one more `else{return;}` per round
/// trip. Loops keep theirs (a return exits the loop, falling off its body does not), as do
/// fall-through cases, whose tail flows into the next case.
fn elide_tail_void_returns(stmt: &naga::Statement) -> Option<naga::Statement> {
    fn rewrite_block(block: &naga::Block) -> Option<naga::Block> {
        let len = block.len();
        let last = block.iter().last()?;
        let replacement: Option<Option<naga::Statement>> = match last {
            naga::Statement::Return { value: None } => Some(None),
            other => elide_tail_void_returns(other).map(Some),
        };
        let replacement = replacement?;
        let mut rebuilt = naga::Block::with_capacity(len);
        for stmt in block.iter().take(len - 1) {
            rebuilt.push(stmt.clone(), naga::Span::UNDEFINED);
        }
        if let Some(stmt) = replacement {
            rebuilt.push(stmt, naga::Span::UNDEFINED);
        }
        Some(rebuilt)
    }

    match stmt {
        naga::Statement::If {
            condition,
            accept,
            reject,
        } => {
            let new_accept = rewrite_block(accept);
            let new_reject = rewrite_block(reject);
            if new_accept.is_none() && new_reject.is_none() {
                return None;
            }
            Some(naga::Statement::If {
                condition: *condition,
                accept: new_accept.unwrap_or_else(|| accept.clone()),
                reject: new_reject.unwrap_or_else(|| reject.clone()),
            })
        }
        naga::Statement::Switch { selector, cases } => {
            let rewrites: Vec<Option<naga::Block>> = cases
                .iter()
                .map(|c| {
                    if c.fall_through {
                        None
                    } else {
                        rewrite_block(&c.body)
                    }
                })
                .collect();
            if rewrites.iter().all(Option::is_none) {
                return None;
            }
            Some(naga::Statement::Switch {
                selector: *selector,
                cases: cases
                    .iter()
                    .zip(rewrites)
                    .map(|(c, rw)| naga::SwitchCase {
                        value: c.value,
                        body: rw.unwrap_or_else(|| c.body.clone()),
                        fall_through: c.fall_through,
                    })
                    .collect(),
            })
        }
        naga::Statement::Block(inner) => rewrite_block(inner).map(naga::Statement::Block),
        _ => None,
    }
}

/// Cap on one expression's rendered nesting, in quarter levels ([`render_weight`]). tint's parser
/// allows 128 frames, one per call, index or paren level and per unary operator, shared with the
/// enclosing braces and statement (the self-check enforces the sum, [`crate::text::parse_depth`]),
/// so this keeps one expression to 64 call/paren or 32 unary levels. Single-use `let` inlining is
/// the only unbounded depth source; a chain binds at most one node past the cap.
const MAX_RENDER_DEPTH: u16 = 256;

/// One rendered level in [`MAX_RENDER_DEPTH`] units: a call, an index, a parenthesis, or the
/// identifier a bound value renders as.
const LEVEL_WEIGHT: u16 = 4;

/// What `expr` adds over its deepest operand, for every depth walk: a `Unary` costs tint two levels
/// (`-(...)`), anything else one.
fn render_weight(expr: &naga::Expression) -> u16 {
    match expr {
        naga::Expression::Unary { .. } => 2 * LEVEL_WEIGHT,
        _ => LEVEL_WEIGHT,
    }
}

/// Whether a `let` of a `len`-byte value read `refs` times saves bytes: inline, every use prints it
/// (`parens` of them wrapped); bound, `let N=E;` prints it once and each use spells `name`.
pub(super) fn binding_pays(
    refs: usize,
    parens: usize,
    len: usize,
    name: usize,
    beautify: bool,
) -> bool {
    refs * len + 2 * parens > super::syntax::let_cost(refs, name, len, beautify)
}

/// How often the text of `root` spells `target`, a header preload bound to inline
/// `workgroupUniformLoad(&p)` text: a header binds nothing, so each DAG path re-emits it (memoised
/// per node, so linear). A path through a short-circuit right operand counts two: it runs zero or
/// one times, never the exactly once the caller demands.
fn count_inline_emissions(
    root: naga::Handle<naga::Expression>,
    target: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    cache: &mut HandleMap<naga::Expression, usize>,
) -> usize {
    if root == target {
        return 1;
    }
    if let Some(&c) = cache.get(root) {
        return c;
    }
    let conditional = crate::passes::expr_util::short_circuit_rhs(&expressions[root]);
    // Saturating: a chain of shared diamonds has exponentially many paths,
    // and a wrapped count could read as the one the caller accepts.
    let mut total = 0usize;
    crate::ir::visit::visit_expression_children(&expressions[root], |child| {
        let paths = count_inline_emissions(child, target, expressions, cache);
        total = total.saturating_add(if Some(child) == conditional && paths > 0 {
            2
        } else {
            paths
        });
    });
    cache.insert(root, total);
    total
}

/// [`count_inline_emissions`] summed over a for-update statement's operands, one cache for all.
fn count_update_stmt_emissions(
    stmt: &naga::Statement,
    target: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    cache: &mut HandleMap<naga::Expression, usize>,
) -> usize {
    let mut total = 0usize;
    crate::ir::visit::visit_statement_operands(stmt, false, &mut |h| {
        total = total.saturating_add(count_inline_emissions(h, target, expressions, cache));
    });
    total
}

/// A `Loop` parsed as a `for`: the emitter and every gate read one parse, so they cannot drift.
pub(super) struct ForLoopShape<'a> {
    /// `(pointer, result)` of each leading body `WorkGroupUniformLoad`.
    pub(super) guard_preloads: Vec<(
        naga::Handle<naga::Expression>,
        naga::Handle<naga::Expression>,
    )>,
    /// Body indices of those preloads (excluded from the for-body).
    pub(super) guard_preload_stmt_indices: Vec<usize>,
    /// Body index of the if-break guard.
    pub(super) guard_idx: usize,
    pub(super) condition: naga::Handle<naga::Expression>,
    /// The guard is `if cond { break; }` (exit form; negate for `for`).
    pub(super) needs_negation: bool,
    /// `(pointer, result)` of each leading `continuing` `WorkGroupUniformLoad`.
    pub(super) update_preloads: Vec<(
        naga::Handle<naga::Expression>,
        naga::Handle<naga::Expression>,
    )>,
    /// The single core `continuing` statement; its kind is not validated here.
    pub(super) update_stmt: Option<&'a naga::Statement>,
}

/// The [`ForLoopShape`] of a `Loop`; `None` for a `break_if`, no leading if-break guard (past
/// `Emit`s and `WorkGroupUniformLoad` preloads) or more than one core `continuing` statement.
/// Structural only: [`emittable_for_loop_shape`] applies the policies.
pub(super) fn parse_for_loop_shape<'a>(
    body: &'a naga::Block,
    continuing: &'a naga::Block,
    break_if: &Option<naga::Handle<naga::Expression>>,
) -> Option<ForLoopShape<'a>> {
    if break_if.is_some() {
        return None;
    }

    let body_stmts: Vec<_> = body.iter().collect();
    let mut guard_preloads = Vec::new();
    let mut guard_preload_stmt_indices = Vec::new();
    let mut guard_idx = 0;
    while guard_idx < body_stmts.len() {
        match body_stmts[guard_idx] {
            naga::Statement::Emit(_) => guard_idx += 1,
            naga::Statement::WorkGroupUniformLoad { pointer, result } => {
                guard_preloads.push((*pointer, *result));
                guard_preload_stmt_indices.push(guard_idx);
                guard_idx += 1;
            }
            _ => break,
        }
    }
    if guard_idx >= body_stmts.len() {
        return None;
    }
    let (condition, needs_negation) = match body_stmts[guard_idx] {
        // `if cond {} else { break; }` - cond is the continue condition.
        naga::Statement::If {
            condition,
            accept,
            reject,
        } if accept.is_empty()
            && reject.len() == 1
            && matches!(reject.iter().next(), Some(naga::Statement::Break)) =>
        {
            (*condition, false)
        }
        // `if cond { break; }` - cond is the exit condition (negate for `for`).
        naga::Statement::If {
            condition,
            accept,
            reject,
        } if reject.is_empty()
            && accept.len() == 1
            && matches!(accept.iter().next(), Some(naga::Statement::Break)) =>
        {
            (*condition, true)
        }
        _ => return None,
    };

    let mut update_preloads = Vec::new();
    let mut update_stmt: Option<&naga::Statement> = None;
    for s in continuing.iter() {
        match s {
            naga::Statement::Emit(_) => continue,
            naga::Statement::WorkGroupUniformLoad { pointer, result } if update_stmt.is_none() => {
                update_preloads.push((*pointer, *result));
            }
            _ => {
                if update_stmt.is_some() {
                    return None;
                }
                update_stmt = Some(s);
            }
        }
    }

    Some(ForLoopShape {
        guard_preloads,
        guard_preload_stmt_indices,
        guard_idx,
        condition,
        needs_negation,
        update_preloads,
        update_stmt,
    })
}

/// Whether a header expression is a unary over `T1(T2(x))`, which Dawn's MSL writer misparses
/// ([`super::const_hazard::msl_cast_ambiguity_operand`]): a header has no room for the fixing `let`
/// (above the loop it would freeze a value the loop updates), so the loop stays a `loop`.
pub(super) fn for_header_has_msl_cast_ambiguity(
    shape: &ForLoopShape,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    let mut pending = vec![shape.condition];
    if let Some(stmt) = shape.update_stmt {
        crate::ir::visit::visit_statement_expression_handles(stmt, false, &mut |h| pending.push(h));
    }
    // Cone-sized, not arena-sized: a header is small and this runs per loop.
    let mut seen = std::collections::BTreeSet::new();
    while let Some(h) = pending.pop() {
        if !seen.insert(h) {
            continue;
        }
        if super::const_hazard::msl_cast_ambiguity_operand_in(expressions, &|_| false, h).is_some()
        {
            return true;
        }
        crate::ir::visit::visit_expression_children(&expressions[h], |c| pending.push(c));
    }
    false
}

/// The [`ForLoopShape`] that prints as a `for`, or `None`: every gate but the init slot, which
/// needs the emission context. The one predicate for the emitter and `find_for_loop_vars`: a gate
/// in only one of them leaves a counter undeclared or declares it twice.
pub(super) fn emittable_for_loop_shape<'a>(
    body: &'a naga::Block,
    continuing: &'a naga::Block,
    break_if: &Option<naga::Handle<naga::Expression>>,
    expressions: &naga::Arena<naga::Expression>,
    must_bind: &HandleSet<naga::Expression>,
) -> Option<ForLoopShape<'a>> {
    let shape = parse_for_loop_shape(body, continuing, break_if)?;
    // Only Store / Call / ImageStore fit the update slot.
    if let Some(stmt) = shape.update_stmt
        && !matches!(
            stmt,
            naga::Statement::Store { .. }
                | naga::Statement::Call { .. }
                | naga::Statement::ImageStore { .. }
        )
    {
        return None;
    }
    (for_loop_preload_inlining_is_safe(&shape, body, continuing, expressions, must_bind)
        && !for_header_exceeds_depth_cap(&shape, expressions)
        && !for_header_has_msl_cast_ambiguity(&shape, expressions)
        && !for_header_repeats_work(&shape, body, continuing, expressions))
    .then_some(shape)
}

/// Whether the header would repeat the guard's work: a header binds nothing, so a value computed
/// ahead of the guard (an operator, a builtin, a sample, a derivative) that the rest of the loop
/// reads again would render in the header and again in the body every iteration (a sample whose
/// `.x` the guard tests and whose `.y` the body accumulates).
pub(super) fn for_header_repeats_work(
    shape: &ForLoopShape,
    body: &naga::Block,
    continuing: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    let lifted = for_header_cone(shape, body, expressions);
    let work: HandleSet<naga::Expression> = lifted
        .iter()
        .copied()
        .filter(|&h| {
            crate::analysis::ExprClass::node(&expressions[h]).any(
                crate::analysis::ExprClass::ARITHMETIC
                    | crate::analysis::ExprClass::EXPENSIVE
                    | crate::analysis::ExprClass::DERIVATIVE
                    | crate::analysis::ExprClass::CONVERGENT,
            )
        })
        .collect();
    if work.is_empty() {
        return false;
    }
    let mut stack = Vec::new();
    for stmt in body
        .iter()
        .skip(shape.guard_idx + 1)
        .chain(continuing.iter())
    {
        crate::ir::visit::visit_statement_expression_handles(stmt, false, &mut |h| stack.push(h));
    }
    let mut seen = HandleSet::default();
    while let Some(h) = stack.pop() {
        if !seen.insert(h) {
            continue;
        }
        if work.contains(h) {
            return true;
        }
        crate::ir::visit::visit_expression_children(&expressions[h], |c| stack.push(c));
    }
    false
}

/// The guard condition's cone among the `Emit`s ahead of the guard: what a header renders inline
/// in the body's stead.
pub(super) fn for_header_cone(
    shape: &ForLoopShape,
    body: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
) -> HandleSet<naga::Expression> {
    let mut ahead = HandleSet::default();
    for stmt in body.iter().take(shape.guard_idx) {
        if let naga::Statement::Emit(range) = stmt {
            for h in range.clone() {
                ahead.insert(h);
            }
        }
    }
    let mut cone = HandleSet::default();
    let mut stack = vec![shape.condition];
    while let Some(h) = stack.pop() {
        if ahead.contains(h) && cone.insert(h) {
            crate::ir::visit::visit_expression_children(&expressions[h], |c| stack.push(c));
        }
    }
    cone
}

/// Whether a header clause (condition, update, preload pointer) nests past [`MAX_RENDER_DEPTH`]:
/// it bypasses the `Emit` depth gate, so an over-deep one keeps the `loop` form, where the gate
/// binds it. Blind to bindings on purpose: the counter-`var` analysis asks before any name exists
/// and must hear what the emitter hears.
pub(super) fn for_header_exceeds_depth_cap(
    shape: &ForLoopShape,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    // Cone-sized memo: a dense one would zero the whole arena per loop.
    fn depth(
        h: naga::Handle<naga::Expression>,
        expressions: &naga::Arena<naga::Expression>,
        memo: &mut std::collections::BTreeMap<naga::Handle<naga::Expression>, u16>,
    ) -> u16 {
        if let Some(&d) = memo.get(&h) {
            return d;
        }
        let mut children = Vec::new();
        crate::ir::visit::visit_expression_children(&expressions[h], |c| children.push(c));
        let mut max_child = 0u16;
        for child in children {
            max_child = max_child.max(depth(child, expressions, memo));
        }
        let d = max_child.saturating_add(render_weight(&expressions[h]));
        memo.insert(h, d);
        d
    }
    let mut memo = std::collections::BTreeMap::new();
    let mut exceeded = depth(shape.condition, expressions, &mut memo) > MAX_RENDER_DEPTH;
    if let Some(stmt) = shape.update_stmt {
        crate::ir::visit::visit_statement_expression_handles(stmt, false, &mut |h| {
            exceeded |= depth(h, expressions, &mut memo) > MAX_RENDER_DEPTH;
        });
    }
    // A preload result is a leaf; the header prints its pointer in `workgroupUniformLoad(&p)`.
    for &(pointer, _) in shape.guard_preloads.iter().chain(&shape.update_preloads) {
        exceeded |=
            depth(pointer, expressions, &mut memo).saturating_add(LEVEL_WEIGHT) > MAX_RENDER_DEPTH;
    }
    exceeded
}

/// Whether the header may inline the loop's `WorkGroupUniformLoad` preloads. A preload's barrier
/// runs exactly once per iteration, but in a header it runs where its result prints, so each must
/// print exactly once in its clause (unused drops the barrier, twice doubles it) and a guard
/// preload's result must not be read past the guard, where it would have no `let`. The update
/// clause also moves ahead of the body, so it must not read a must-bind `Load` emitted in the loop
/// or a result a loop statement binds.
pub(super) fn for_loop_preload_inlining_is_safe(
    shape: &ForLoopShape,
    body: &naga::Block,
    continuing: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    must_bind: &HandleSet<naga::Expression>,
) -> bool {
    // A must-bind `Load` emitted in the loop gets its `let` at its body `Emit`, after the header,
    // so the update statement or a `continuing` preload's pointer (`&A[snap]`), both printed in
    // the header, would read the bare post-write place. The condition is safe: it runs at the top
    // of the iteration, where the body's loads would, and the must-bind loop pre-marking covers
    // back-edge writes. A must-bind value bound before the loop is in scope for every clause.
    let mut inner_must_bind = HandleSet::default();
    if !must_bind.is_empty() {
        for block in [body, continuing] {
            crate::ir::visit::for_each_statement(block, &mut |s| {
                if let naga::Statement::Emit(range) = s {
                    for h in range.clone().filter(|h| must_bind.contains(*h)) {
                        inner_must_bind.insert(h);
                    }
                }
            });
        }
    }
    let must_bind = &inner_must_bind;
    if !must_bind.is_empty()
        && let Some(stmt) = shape.update_stmt
    {
        let update_hazard = stmt_references_any(stmt, must_bind, expressions)
            || shape.update_preloads.iter().any(|&(pointer, _)| {
                let mut visited = Default::default();
                cone_intersects_set(pointer, must_bind, expressions, &mut visited)
            });
        if update_hazard {
            return false;
        }
    }

    // A result a loop statement binds (`CallResult`, `AtomicResult`, a body preload) has no name
    // yet in the header and would print as the `_e<n>` placeholder; the `continuing` preloads
    // move with the clause.
    if let Some(stmt) = shape.update_stmt {
        let mut loop_bound = HandleSet::default();
        for block in [body, continuing] {
            crate::ir::visit::for_each_statement(block, &mut |s| {
                if let Some(result) = crate::passes::expr_util::statement_result(s) {
                    loop_bound.insert(result);
                }
            });
        }
        for &(_, result) in &shape.update_preloads {
            loop_bound.remove(result);
        }
        if !loop_bound.is_empty() && stmt_references_any(stmt, &loop_bound, expressions) {
            return false;
        }
    }

    if !shape.guard_preloads.is_empty() {
        let body_stmts: Vec<_> = body.iter().collect();
        // A must-bind load emitted ahead of the guard reads before the guard preload's barrier;
        // the `for` form would read it after that barrier, in the condition or the body.
        if !must_bind.is_empty()
            && body_stmts[..shape.guard_idx].iter().any(|s| {
                matches!(s, naga::Statement::Emit(range)
                    if range.clone().any(|h| must_bind.contains(h)))
            })
        {
            return false;
        }
        let tail = if shape.guard_idx + 1 < body_stmts.len() {
            &body_stmts[shape.guard_idx + 1..]
        } else {
            &[]
        };
        let continuing_stmts: Vec<_> = continuing.iter().collect();
        let mut cache = HandleMap::default();
        for &(_, result) in &shape.guard_preloads {
            if stmts_use_expr(tail, result, expressions)
                || stmts_use_expr(&continuing_stmts, result, expressions)
            {
                return false;
            }
            cache.clear();
            // 0 drops the barrier, >1 duplicates it.
            if count_inline_emissions(shape.condition, result, expressions, &mut cache) != 1 {
                return false;
            }
        }
    }

    match shape.update_stmt {
        // No update clause to carry the preloads: they would drop with their barrier.
        None => {
            if !shape.update_preloads.is_empty() {
                return false;
            }
        }
        Some(stmt) => {
            let mut cache = HandleMap::default();
            for &(_, result) in &shape.update_preloads {
                cache.clear();
                if count_update_stmt_emissions(stmt, result, expressions, &mut cache) != 1 {
                    return false;
                }
            }
        }
    }

    true
}

// MARK: Expression use detection

/// Whether `stmt`'s operand cones reach `set`; a result it defines (an unused `Call` result
/// included) is not a read.
fn stmt_references_any(
    stmt: &naga::Statement,
    set: &HandleSet<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    let mut visited = Default::default();
    let mut found = false;
    crate::ir::visit::visit_statement_operands(stmt, false, &mut |root| {
        if !found {
            found = cone_intersects_set(root, set, expressions, &mut visited);
        }
    });
    found
}

/// Whether `root`'s cone reaches `set`; `visited` memoises proven-absent nodes.
fn cone_intersects_set(
    root: naga::Handle<naga::Expression>,
    set: &HandleSet<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    visited: &mut HandleSet<naga::Expression>,
) -> bool {
    if set.contains(root) {
        return true;
    }
    if !visited.insert(root) {
        return false;
    }
    let mut found = false;
    crate::ir::visit::visit_expression_children(&expressions[root], |child| {
        if !found {
            found = cone_intersects_set(child, set, expressions, visited);
        }
    });
    found
}

/// Whether `root`'s cone holds `target`: a use reaches a statement through its consumers (`w + 1`,
/// `f(w)`), so comparing the statement's operands alone would miss it.
fn expr_subtree_contains(
    root: naga::Handle<naga::Expression>,
    target: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    // Proven-absent nodes for this `target`; unmemoised, a diamond DAG is walked per path.
    visited: &mut HandleSet<naga::Expression>,
) -> bool {
    if root == target {
        return true;
    }
    if visited.contains(root) {
        return false;
    }
    let mut found = false;
    crate::ir::visit::visit_expression_children(&expressions[root], |child| {
        if !found {
            found = expr_subtree_contains(child, target, expressions, visited);
        }
    });
    // Memoise only absence: a hit short-circuits the whole walk.
    if !found {
        visited.insert(root);
    }
    found
}

/// Whether `stmt` reads `target` anywhere, nested blocks included; the exhaustive statement
/// visitor turns a new naga variant into a compile error, not a silent miss.
fn stmt_uses_expr(
    stmt: &naga::Statement,
    target: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    let mut visited = Default::default();
    let mut found = false;
    crate::ir::visit::visit_statement_expression_handles(
        stmt,
        /*include_emit_handles=*/ true,
        &mut |h| {
            found = found || expr_subtree_contains(h, target, expressions, &mut visited);
        },
    );
    found
}

fn stmts_use_expr(
    stmts: &[&naga::Statement],
    target: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    stmts.iter().any(|s| stmt_uses_expr(s, target, expressions))
}

// MARK: Block emission

impl<'a> Generator<'a> {
    pub(super) fn generate_block(
        &mut self,
        block: &naga::Block,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        self.generate_block_inner(block, ctx, false, None)
    }

    /// Function-body variant: a trailing void `return;` is optional in WGSL.
    pub(super) fn generate_block_elide_trailing_return(
        &mut self,
        block: &naga::Block,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        self.generate_block_inner(block, ctx, true, None)
    }

    /// `continuing`: `break if` reads what the block bound (a hazard `let` for its condition), so
    /// it prints inside the block's scope.
    fn generate_continuing(
        &mut self,
        block: &naga::Block,
        break_if: Option<naga::Handle<naga::Expression>>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        self.generate_block_inner(block, ctx, false, break_if)
    }

    fn generate_block_inner(
        &mut self,
        block: &naga::Block,
        ctx: &mut FunctionCtx<'a, '_>,
        elide_trailing_void_return: bool,
        break_if: Option<naga::Handle<naga::Expression>>,
    ) -> Result<(), Error> {
        let mut stmts: Vec<_> = block.iter().collect();
        let mut rewritten_tail: Option<naga::Statement> = None;
        if elide_trailing_void_return {
            if let Some(naga::Statement::Return { value: None }) = stmts.last() {
                stmts.pop();
            }
            if let Some(last) = stmts.last()
                && let Some(rewritten) = elide_tail_void_returns(last)
            {
                stmts.pop();
                rewritten_tail = Some(rewritten);
            }
        }
        // The rewritten tail stays in the slice `emit_stmts` scans, whose for-init absorption must
        // see a counter read there. A drained shell (`if c { return; }` -> `if c {}`) is dropped
        // (conditions are pure) unless it holds a stashed call, whose only emission it is.
        let vacuous = match &rewritten_tail {
            Some(naga::Statement::If { accept, reject, .. }) => {
                accept.is_empty() && reject.is_empty()
            }
            Some(naga::Statement::Switch { cases, .. }) => cases.iter().all(|c| c.body.is_empty()),
            Some(naga::Statement::Block(inner)) => inner.is_empty(),
            Some(_) | None => false,
        } && !tail_cone_has_stashed_call(&rewritten_tail, ctx);
        if let Some(rewritten) = &rewritten_tail
            && !vacuous
        {
            stmts.push(rewritten);
        }
        let hazard_mark = ctx.const_hazard_bindings.len();
        let result = self.emit_stmts(&stmts, ctx).and_then(|()| match break_if {
            Some(condition) => {
                self.push_indent();
                self.out.push_str("break if ");
                self.push_expr(condition, ctx)?;
                self.out.push(';');
                self.push_newline();
                Ok(())
            }
            None => Ok(()),
        });
        release_hazard_scope(ctx, hazard_mark);
        result
    }

    /// An `else` block, spelled `else if` when it prints one `if` (its leading `Emit`s printing
    /// nothing): tint's nesting limit counts `else{if..}` two levels per link and `else if` one,
    /// so a long chain the input spelled `else if` must stay so.
    fn generate_else_block(
        &mut self,
        reject: &naga::Block,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let lone_if = match reject.split_last() {
            Some((last @ naga::Statement::If { .. }, emits))
                if emits.iter().all(|s| matches!(s, naga::Statement::Emit(_))) =>
            {
                Some((last, emits))
            }
            _ => None,
        };
        let Some((last, emits)) = lone_if else {
            self.open_brace();
            self.generate_block(reject, ctx)?;
            self.close_brace();
            return Ok(());
        };
        let brace = self.out.len();
        self.open_brace();
        let hazard_mark = ctx.const_hazard_bindings.len();
        let body = self.out.len();
        let emits: Vec<_> = emits.iter().collect();
        let result = self.emit_stmts(&emits, ctx).and_then(|()| {
            if self.out.len() == body {
                self.out.truncate(brace);
                self.indent_depth -= 1;
                self.out.push(' ');
                self.generate_statement(last, ctx)
            } else {
                self.emit_stmts(&[last], ctx)?;
                self.close_brace();
                Ok(())
            }
        });
        release_hazard_scope(ctx, hazard_mark);
        result
    }

    /// Binds a hazard operand for its later uses; the caller positions the line. A `var` where a
    /// `let` would not cut naga's evaluation (`Self::let_is_transparent`), which would then evaluate
    /// the very consumer the binding keeps at runtime (`1/(a*0)` under a lossy precision).
    fn emit_const_hazard_binding(
        &mut self,
        operand: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let (annotation, value) = self.const_hazard_binding_value(operand, ctx)?;
        let name = ctx.next_expr_name();
        self.out.push_str(if self.let_is_transparent() {
            "var "
        } else {
            "let "
        });
        self.out.push_str(&name);
        if let Some(ty) = annotation {
            self.out.push(':');
            self.out.push_str(&ty);
        }
        self.push_assign();
        self.out.push_str(&value);
        self.out.push(';');
        ctx.expr_names.insert(operand, name);
        ctx.const_hazard_bindings.push(operand);
        Ok(())
    }
}

/// Routes another hazard binding of an `override` through the first's name: each use holds its
/// own `Override` handle (`C % GRID`, `C / GRID`), and a binding still on the stack is in scope.
/// The alias is pushed too, so the scope release drops both.
fn shares_open_override_binding(
    operand: naga::Handle<naga::Expression>,
    ctx: &mut FunctionCtx<'_, '_>,
) -> bool {
    let naga::Expression::Override(this) = ctx.exprs[operand] else {
        return false;
    };
    let Some(name) = ctx
        .const_hazard_bindings
        .iter()
        .find(|&&b| matches!(ctx.exprs[b], naga::Expression::Override(o) if o == this))
        .and_then(|b| ctx.expr_names.get(b).cloned())
    else {
        return false;
    };
    ctx.expr_names.insert(operand, name);
    ctx.const_hazard_bindings.push(operand);
    true
}

/// Hazard bindings are block-scoped names over pre-emitted operands that later
/// blocks may use again, so every block-emission path pairs a mark with this.
fn release_hazard_scope(ctx: &mut FunctionCtx<'_, '_>, mark: usize) {
    for operand in ctx.const_hazard_bindings.drain(mark..) {
        ctx.expr_names.remove(operand);
    }
}

/// Whether a drained tail's condition or selector cone holds a stashed call: the shell is then
/// that call's only way into the output.
fn tail_cone_has_stashed_call(tail: &Option<naga::Statement>, ctx: &FunctionCtx<'_, '_>) -> bool {
    let root = match tail {
        Some(naga::Statement::If { condition, .. }) => *condition,
        Some(naga::Statement::Switch { selector, .. }) => *selector,
        _ => return false,
    };
    let mut stack = vec![root];
    let mut seen = HandleSet::default();
    while let Some(h) = stack.pop() {
        if !seen.insert(h) {
            continue;
        }
        if ctx.inlineable_calls.contains(h) {
            return true;
        }
        crate::ir::visit::visit_expression_children(&ctx.exprs[h], |child| stack.push(child));
    }
    false
}

impl<'a> Generator<'a> {
    /// Emit statements, reconstructing `for` loops from a `Loop` optionally
    /// preceded by a deferred-var `Store` that becomes the init clause.
    fn emit_stmts(
        &mut self,
        stmts: &[&naga::Statement],
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let len = stmts.len();
        let mut i = 0;
        while i < len {
            let stmt = stmts[i];

            if let naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } = stmt
                && self.try_emit_for_loop(body, continuing, break_if, None, ctx)?
            {
                i += 1;
                continue;
            }
            if i + 1 < len
                && let naga::Statement::Store { pointer, value } = stmt
                && let naga::Expression::LocalVariable(lh) = ctx.exprs[*pointer]
                && ctx.deferred_vars[lh.index()]
            {
                // The for-init scopes `lh` to the loop; a later use would be out of scope.
                let safe = i + 2 >= len
                    || !super::module_emit::local_var_in_stmts(&stmts[i + 2..], lh, ctx.exprs);
                if safe
                    && let naga::Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    } = stmts[i + 1]
                    && self.try_emit_for_loop(
                        body,
                        continuing,
                        break_if,
                        Some((*pointer, *value)),
                        ctx,
                    )?
                {
                    ctx.deferred_vars[lh.index()] = false;
                    i += 2;
                    continue;
                }
            }

            let before = self.out.len();
            self.push_indent();
            let after_indent = self.out.len();
            self.generate_statement(stmt, ctx)?;
            if self.out.len() > after_indent {
                self.push_newline();
            } else {
                // Nothing emitted (e.g. a fully inlined `Emit`): drop the speculative indent.
                self.out.truncate(before);
            }
            i += 1;
        }
        Ok(())
    }

    fn generate_statement(
        &mut self,
        stmt: &naga::Statement,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        use naga::Statement as S;
        match stmt {
            S::Emit(range) => self.generate_emit_stmt(range, ctx)?,
            S::Block(block) => {
                self.out.push('{');
                self.push_newline();
                self.indent_depth += 1;
                self.generate_block(block, ctx)?;
                self.close_brace();
            }
            S::If {
                condition,
                accept,
                reject,
            } => {
                if accept.is_empty() && !reject.is_empty() {
                    self.out.push_str("if ");
                    self.push_negated_condition(*condition, ctx)?;
                    self.open_brace();
                    self.generate_block(reject, ctx)?;
                    self.close_brace();
                } else {
                    self.out.push_str("if ");
                    self.push_expr(*condition, ctx)?;
                    self.open_brace();
                    self.generate_block(accept, ctx)?;
                    self.close_brace();
                    if !reject.is_empty() {
                        self.push_else();
                        self.generate_else_block(reject, ctx)?;
                    }
                }
            }
            S::Switch { selector, cases } => self.generate_switch_stmt(selector, cases, ctx)?,
            S::Loop {
                body,
                continuing,
                break_if,
            } => {
                self.out.push_str("loop");
                self.open_brace();
                self.generate_block(body, ctx)?;
                if !continuing.is_empty() || break_if.is_some() {
                    self.push_indent();
                    self.out.push_str("continuing");
                    self.open_brace();
                    self.generate_continuing(continuing, *break_if, ctx)?;
                    self.close_brace();
                    self.push_newline();
                }
                self.close_brace();
            }
            S::Break => self.out.push_str("break;"),
            S::Continue => self.out.push_str("continue;"),
            S::Return { value } => {
                self.out.push_str("return");
                if let Some(v) = value {
                    self.out.push(' ');
                    self.push_expr(*v, ctx)?;
                }
                self.out.push(';');
            }
            S::Kill => self.out.push_str("discard;"),
            S::ControlBarrier(flags) => {
                self.emit_barrier_calls(*flags);
            }
            S::MemoryBarrier(flags) => {
                self.emit_barrier_calls(*flags);
            }
            S::Store { pointer, value } => self.generate_store_stmt(pointer, value, ctx)?,
            S::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                self.emit_image_store(*image, *coordinate, *array_index, *value, ctx)?;
                self.out.push(';');
            }
            S::Call {
                function,
                arguments,
                result,
            } => {
                let call = self.emit_call(*function, arguments, ctx)?;
                // A `CallResult` has no children to measure: record the stashed text's depth for
                // the stash gate and `render_depth`.
                if let Some(h) = *result
                    && ctx.inlineable_calls.contains(h)
                {
                    let mut depth = 0u16;
                    for &arg in arguments {
                        depth = depth.max(self.render_depth(arg, ctx));
                    }
                    ctx.stashed_call_depth.insert(h, depth.saturating_add(4));
                }
                self.emit_call_result(&call, *result, ctx);
            }
            S::Atomic {
                pointer,
                fun,
                value,
                result,
            } => self.generate_atomic_stmt(pointer, fun, value, result, ctx)?,
            S::ImageAtomic {
                image,
                coordinate,
                array_index,
                fun,
                value,
            } => {
                self.generate_image_atomic_stmt(image, coordinate, array_index, fun, value, ctx)?
            }
            S::WorkGroupUniformLoad { pointer, result } => {
                let name = ctx.next_expr_name();
                self.out.push_str("let ");
                self.out.push_str(&name);
                self.push_assign();
                self.out.push_str("workgroupUniformLoad(");
                self.push_pointer_operand(*pointer, ctx)?;
                self.out.push_str(");");
                ctx.expr_names.insert(*result, name);
            }
            S::SubgroupBallot { result, predicate } => {
                let name = ctx.next_expr_name();
                self.out.push_str("let ");
                self.out.push_str(&name);
                self.push_assign();
                self.out.push_str("subgroupBallot(");
                if let Some(pred) = predicate {
                    self.push_expr(*pred, ctx)?;
                }
                self.out.push_str(");");
                ctx.expr_names.insert(*result, name);
            }
            S::SubgroupCollectiveOperation {
                op,
                collective_op,
                argument,
                result,
            } => {
                let fn_name = subgroup_collective_name(*op, *collective_op)?;
                let name = ctx.next_expr_name();
                self.out.push_str("let ");
                self.out.push_str(&name);
                self.push_assign();
                self.out.push_str(fn_name);
                self.out.push('(');
                let arg_hint = stmt_hint(&self.positions(ctx), stmt, 0);
                self.push_expr_with_scalar_hint(*argument, arg_hint, ctx)?;
                self.out.push_str(");");
                ctx.expr_names.insert(*result, name);
            }
            S::SubgroupGather {
                mode,
                argument,
                result,
            } => {
                let sep = self.comma_sep();
                let name = ctx.next_expr_name();
                self.out.push_str("let ");
                self.out.push_str(&name);
                self.push_assign();
                let (fn_name, index) = subgroup_gather_name_and_index(mode);
                self.out.push_str(fn_name);
                self.out.push('(');
                let arg_hint = stmt_hint(&self.positions(ctx), stmt, 0);
                self.push_expr_with_scalar_hint(*argument, arg_hint, ctx)?;
                if let Some(idx) = index {
                    self.out.push_str(sep);
                    let index_hint = stmt_hint(&self.positions(ctx), stmt, 1);
                    self.push_expr_with_scalar_hint(idx, index_hint, ctx)?;
                }
                self.out.push_str(");");
                ctx.expr_names.insert(*result, name);
            }
            S::RayPipelineFunction(fun) => match fun {
                naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                } => {
                    let sep = self.comma_sep();
                    self.out.push_str("traceRay(");
                    self.push_expr(*acceleration_structure, ctx)?;
                    self.out.push_str(sep);
                    self.push_expr(*descriptor, ctx)?;
                    self.out.push_str(sep);
                    self.push_pointer_operand(*payload, ctx)?;
                    self.out.push_str(");");
                }
                naga::RayPipelineFunction::ReorderThread { .. } => {
                    return Err(unsupported_statement("reorderThread", ctx));
                }
            },
            S::RayQuery { query, fun } => self.generate_ray_query_stmt(query, fun, ctx)?,
            // `run` ships input using the experimental wgpu-only extensions (hit objects and
            // `reorderThread`, `debugPrintf`) before any pass, and `subgroupBallotFindLSB` / `MSB`
            // reach the IR from SPIR-V or GLSL alone.
            S::HitObject { .. } => return Err(unsupported_statement("hit-object operation", ctx)),
            S::SubgroupBallotFindBit { .. } => {
                return Err(unsupported_statement("subgroup ballot bit search", ctx));
            }
            S::DebugPrintf { .. } => return Err(unsupported_statement("debugPrintf", ctx)),
            // The fallback fails too: its enable detection scans `module.types`, which never holds
            // the store's inline type, so `enable wgpu_cooperative_matrix;` goes missing.
            S::CooperativeStore { .. } => {
                return Err(unsupported_statement("cooperative-matrix store", ctx));
            }
        }
        Ok(())
    }

    fn generate_emit_stmt(
        &mut self,
        range: &naga::Range<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let mut emitted_any = false;
        for h in range.clone() {
            // Bind a `const_hazard` operand first: one tint would reject as a const-expression, or
            // a cast Dawn's MSL writer misparses.
            if ctx.ref_counts[h.index()] > 0
                && !ctx.expr_names.contains_key(h)
                && let Some(operand) = super::const_hazard::creation_error_operand(
                    self.module,
                    self.const_tables(),
                    ctx,
                    h,
                    &self.options.float_precision,
                )
                .or_else(|| super::const_hazard::msl_cast_ambiguity_operand(ctx, h))
                && !ctx.expr_names.contains_key(operand)
                && !shares_open_override_binding(operand, ctx)
            {
                if emitted_any {
                    self.push_newline();
                    self.push_indent();
                }
                emitted_any = true;
                self.emit_const_hazard_binding(operand, ctx)?;
            }
            let Some(value) = self.binding_decision(h, ctx)? else {
                continue;
            };
            if emitted_any {
                self.push_newline();
                self.push_indent();
            }
            emitted_any = true;
            let name = ctx.next_expr_name();
            self.out.push_str(
                if self.let_is_transparent()
                    && ctx.classes[h].any(crate::analysis::ExprClass::CONST_CONE)
                {
                    "var "
                } else {
                    "let "
                },
            );
            self.out.push_str(&name);
            self.push_assign();
            self.out.push_str(&value);
            self.out.push(';');
            ctx.expr_names.insert(h, name);
            ctx.name_twins(h);
        }
        Ok(())
    }

    fn generate_switch_stmt(
        &mut self,
        selector: &naga::Handle<naga::Expression>,
        cases: &[naga::SwitchCase],
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        self.out.push_str("switch ");
        self.push_literal_or_expr(*selector, LiteralSite::Open, ctx)?;
        self.open_brace();
        let mut new_case = true;
        for case in cases {
            if case.fall_through && !case.body.is_empty() {
                return Err(Error::Emit(format!(
                    "fall-through switch case with a body in function '{}' has no WGSL spelling",
                    ctx.display_name,
                )));
            }
            if new_case {
                self.push_indent();
            }
            match case.value {
                naga::SwitchValue::I32(v) => {
                    if new_case {
                        self.out.push_str("case ");
                    }
                    self.out.push_str(&v.to_string());
                }
                naga::SwitchValue::U32(v) => {
                    if new_case {
                        self.out.push_str("case ");
                    }
                    self.out.push_str(&v.to_string());
                    self.out.push('u');
                }
                naga::SwitchValue::Default => {
                    if new_case && case.fall_through {
                        self.out.push_str("case ");
                    }
                    self.out.push_str("default");
                }
            }
            new_case = !case.fall_through;
            if case.fall_through {
                self.out.push_str(self.comma_sep());
            } else {
                self.open_brace();
                self.generate_block(&case.body, ctx)?;
                self.close_brace();
                self.push_newline();
            }
        }
        self.close_brace();
        Ok(())
    }

    fn generate_store_stmt(
        &mut self,
        pointer: &naga::Handle<naga::Expression>,
        value: &naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        if self.atomic_scalar_for_expr(*pointer, ctx).is_some() {
            self.emit_atomic_store(*pointer, *value, ctx)?;
            self.out.push(';');
            return Ok(());
        }

        // Drop `p = p` (an uncached `Load` of the same place), which coalescing makes of naga's
        // temp-plus-copy for a folded `var d = a && b`, one more line per round trip. A bound
        // value may be stale: `let t = p; ..; p = t` is no no-op.
        if !ctx.expr_names.contains_key(value)
            && let naga::Expression::Load { pointer: loaded } = ctx.exprs[*value]
            && ptrs_structurally_equal(loaded, *pointer, ctx.exprs)
        {
            return Ok(());
        }

        let deferred_local = if let naga::Expression::LocalVariable(lh) = ctx.exprs[*pointer] {
            if ctx.deferred_vars[lh.index()] {
                Some(lh)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(lh) = deferred_local {
            ctx.deferred_vars[lh.index()] = false;
            self.out.push_str("var ");
            self.out.push_str(&ctx.local_names[&lh]);
            // The first store declares the local, so a zero value is its zero-init.
            if !ctx.expr_names.contains_key(value)
                && crate::passes::load_dedup::is_zero_init(ctx.exprs, *value)
            {
                self.emit_zero_init_tail(ctx.func.local_variables[lh].ty, ctx)?;
            } else {
                if ctx.needs_declared_type(lh, *value) {
                    self.push_colon();
                    let spelled = self.spell_type(ctx.func.local_variables[lh].ty, ctx)?;
                    self.out.push_str(&spelled);
                }
                self.push_assign();
                self.push_literal_or_expr(*value, LiteralSite::Open, ctx)?;
            }
            self.out.push(';');
        } else {
            self.emit_assignment(*pointer, *value, ctx)?;
            self.out.push(';');
        }
        Ok(())
    }

    /// `lvalue <op>= rhs` / `lvalue++` when `value` is `lvalue <op> rhs`, else
    /// `lvalue = value`; no terminator, so the for-update slot shares it.
    fn emit_assignment(
        &mut self,
        pointer: naga::Handle<naga::Expression>,
        value: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        // Decided before the lvalue renders, which may extend the binding map the decision reads.
        let compound = self.try_compound_assign(pointer, value, ctx);
        self.push_lvalue(pointer, ctx)?;
        if let Some((cop, other)) = compound {
            if let Some(inc) = self.try_increment(cop, other, value, ctx) {
                self.out.push_str(inc);
            } else {
                let sp = self.bin_op_sep();
                self.out.push_str(sp);
                self.out.push_str(cop);
                self.out.push_str(sp);
                self.push_compound_assign_rhs(cop, other, ctx)?;
            }
        } else {
            self.push_assign();
            self.push_expr(value, ctx)?;
        }
        Ok(())
    }

    /// `textureStore(image, coordinate[, layer], value)` without the terminator.
    fn emit_image_store(
        &mut self,
        image: naga::Handle<naga::Expression>,
        coordinate: naga::Handle<naga::Expression>,
        array_index: Option<naga::Handle<naga::Expression>>,
        value: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let sep = self.comma_sep();
        self.out.push_str("textureStore(");
        self.push_expr(image, ctx)?;
        self.out.push_str(sep);
        self.push_expr(coordinate, ctx)?;
        if let Some(index) = array_index {
            self.out.push_str(sep);
            self.push_expr(index, ctx)?;
        }
        self.out.push_str(sep);
        self.push_expr(value, ctx)?;
        self.out.push(')');
        Ok(())
    }

    fn generate_atomic_stmt(
        &mut self,
        pointer: &naga::Handle<naga::Expression>,
        fun: &naga::AtomicFunction,
        value: &naga::Handle<naga::Expression>,
        result: &Option<naga::Handle<naga::Expression>>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let sep = self.comma_sep();
        let fn_name = match *fun {
            naga::AtomicFunction::Add => "atomicAdd",
            naga::AtomicFunction::Subtract => "atomicSub",
            naga::AtomicFunction::And => "atomicAnd",
            naga::AtomicFunction::ExclusiveOr => "atomicXor",
            naga::AtomicFunction::InclusiveOr => "atomicOr",
            naga::AtomicFunction::Min => "atomicMin",
            naga::AtomicFunction::Max => "atomicMax",
            naga::AtomicFunction::Exchange { compare: None } => "atomicExchange",
            naga::AtomicFunction::Exchange {
                compare: Some(compare),
            } => {
                let mut call = String::from("atomicCompareExchangeWeak(&");
                self.emit_expr_into(*pointer, ctx, &mut call)?;
                call.push_str(sep);
                self.emit_expr_into(compare, ctx, &mut call)?;
                call.push_str(sep);
                self.emit_expr_into(*value, ctx, &mut call)?;
                call.push(')');
                self.emit_call_result(&call, *result, ctx);
                return Ok(());
            }
        };
        let mut call = String::from(fn_name);
        call.push('(');
        self.emit_pointer_operand_into(*pointer, ctx, &mut call)?;
        call.push_str(sep);
        self.emit_expr_into(*value, ctx, &mut call)?;
        call.push(')');
        self.emit_call_result(&call, *result, ctx);
        Ok(())
    }

    fn generate_image_atomic_stmt(
        &mut self,
        image: &naga::Handle<naga::Expression>,
        coordinate: &naga::Handle<naga::Expression>,
        array_index: &Option<naga::Handle<naga::Expression>>,
        fun: &naga::AtomicFunction,
        value: &naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let fn_name = match *fun {
            naga::AtomicFunction::Add => "textureAtomicAdd",
            naga::AtomicFunction::And => "textureAtomicAnd",
            naga::AtomicFunction::ExclusiveOr => "textureAtomicXor",
            naga::AtomicFunction::InclusiveOr => "textureAtomicOr",
            naga::AtomicFunction::Min => "textureAtomicMin",
            naga::AtomicFunction::Max => "textureAtomicMax",
            // naga's validator admits no other (`InvalidImageAtomicFunction`); WGSL spells none.
            naga::AtomicFunction::Subtract | naga::AtomicFunction::Exchange { .. } => {
                return Err(Error::Emit(format!(
                    "image atomic in function '{}' has no WGSL spelling",
                    ctx.display_name,
                )));
            }
        };
        let sep = self.comma_sep();
        self.out.push_str(fn_name);
        self.out.push('(');
        self.push_expr(*image, ctx)?;
        self.out.push_str(sep);
        self.push_expr(*coordinate, ctx)?;
        if let Some(index) = array_index {
            self.out.push_str(sep);
            self.push_expr(*index, ctx)?;
        }
        self.out.push_str(sep);
        self.push_literal_or_expr(*value, LiteralSite::Typed, ctx)?;
        self.out.push_str(");");
        Ok(())
    }

    fn generate_ray_query_stmt(
        &mut self,
        query: &naga::Handle<naga::Expression>,
        fun: &naga::RayQueryFunction,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        // naga's validator restricts `query` to a `LocalVariable` (`InvalidRayQueryExpression`), so
        // `&name` forms its pointer; a pointer argument, if ever admitted, would print bare.
        debug_assert!(
            matches!(ctx.exprs[*query], naga::Expression::LocalVariable(_)),
            "Statement::RayQuery.query must be a LocalVariable per \
                     naga's validator; got {}",
            expression_kind(&ctx.exprs[*query])
        );
        let query_text = self.emit_expr(*query, ctx)?;
        match fun {
            naga::RayQueryFunction::Initialize {
                acceleration_structure,
                descriptor,
            } => {
                let sep = self.comma_sep();
                self.out.push_str("rayQueryInitialize(&");
                self.out.push_str(&query_text);
                self.out.push_str(sep);
                self.push_expr(*acceleration_structure, ctx)?;
                self.out.push_str(sep);
                self.push_expr(*descriptor, ctx)?;
                self.out.push_str(");");
            }
            naga::RayQueryFunction::Proceed { result } => {
                let name = ctx.next_expr_name();
                self.out.push_str("let ");
                self.out.push_str(&name);
                self.push_assign();
                self.out.push_str("rayQueryProceed(&");
                self.out.push_str(&query_text);
                self.out.push_str(");");
                ctx.expr_names.insert(*result, name);
            }
            naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                let sep = self.comma_sep();
                self.out.push_str("rayQueryGenerateIntersection(&");
                self.out.push_str(&query_text);
                self.out.push_str(sep);
                // naga's lowerer gives this argument no expected type: a bare `1` would concretize
                // to i32 (`InvalidHitDistanceType`).
                self.push_expr_with_scalar_hint(*hit_t, Some(naga::Scalar::F32), ctx)?;
                self.out.push_str(");");
            }
            naga::RayQueryFunction::ConfirmIntersection => {
                self.out.push_str("rayQueryConfirmIntersection(&");
                self.out.push_str(&query_text);
                self.out.push_str(");");
            }
            naga::RayQueryFunction::Terminate => {
                self.out.push_str("rayQueryTerminate(&");
                self.out.push_str(&query_text);
                self.out.push_str(");");
            }
            // The reset of a query declared in a loop, which WGSL spells only as that
            // declaration: the local's `var` defers to it, and where a reference outside the
            // block forbids that, the reset has no text.
            naga::RayQueryFunction::Begin => {
                let lh = match ctx.exprs[*query] {
                    naga::Expression::LocalVariable(lh) if ctx.deferred_vars[lh.index()] => lh,
                    _ => return Err(unsupported_statement("ray-query reset", ctx)),
                };
                ctx.deferred_vars[lh.index()] = false;
                self.out.push_str("var ");
                self.out.push_str(&query_text);
                self.emit_zero_init_tail(ctx.func.local_variables[lh].ty, ctx)?;
                self.out.push(';');
            }
        }
        Ok(())
    }

    fn emit_barrier_calls(&mut self, flags: naga::Barrier) {
        let mut emitted = false;
        let barriers: &[(naga::Barrier, &str)] = &[
            (naga::Barrier::WORK_GROUP, "workgroupBarrier();"),
            (naga::Barrier::STORAGE, "storageBarrier();"),
            (naga::Barrier::TEXTURE, "textureBarrier();"),
            (naga::Barrier::SUB_GROUP, "subgroupBarrier();"),
        ];
        for &(flag, call) in barriers {
            if flags.contains(flag) {
                if emitted {
                    self.push_newline();
                    self.push_indent();
                }
                self.out.push_str(call);
                emitted = true;
            }
        }
    }

    /// Bound at its `Emit`: inlined into a possibly non-uniform branch, a
    /// [`crate::passes::expr_util::is_uniformity_constrained_expr`] fails tint/Dawn, not naga.
    fn is_uniformity_pinned(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        crate::passes::expr_util::is_uniformity_constrained_expr(&ctx.exprs[h])
    }

    /// `h`'s rendered nesting if inlined now, in [`MAX_RENDER_DEPTH`] units: a bound value is one
    /// level, anything else its [`render_weight`] over its deepest child. Memoised per function;
    /// unmemoised, the walk is exponential.
    fn render_depth(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> u16 {
        // Stashed call text sits in `expr_names` like a binding but renders at its recorded
        // depth, not as a leaf: checked first, so a chain of stashed calls cannot hide.
        if let Some(&stashed) = ctx.stashed_call_depth.get(h) {
            return stashed;
        }
        if ctx.expr_names.contains_key(h) {
            return LEVEL_WEIGHT;
        }
        let memoized = ctx.render_depth_memo[h.index()];
        if memoized != 0 {
            return memoized;
        }
        // The visitor borrows the arena while the recursion needs `ctx` mutably.
        let mut children = Vec::new();
        crate::ir::visit::visit_expression_children(&ctx.exprs[h], |c| children.push(c));
        let mut max_child = 0u16;
        for child in children {
            max_child = max_child.max(self.render_depth(child, ctx));
        }
        let depth = max_child.saturating_add(render_weight(&ctx.exprs[h]));
        ctx.render_depth_memo[h.index()] = depth;
        depth
    }

    /// The `let` value the `Emit` of `h` prints, `None` where `h` renders at its uses: the one
    /// binding judgement, which a pass pricing a rewrite asks rather than models. In order:
    /// `must_bind` and a uniformity pin force the `let`; for a live bindable value (no pointer, no
    /// statement result), nesting past [`MAX_RENDER_DEPTH`] binds, as does work several uses would
    /// repeat ([`Self::cone_repeats_work`]); last, the bytes ([`binding_pays`]).
    pub(super) fn binding_decision(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<Option<String>, Error> {
        // A twin its first spelling's `let` already names renders nothing,
        // and a `let` is no const-expression.
        if ctx.expr_names.contains_key(h) || ctx.const_operands.contains(h) {
            return Ok(None);
        }
        // A value with no `Emit` (a literal, constant, zero value, argument) renders at every use;
        // module-level extraction and `const_hoist` share those.
        if ctx.exprs[h].needs_pre_emit() {
            return Ok(None);
        }
        // A value a `for` header renders is not pinned again in the body,
        // where it would run a second time, after the exit test.
        if ctx.must_bind.contains(h)
            || (self.is_uniformity_pinned(h, ctx) && !ctx.for_header_values.contains(h))
        {
            return self.let_value(h, ctx).map(Some);
        }
        // The census counts a consumer once, but an inlined consumer renders the value per use of
        // its own: a render's counts, where taken, are the truth.
        let (refs, parens) = match &ctx.measured {
            Some((renders, parens)) => (
                usize::try_from(renders[h.index()]).unwrap_or(0),
                usize::try_from(parens[h.index()]).unwrap_or(0),
            ),
            None => (
                ctx.ref_counts[h.index()] as usize,
                usize::from(ctx.paren_uses[h.index()]),
            ),
        };
        if refs == 0 || !self.should_bind_expression(h, ctx) {
            return Ok(None);
        }
        if self.render_depth(h, ctx) > MAX_RENDER_DEPTH
            || (refs >= 2 && self.cone_repeats_work(h, ctx))
        {
            return self.let_value(h, ctx).map(Some);
        }
        if refs < 2 {
            return Ok(None);
        }
        let mark = ctx.mark();
        let text = self.let_value(h, ctx)?;
        let name = ctx.peek_expr_name_len();
        let bound = binding_pays(refs, parens, text.len(), name, self.options.beautify);
        ctx.decisions.push(ByteDecision {
            handle: h,
            len: text.len(),
            name,
            bound,
        });
        if !bound {
            // The pricing render is not in the text; the uses render it.
            ctx.discard_since(mark);
            return Ok(None);
        }
        Ok(Some(text))
    }

    /// `h`'s text for its `let`, not counted as a use: the counts hold what the consumers render.
    fn let_value(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        let mark = ctx.mark();
        let text = self.emit_expr_uncached(h, ctx)?;
        // The first entry since `mark` is `h`'s own.
        ctx.discard_range(mark, mark + 1);
        Ok(text)
    }

    /// Whether rendering `h` at each use would repeat what the input runs once: a stashed call (an
    /// impure callee's write, a pure one's sample) or an expensive operation, in `h` or its inline
    /// operands. A bound operand ends the walk, which spans only the text `h` would render.
    fn cone_repeats_work(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        let mut stack = vec![h];
        while let Some(e) = stack.pop() {
            if e != h && ctx.expr_names.contains_key(e) {
                if ctx.inlineable_calls.contains(e) {
                    return true;
                }
                continue;
            }
            if crate::passes::expr_util::is_expensive_expr(&ctx.exprs[e]) {
                return true;
            }
            crate::ir::visit::visit_expression_children(&ctx.exprs[e], |c| stack.push(c));
        }
        false
    }

    fn should_bind_expression(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        use naga::Expression as E;
        match &ctx.exprs[h] {
            E::CallResult(_)
            | E::AtomicResult { .. }
            | E::WorkGroupUniformLoadResult { .. }
            | E::SubgroupBallotResult
            | E::SubgroupOperationResult { .. }
            | E::RayQueryProceedResult => return false,
            // A load of a variable already renders as a short name.
            E::Load { pointer } => {
                if matches!(
                    ctx.exprs[*pointer],
                    E::LocalVariable(_) | E::GlobalVariable(_)
                ) {
                    return false;
                }
            }
            _ => {}
        }

        let inner = ctx.ty(h).inner_with(&self.module.types);
        !matches!(
            inner,
            naga::TypeInner::Pointer { .. } | naga::TypeInner::ValuePointer { .. }
        )
    }

    /// `var name[:type]=value` in a `for` init clause.
    fn emit_for_init_var(
        &mut self,
        lh: naga::Handle<naga::LocalVariable>,
        value: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        self.out.push_str("var ");
        self.out.push_str(&ctx.local_names[&lh]);
        if ctx.needs_declared_type(lh, value) {
            self.push_colon();
            let spelled = self.spell_type(ctx.func.local_variables[lh].ty, ctx)?;
            self.out.push_str(&spelled);
        }
        self.push_assign();
        self.push_literal_or_expr(value, LiteralSite::Open, ctx)
    }

    /// A `Loop` as `for(init;cond;update)`; `Ok(false)`, with nothing written, when
    /// [`emittable_for_loop_shape`] declines or an external init would leave an absorbed counter
    /// undeclared.
    fn try_emit_for_loop(
        &mut self,
        body: &naga::Block,
        continuing: &naga::Block,
        break_if: &Option<naga::Handle<naga::Expression>>,
        init: Option<(
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
        )>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<bool, Error> {
        let Some(shape) =
            emittable_for_loop_shape(body, continuing, break_if, ctx.exprs, &ctx.must_bind)
        else {
            return Ok(false);
        };

        let body_stmts: Vec<_> = body.iter().collect();
        let header_cone = for_header_cone(&shape, body, ctx.exprs);
        let ForLoopShape {
            guard_preloads,
            guard_preload_stmt_indices,
            guard_idx,
            condition,
            needs_negation,
            update_preloads,
            update_stmt,
        } = shape;

        // The counter this header declares, if any: keyed by the guard, which loops may share
        // (`while(c){..}while(c){..}`), so it must be one this loop references.
        let absorbed = ctx
            .func
            .local_variables
            .iter()
            .map(|(h, _)| h)
            .filter(|h| ctx.for_loop_vars[h.index()] == Some(condition))
            .find(|&h| {
                super::module_emit::local_var_in_stmts(&body_stmts, h, ctx.exprs)
                    || super::module_emit::local_var_in_stmts(
                        &continuing.iter().collect::<Vec<_>>(),
                        h,
                        ctx.exprs,
                    )
            });
        // An external init takes the slot the absorbed local needs: the `Store` prints as a
        // statement, and the retry without it declares the local.
        if init.is_some() && absorbed.is_some() {
            return Ok(false);
        }
        if let Some(lh) = absorbed {
            // Consumed: never absorbed twice.
            ctx.for_loop_vars[lh.index()] = None;
        }

        // The header renders inline, past `generate_emit_stmt`: bind its hazards before the loop.
        let mut pending = vec![condition];
        if let Some(stmt) = update_stmt {
            crate::ir::visit::visit_statement_expression_handles(stmt, false, &mut |h| {
                pending.push(h)
            });
        }
        let mut cone = std::collections::BTreeSet::new();
        while let Some(h) = pending.pop() {
            if cone.insert(h) {
                crate::ir::visit::visit_expression_children(&ctx.exprs[h], |c| pending.push(c));
            }
        }
        for h in cone {
            if let Some(operand) = super::const_hazard::creation_error_operand(
                self.module,
                self.const_tables(),
                ctx,
                h,
                &self.options.float_precision,
            ) && !ctx.expr_names.contains_key(operand)
                && !shares_open_override_binding(operand, ctx)
            {
                self.push_indent();
                self.emit_const_hazard_binding(operand, ctx)?;
                self.push_newline();
            }
        }

        self.push_indent();
        self.push_for_open();

        // The init declares its local, so clearing `deferred_vars` makes a body `Store` to it
        // assign rather than declare a shadowing `var` that would freeze the counter.
        let mut deferred_for_init_local: Option<naga::Handle<naga::LocalVariable>> = None;
        if let Some((pointer, value)) = init {
            if let naga::Expression::LocalVariable(lh) = ctx.exprs[pointer] {
                self.emit_for_init_var(lh, value, ctx)?;
                deferred_for_init_local = Some(lh);
            } else {
                self.push_lvalue(pointer, ctx)?;
                self.push_assign();
                self.push_expr(value, ctx)?;
            }
        } else if let Some(lh) = absorbed {
            match ctx.func.local_variables[lh].init {
                Some(value) => self.emit_for_init_var(lh, value, ctx)?,
                None => {
                    self.out.push_str("var ");
                    self.out.push_str(&ctx.local_names[&lh]);
                    let ty = ctx.func.local_variables[lh].ty;
                    self.emit_zero_init_tail(ty, ctx)?;
                }
            }
            deferred_for_init_local = Some(lh);
        }
        if let Some(lh) = deferred_for_init_local {
            ctx.deferred_vars[lh.index()] = false;
        }
        self.push_for_sep();

        // Condition clause: rendered inline, its `Emit`s are never processed.
        let mut preload_old_bindings: Vec<(naga::Handle<naga::Expression>, Option<String>)> =
            Vec::new();
        for (pointer, result) in &guard_preloads {
            let mut preload = String::from("workgroupUniformLoad(");
            self.emit_pointer_operand_into(*pointer, ctx, &mut preload)?;
            preload.push(')');
            let old = ctx.expr_names.insert(*result, preload);
            preload_old_bindings.push((*result, old));
        }

        if needs_negation {
            self.push_negated_condition(condition, ctx)?;
        } else {
            self.push_expr(condition, ctx)?;
        }

        for (result, old) in preload_old_bindings {
            if let Some(name) = old {
                ctx.expr_names.insert(result, name);
            } else {
                ctx.expr_names.remove(result);
            }
        }

        self.push_for_sep();

        if let Some(stmt) = update_stmt {
            let mut update_old_bindings: Vec<(naga::Handle<naga::Expression>, Option<String>)> =
                Vec::new();
            for (pointer, result) in &update_preloads {
                let mut preload = String::from("workgroupUniformLoad(");
                self.emit_pointer_operand_into(*pointer, ctx, &mut preload)?;
                preload.push(')');
                let old = ctx.expr_names.insert(*result, preload);
                update_old_bindings.push((*result, old));
            }
            self.emit_statement_inline(stmt, ctx)?;
            for (result, old) in update_old_bindings {
                if let Some(name) = old {
                    ctx.expr_names.insert(result, name);
                } else {
                    ctx.expr_names.remove(result);
                }
            }
        }

        self.out.push(')');
        self.open_brace();

        // The header rendered the guard and update cones inline: drop their children's uses, so a
        // value shared with the body is inlined, not bound to a dead `let`.
        for s in &body_stmts[..guard_idx] {
            if let naga::Statement::Emit(range) = s {
                for h in range.clone() {
                    crate::ir::visit::visit_expression_children(&ctx.exprs[h], |child| {
                        ctx.ref_counts[child.index()] =
                            ctx.ref_counts[child.index()].saturating_sub(1);
                    });
                }
            }
        }
        for stmt in continuing.iter() {
            if let naga::Statement::Emit(range) = stmt {
                for h in range.clone() {
                    crate::ir::visit::visit_expression_children(&ctx.exprs[h], |child| {
                        ctx.ref_counts[child.index()] =
                            ctx.ref_counts[child.index()].saturating_sub(1);
                    });
                }
            }
        }

        let remaining: Vec<_> = body_stmts
            .iter()
            .enumerate()
            .filter_map(|(j, s)| {
                if j == guard_idx || guard_preload_stmt_indices.contains(&j) {
                    None
                } else {
                    Some(*s)
                }
            })
            .collect();

        // naga wraps a `for` body in a `Block`; as the only non-`Emit` statement it prints
        // unwrapped, not `for(..){{body}}`.
        let mut non_emit: Vec<usize> = Vec::new();
        for (k, s) in remaining.iter().enumerate() {
            if !matches!(s, naga::Statement::Emit(_)) {
                non_emit.push(k);
            }
        }
        // The body is its own scope; leading Emits bind here too, except what
        // the header rendered.
        let hazard_mark = ctx.const_hazard_bindings.len();
        for &h in header_cone.iter() {
            ctx.for_header_values.insert(h);
        }
        if non_emit.len() == 1
            && let naga::Statement::Block(inner) = remaining[non_emit[0]]
        {
            for (k, s) in remaining.iter().enumerate() {
                if k == non_emit[0] {
                    continue;
                }
                let before = self.out.len();
                self.push_indent();
                let after_indent = self.out.len();
                self.generate_statement(s, ctx)?;
                if self.out.len() > after_indent {
                    self.push_newline();
                } else {
                    self.out.truncate(before);
                }
            }
            self.generate_block(inner, ctx)?;
            release_hazard_scope(ctx, hazard_mark);
            self.close_brace();
            self.push_newline();
            return Ok(true);
        }

        self.emit_stmts(&remaining, ctx)?;
        release_hazard_scope(ctx, hazard_mark);

        self.close_brace();
        self.push_newline();
        Ok(true)
    }

    /// `atomicStore(&p, v)` without the terminator: a plain store to `atomic<T>` is a type error
    /// strict consumers reject.
    fn emit_atomic_store(
        &mut self,
        pointer: naga::Handle<naga::Expression>,
        value: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let sep = self.comma_sep();
        self.out.push_str("atomicStore(");
        self.push_pointer_operand(pointer, ctx)?;
        self.out.push_str(sep);
        self.push_expr(value, ctx)?;
        self.out.push(')');
        Ok(())
    }

    /// A builtin's pointer operand: a variable-rooted place takes `&`, a pointer parameter is one
    /// already (`&p` would be a type error).
    pub(super) fn emit_pointer_operand_into(
        &self,
        pointer: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        if self.pointer_is_ptr_value(pointer, ctx) {
            self.emit_expr_into(pointer, ctx, out)
        } else {
            out.push('&');
            self.emit_lvalue_into(pointer, ctx, out)
        }
    }

    // MARK: Rendering into the output

    /// [`Self::emit_expr_into`] straight into the output, as each `push_` form below does for its
    /// emitter: expression emission never reads the output, so it is lent out; bytes rendered
    /// before an error stay, discarded with the whole text.
    pub(super) fn push_expr(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let mut out = std::mem::take(&mut self.out);
        let result = self.emit_expr_into(expr, ctx, &mut out);
        self.out = out;
        result
    }

    fn push_lvalue(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let mut out = std::mem::take(&mut self.out);
        let result = self.emit_lvalue_into(expr, ctx, &mut out);
        self.out = out;
        result
    }

    fn push_pointer_operand(
        &mut self,
        pointer: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let mut out = std::mem::take(&mut self.out);
        let result = self.emit_pointer_operand_into(pointer, ctx, &mut out);
        self.out = out;
        result
    }

    fn push_negated_condition(
        &mut self,
        cond: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let mut out = std::mem::take(&mut self.out);
        let result = self.emit_negated_condition_into(cond, ctx, &mut out);
        self.out = out;
        result
    }

    /// `expr` as a literal at `site`, else rendered where it stands.
    pub(super) fn push_literal_or_expr(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        site: LiteralSite,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        if let Some(lit) = self.inline_scalar_literal(expr, ctx) {
            let mut out = std::mem::take(&mut self.out);
            self.push_literal_at(lit, site, &mut out);
            self.out = out;
            return Ok(());
        }
        self.push_expr(expr, ctx)
    }

    fn push_expr_with_scalar_hint(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        hint: Option<naga::Scalar>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let mut out = std::mem::take(&mut self.out);
        let result = self.emit_expr_with_scalar_hint_into(expr, hint, ctx, &mut out);
        self.out = out;
        result
    }

    /// `true` when `pointer` is already a `ptr<>` value (a `ptr<...>` parameter).
    pub(super) fn pointer_is_ptr_value(
        &self,
        pointer: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        matches!(
            ctx.exprs[pointer],
            naga::Expression::FunctionArgument(idx)
            if matches!(
                self.module.types[ctx.func.arguments[idx as usize].ty].inner,
                naga::TypeInner::Pointer { .. }
            )
        )
    }

    /// One statement without indent / newline / terminator, for the for-update clause.
    fn emit_statement_inline(
        &mut self,
        stmt: &naga::Statement,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        match stmt {
            naga::Statement::Store { pointer, value } => {
                if self.atomic_scalar_for_expr(*pointer, ctx).is_some() {
                    self.emit_atomic_store(*pointer, *value, ctx)?;
                } else {
                    self.emit_assignment(*pointer, *value, ctx)?;
                }
            }
            naga::Statement::Call {
                function,
                arguments,
                result: _,
            } => {
                self.out
                    .push_str(&self.emit_call(*function, arguments, ctx)?);
            }
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => self.emit_image_store(*image, *coordinate, *array_index, *value, ctx)?,
            _ => {
                return Err(Error::Emit(format!(
                    "unsupported for-loop update {} in function '{}'",
                    statement_kind(stmt),
                    ctx.display_name,
                )));
            }
        }
        Ok(())
    }

    /// Recognise `Store(ptr, Binary(op, Load(ptr), rhs))` or its commutative
    /// mirror: the compound-assign token plus the "other" operand.
    fn try_compound_assign(
        &self,
        pointer: naga::Handle<naga::Expression>,
        value: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<(&'static str, naga::Handle<naga::Expression>)> {
        // A bound value renders as a name, not as the binary.
        if ctx.expr_names.contains_key(value) {
            return None;
        }
        let naga::Expression::Binary { op, left, right } = &ctx.exprs[value] else {
            return None;
        };
        let (cop, commutative) = compound_assign_info(*op)?;

        let left_is_self = !ctx.expr_names.contains_key(left) && {
            if let naga::Expression::Load { pointer: p } = &ctx.exprs[*left] {
                ptrs_structurally_equal(*p, pointer, ctx.exprs)
            } else {
                false
            }
        };
        if left_is_self {
            return Some((cop, *right));
        }

        // The mirror swaps operands, which transposes a matrix product; the
        // left-self fold keeps operand order and needs no guard.
        if commutative
            && !ctx.expr_names.contains_key(right)
            && let naga::Expression::Load { pointer: p } = &ctx.exprs[*right]
            && ptrs_structurally_equal(*p, pointer, ctx.exprs)
            && (*op != naga::BinaryOperator::Multiply
                || self.multiply_is_commutative(*left, *right, ctx))
        {
            return Some((cop, *left));
        }

        None
    }

    /// `*` commutes except as a linear-algebra product (`mat*mat`, `mat*vec`, `vec*mat`), where
    /// swapping the operands transposes the product.
    fn multiply_is_commutative(
        &self,
        left: naga::Handle<naga::Expression>,
        right: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        use naga::TypeInner as TI;
        let l = ctx.ty(left).inner_with(&self.module.types);
        let r = ctx.ty(right).inner_with(&self.module.types);
        let l_mat = matches!(l, TI::Matrix { .. });
        let r_mat = matches!(r, TI::Matrix { .. });
        let l_vec = matches!(l, TI::Vector { .. });
        let r_vec = matches!(r, TI::Vector { .. });
        !((l_mat && (r_mat || r_vec)) || (r_mat && l_vec))
    }

    /// `++`/`--` for `+= 1`/`-= 1` on an `i32` or `u32` scalar, which WGSL increments (64-bit
    /// integers keep `+= 1`); `value` is the `Store`'s binary, typed as the lvalue.
    fn try_increment(
        &self,
        cop: &str,
        other: naga::Handle<naga::Expression>,
        value: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<&'static str> {
        let token = match cop {
            "+=" => "++",
            "-=" => "--",
            _ => return None,
        };
        // A bound `1` renders as a name, not the literal.
        if ctx.expr_names.contains_key(other) {
            return None;
        }
        let is_one = matches!(
            ctx.exprs[other],
            naga::Expression::Literal(
                naga::Literal::I32(1) | naga::Literal::U32(1) | naga::Literal::AbstractInt(1)
            )
        );
        if !is_one {
            return None;
        }
        matches!(
            ctx.ty(value).inner_with(&self.module.types),
            naga::TypeInner::Scalar(naga::Scalar {
                kind: naga::ScalarKind::Sint | naga::ScalarKind::Uint,
                width: 4,
            })
        )
        .then_some(token)
    }

    /// A compound assignment's right side, a splat eliding to its scalar under arithmetic.
    fn push_compound_assign_rhs(
        &mut self,
        cop: &str,
        other: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        if matches!(cop, "+=" | "-=" | "*=" | "/=" | "%=")
            && let Some(scalar) = self.try_splat_scalar(other, ctx)
        {
            let mut out = std::mem::take(&mut self.out);
            let result = self.emit_constructor_arg_into(scalar, ctx, &mut out);
            self.out = out;
            return result;
        }
        self.push_expr(other, ctx)
    }

    /// A call statement: `<call>;` when nothing reads the result, the text stashed for its use when
    /// `inlineable_calls` holds it, else `let <name>=<call>;`.
    fn emit_call_result(
        &mut self,
        call: &str,
        result: Option<naga::Handle<naga::Expression>>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) {
        if let Some(handle) = result {
            // Unread (only uses count a statement result): keep the call, drop the `let`.
            if ctx.ref_counts[handle.index()] == 0 {
                self.out.push_str(call);
                self.out.push(';');
                return;
            }
            if ctx.inlineable_calls.contains(handle) {
                // Stash only within the depth budget: tint's parser limit rejects what naga's
                // self-check accepts, and a binding renders as a leaf, resetting the chain.
                if ctx
                    .stashed_call_depth
                    .get(handle)
                    .is_none_or(|d| *d <= MAX_RENDER_DEPTH)
                {
                    ctx.expr_names.insert(handle, call.to_string());
                    return;
                }
                // Bound after all: `inlineable_calls` then means "stashed"
                // for everything that prices or scans the result by it.
                ctx.stashed_call_depth.remove(handle);
                ctx.inlineable_calls.remove(handle);
            }
            let name = ctx.next_expr_name();
            self.out.push_str("let ");
            self.out.push_str(&name);
            self.push_assign();
            self.out.push_str(call);
            self.out.push(';');
            ctx.expr_names.insert(handle, name);
        } else {
            self.out.push_str(call);
            self.out.push(';');
        }
    }
}

impl<'a> Generator<'a> {
    pub(super) fn atomic_scalar_for_expr(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<naga::Scalar> {
        match ctx.ty(expr).inner_with(&self.module.types) {
            naga::TypeInner::Atomic(s) => Some(*s),
            naga::TypeInner::Pointer { base, .. } => match &self.module.types[*base].inner {
                naga::TypeInner::Atomic(s) => Some(*s),
                _ => None,
            },
            _ => None,
        }
    }
}

// MARK: Statement-level helpers

/// The compound-assignment token of `op` and whether `lhs = rhs <op> lhs` may fold too (the caller
/// excludes matrix products from `Multiply`); `None` without a compound form.
fn compound_assign_info(op: naga::BinaryOperator) -> Option<(&'static str, bool)> {
    use naga::BinaryOperator as B;
    match op {
        B::Add => Some(("+=", true)),
        B::Subtract => Some(("-=", false)),
        B::Multiply => Some(("*=", true)),
        B::Divide => Some(("/=", false)),
        B::Modulo => Some(("%=", false)),
        B::And => Some(("&=", true)),
        B::ExclusiveOr => Some(("^=", true)),
        B::InclusiveOr => Some(("|=", true)),
        B::ShiftLeft => Some(("<<=", false)),
        B::ShiftRight => Some((">>=", false)),
        _ => None,
    }
}

/// Whether two pointers walk the same `Access`/`AccessIndex` chain from the same root.
fn ptrs_structurally_equal(
    a: naga::Handle<naga::Expression>,
    b: naga::Handle<naga::Expression>,
    exprs: &naga::Arena<naga::Expression>,
) -> bool {
    if a == b {
        return true;
    }
    use naga::Expression as E;
    match (&exprs[a], &exprs[b]) {
        (E::GlobalVariable(ga), E::GlobalVariable(gb)) => ga == gb,
        (E::LocalVariable(la), E::LocalVariable(lb)) => la == lb,
        (E::FunctionArgument(ia), E::FunctionArgument(ib)) => ia == ib,
        (
            E::AccessIndex {
                base: ba,
                index: ia,
            },
            E::AccessIndex {
                base: bb,
                index: ib,
            },
        ) => ia == ib && ptrs_structurally_equal(*ba, *bb, exprs),
        (
            E::Access {
                base: ba,
                index: ia,
            },
            E::Access {
                base: bb,
                index: ib,
            },
        ) => {
            // Same index handle, or equal literals; distinct dynamic indices never match.
            if ia == ib {
                return ptrs_structurally_equal(*ba, *bb, exprs);
            }
            if let (E::Literal(la), E::Literal(lb)) = (&exprs[*ia], &exprs[*ib]) {
                la == lb && ptrs_structurally_equal(*ba, *bb, exprs)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn subgroup_collective_name(
    op: naga::SubgroupOperation,
    collective_op: naga::CollectiveOperation,
) -> Result<&'static str, Error> {
    use naga::CollectiveOperation as C;
    use naga::SubgroupOperation as S;
    match (collective_op, op) {
        (C::Reduce, S::All) => Ok("subgroupAll"),
        (C::Reduce, S::Any) => Ok("subgroupAny"),
        (C::Reduce, S::Add) => Ok("subgroupAdd"),
        (C::Reduce, S::Mul) => Ok("subgroupMul"),
        (C::Reduce, S::Min) => Ok("subgroupMin"),
        (C::Reduce, S::Max) => Ok("subgroupMax"),
        (C::Reduce, S::And) => Ok("subgroupAnd"),
        (C::Reduce, S::Or) => Ok("subgroupOr"),
        (C::Reduce, S::Xor) => Ok("subgroupXor"),
        (C::InclusiveScan, S::Add) => Ok("subgroupInclusiveAdd"),
        (C::InclusiveScan, S::Mul) => Ok("subgroupInclusiveMul"),
        (C::ExclusiveScan, S::Add) => Ok("subgroupExclusiveAdd"),
        (C::ExclusiveScan, S::Mul) => Ok("subgroupExclusiveMul"),
        _ => Err(Error::Emit(format!(
            "unsupported subgroup collective operation: {:?}/{:?}",
            collective_op, op,
        ))),
    }
}

fn subgroup_gather_name_and_index(
    mode: &naga::GatherMode,
) -> (&'static str, Option<naga::Handle<naga::Expression>>) {
    match *mode {
        naga::GatherMode::BroadcastFirst => ("subgroupBroadcastFirst", None),
        naga::GatherMode::Broadcast(h) => ("subgroupBroadcast", Some(h)),
        naga::GatherMode::Shuffle(h) => ("subgroupShuffle", Some(h)),
        naga::GatherMode::ShuffleDown(h) => ("subgroupShuffleDown", Some(h)),
        naga::GatherMode::ShuffleUp(h) => ("subgroupShuffleUp", Some(h)),
        naga::GatherMode::ShuffleXor(h) => ("subgroupShuffleXor", Some(h)),
        naga::GatherMode::QuadBroadcast(h) => ("quadBroadcast", Some(h)),
        naga::GatherMode::QuadSwap(naga::Direction::X) => ("quadSwapX", None),
        naga::GatherMode::QuadSwap(naga::Direction::Y) => ("quadSwapY", None),
        naga::GatherMode::QuadSwap(naga::Direction::Diagonal) => ("quadSwapDiagonal", None),
    }
}

/// The generator's refusal of a statement it has no spelling for, which hands the module to
/// [`crate::run`]'s fallback ladder.
fn unsupported_statement(what: &str, ctx: &FunctionCtx<'_, '_>) -> Error {
    Error::Emit(format!(
        "unsupported {what} in function '{}'",
        ctx.display_name
    ))
}
