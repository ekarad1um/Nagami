//! Which locals declare at their first whole store (a ray query at its reset) instead of the
//! body's top, and which a `for` header declares.

use crate::handle_set::HandleSet;
use crate::passes::expr_util::root_local_var;

/// Marks in `seen` every local `block`'s subtree references: a value read is a `Load` or a
/// ray-query read in an `Emit` range, any other reference a pointer operand `root_local_var`
/// roots.
fn collect_block_local_refs(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    expr_reads: &[Option<naga::Handle<naga::LocalVariable>>],
    seen: &mut [bool],
) {
    crate::ir::visit::for_each_statement(block, &mut |stmt| match stmt {
        naga::Statement::Emit(range) => {
            for h in range.clone() {
                if let Some(lh) = expr_reads[h.index()] {
                    seen[lh.index()] = true;
                }
            }
        }
        other => crate::ir::visit::visit_statement_operands(other, false, &mut |h| {
            if let Some(lh) = root_local_var(h, expressions) {
                seen[lh.index()] = true;
            }
        }),
    });
}

/// Per expression, the local a `Load` or a ray-query read reads through.
fn load_source_locals(func: &naga::Function) -> Vec<Option<naga::Handle<naga::LocalVariable>>> {
    let mut expr_reads = vec![None; func.expressions.len()];
    for (eh, expr) in func.expressions.iter() {
        let pointer = match *expr {
            naga::Expression::Load { pointer } => pointer,
            naga::Expression::RayQueryGetIntersection { query, .. }
            | naga::Expression::RayQueryVertexPositions { query, .. } => query,
            _ => continue,
        };
        expr_reads[eh.index()] = root_local_var(pointer, &func.expressions);
    }
    expr_reads
}

/// `(deferrable, dead)` per local: a dead one is never referenced; a deferrable one declares at
/// its first `Store`, at any depth.  A local defers when its first reference in a block is a
/// direct whole-variable `Store` at that level, which makes any initializer dead, and every
/// reference stays inside that block, so the `var` emitted at the store stays in scope.  A ray
/// query takes no store: its `Begin`, the reset of one declared in a loop, stands for it, and
/// WGSL spells that reset only as the declaration.  Under a loop's `continuing` the reset alone
/// declares.
pub(in crate::generator) fn find_deferrable_vars(func: &naga::Function) -> (Vec<bool>, Vec<bool>) {
    let local_len = func.local_variables.len();
    let expr_reads = load_source_locals(func);

    let candidates = vec![true; local_len];

    let mut deferrable = vec![false; local_len];
    scan_block_deferrable_vars(
        &func.body,
        &func.expressions,
        &expr_reads,
        &candidates,
        &mut deferrable,
        false,
    );

    let mut seen = vec![false; local_len];
    collect_block_local_refs(&func.body, &func.expressions, &expr_reads, &mut seen);
    let mut dead = vec![false; local_len];
    for (h, _) in func.local_variables.iter() {
        if !seen[h.index()] {
            dead[h.index()] = true;
        }
    }

    (deferrable, dead)
}

/// Where an owned arm sits in its statement.
#[derive(Clone, Copy, PartialEq)]
enum Arm {
    /// An `If` arm, a `Switch` case or a bare block.
    Branch,
    LoopBody,
    Continuing,
}

/// A [`for_each_owned_arm`] visitor: the arm, its candidates, its place, and the result table.
type OwnedArmVisit<'v, R> = dyn FnMut(&naga::Block, &[bool], Arm, &mut R) + 'v;

/// Hands `visit` each arm of a statement that solely owns a candidate, with the candidates that
/// arm alone references: a candidate a sibling also touches (another `If` arm or `Switch` case, a
/// loop's body beside its `continuing`) would have its declaration moved out from under a use.
#[allow(clippy::too_many_arguments)]
fn for_each_owned_arm<R>(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    expr_reads: &[Option<naga::Handle<naga::LocalVariable>>],
    candidates: &[bool],
    result: &mut R,
    resolved: fn(&R, usize) -> bool,
    ref_owner: &[Option<usize>],
    visit: &mut OwnedArmVisit<'_, R>,
) {
    let local_len = candidates.len();
    for (idx, stmt) in block.iter().enumerate() {
        let owned: Vec<bool> = (0..local_len)
            .map(|i| candidates[i] && !resolved(result, i) && ref_owner[i] == Some(idx))
            .collect();
        if !owned.contains(&true) {
            continue;
        }
        let seen_in = |b: &naga::Block| {
            let mut s = vec![false; local_len];
            collect_block_local_refs(b, expressions, expr_reads, &mut s);
            s
        };
        let only = |mine: &[bool], theirs: &[bool]| -> Vec<bool> {
            (0..local_len)
                .map(|i| owned[i] && mine[i] && !theirs[i])
                .collect()
        };
        // One `owned` snapshot for every arm is exact: the arms' candidates are disjoint, and a
        // recursion resolves nothing outside the candidates it was handed.
        let arms: Vec<(&naga::Block, Vec<bool>, Arm)> = match stmt {
            naga::Statement::If { accept, reject, .. } => {
                let (seen_a, seen_r) = (seen_in(accept), seen_in(reject));
                vec![
                    (accept, only(&seen_a, &seen_r), Arm::Branch),
                    (reject, only(&seen_r, &seen_a), Arm::Branch),
                ]
            }
            naga::Statement::Switch { cases, .. } => {
                let case_seen: Vec<Vec<bool>> =
                    cases.iter().map(|case| seen_in(&case.body)).collect();
                cases
                    .iter()
                    .enumerate()
                    .map(|(ci, case)| {
                        let cands = (0..local_len)
                            .map(|i| {
                                owned[i]
                                    && case_seen[ci][i]
                                    && !case_seen.iter().enumerate().any(|(cj, s)| cj != ci && s[i])
                            })
                            .collect();
                        (&case.body, cands, Arm::Branch)
                    })
                    .collect()
            }
            naga::Statement::Block(inner) => vec![(inner, owned.clone(), Arm::Branch)],
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                let (seen_b, seen_c) = (seen_in(body), seen_in(continuing));
                vec![
                    (body, only(&seen_b, &seen_c), Arm::LoopBody),
                    (continuing, only(&seen_c, &seen_b), Arm::Continuing),
                ]
            }
            _ => Vec::new(),
        };
        for (arm, cands, place) in arms {
            visit(arm, &cands, place, result);
        }
    }
}

/// `candidates[i]`: every reference of local `i` lies within `block`, which `in_continuing` places
/// under a loop's `continuing`, where only a ray query's reset declares.
fn scan_block_deferrable_vars(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    expr_reads: &[Option<naga::Handle<naga::LocalVariable>>],
    candidates: &[bool],
    result: &mut Vec<bool>,
    in_continuing: bool,
) {
    let local_len = result.len();
    if !candidates.iter().any(|&b| b) {
        return;
    }

    let ref_owner = compute_block_ownership(block, expressions, expr_reads, local_len);

    // A direct Store (outside a `continuing`) or ray-query `Begin` to a candidate not yet seen at
    // this level defers it.
    let mut seen = vec![false; local_len];
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    if let Some(lh) = expr_reads[h.index()]
                        && candidates[lh.index()]
                    {
                        seen[lh.index()] = true;
                    }
                }
            }
            naga::Statement::Store { pointer, .. }
            | naga::Statement::RayQuery {
                query: pointer,
                fun: naga::RayQueryFunction::Begin,
            } => {
                if let naga::Expression::LocalVariable(lh) = expressions[*pointer] {
                    // A store at a `continuing`'s top level may print as a `for` header's
                    // update, which takes no declaration, and the stores nested deeper stay
                    // undeferred with it; a reset never prints there.
                    let declares =
                        !in_continuing || matches!(stmt, naga::Statement::RayQuery { .. });
                    if declares
                        && candidates[lh.index()]
                        && !seen[lh.index()]
                        && !result[lh.index()]
                    {
                        result[lh.index()] = true;
                    }
                    seen[lh.index()] = true;
                } else if let Some(lh) = root_local_var(*pointer, expressions) {
                    // An indirect store never defers, but marks the variable seen.
                    if candidates[lh.index()] {
                        seen[lh.index()] = true;
                    }
                }
            }
            other => {
                crate::ir::visit::visit_statement_operands(other, false, &mut |h| {
                    if let Some(lh) = root_local_var(h, expressions)
                        && candidates[lh.index()]
                    {
                        seen[lh.index()] = true;
                    }
                });
                for nested in crate::ir::visit::nested_blocks(other) {
                    collect_block_local_refs(nested, expressions, expr_reads, &mut seen);
                }
            }
        }
    }

    for_each_owned_arm(
        block,
        expressions,
        expr_reads,
        candidates,
        result,
        |done, i| done[i],
        &ref_owner,
        &mut |arm, cands, place, result| {
            let in_continuing = in_continuing || place == Arm::Continuing;
            scan_block_deferrable_vars(arm, expressions, expr_reads, cands, result, in_continuing)
        },
    );
}

/// Per local, the guard of the for-shaped `Loop` (at any depth) whose header declares it, the
/// loop alone referencing it; one local per loop.  The emitter keys the header on the same guard;
/// loops may share one, so it also checks the local is its own.
pub(super) fn find_for_loop_vars(
    func: &naga::Function,
    must_bind: &HandleSet<naga::Expression>,
    deferred: &[bool],
) -> Vec<Option<naga::Handle<naga::Expression>>> {
    let local_len = func.local_variables.len();
    let expr_reads = load_source_locals(func);

    // A local without an init is zero-initialised and a candidate all the same.
    let candidates = vec![true; local_len];

    let mut result = vec![None; local_len];
    scan_block_for_loop_vars(
        &func.body,
        &func.expressions,
        &func.local_variables,
        &expr_reads,
        &candidates,
        &mut result,
        must_bind,
        deferred,
        false,
    );
    result
}

/// Owner sentinel: referenced by more than one statement.
const MULTI_OWNER: usize = usize::MAX;

fn mark_owner(ref_owner: &mut [Option<usize>], lh_idx: usize, idx: usize) {
    match ref_owner[lh_idx] {
        None => ref_owner[lh_idx] = Some(idx),
        Some(prev) if prev == idx => {}
        _ => ref_owner[lh_idx] = Some(MULTI_OWNER),
    }
}

/// Per local, the statement index in `block` owning all of its references:
/// `None` when unreferenced, `Some(MULTI_OWNER)` when several statements do.
fn compute_block_ownership(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    expr_reads: &[Option<naga::Handle<naga::LocalVariable>>],
    local_len: usize,
) -> Vec<Option<usize>> {
    let mut ref_owner: Vec<Option<usize>> = vec![None; local_len];
    let mut tmp_seen = vec![false; local_len];

    for (idx, stmt) in block.iter().enumerate() {
        match stmt {
            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    if let Some(lh) = expr_reads[h.index()] {
                        mark_owner(&mut ref_owner, lh.index(), idx);
                    }
                }
            }
            other => crate::ir::visit::visit_statement_operands(other, false, &mut |h| {
                if let Some(lh) = root_local_var(h, expressions) {
                    mark_owner(&mut ref_owner, lh.index(), idx);
                }
            }),
        }
        let mut nested = crate::ir::visit::nested_blocks(stmt).peekable();
        if nested.peek().is_none() {
            continue;
        }
        tmp_seen.fill(false);
        for sub in nested {
            collect_block_local_refs(sub, expressions, expr_reads, &mut tmp_seen);
        }
        for (i, &s) in tmp_seen.iter().enumerate() {
            if s {
                mark_owner(&mut ref_owner, i, idx);
            }
        }
    }

    ref_owner
}

fn guard_reads(
    condition: naga::Handle<naga::Expression>,
    local: naga::Handle<naga::LocalVariable>,
    expressions: &naga::Arena<naga::Expression>,
    expr_reads: &[Option<naga::Handle<naga::LocalVariable>>],
) -> bool {
    let mut pending = vec![condition];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(h) = pending.pop() {
        if !seen.insert(h) {
            continue;
        }
        if expr_reads[h.index()] == Some(local) {
            return true;
        }
        crate::ir::visit::visit_expression_children(&expressions[h], |c| pending.push(c));
    }
    false
}

/// Preorder index of the first statement in `block` whose own operands or
/// `Emit` loads reference `local`; `usize::MAX` when none does.
fn first_reference(
    block: &naga::Block,
    local: naga::Handle<naga::LocalVariable>,
    expressions: &naga::Arena<naga::Expression>,
    expr_reads: &[Option<naga::Handle<naga::LocalVariable>>],
) -> usize {
    let (mut pos, mut first) = (0, usize::MAX);
    crate::ir::visit::for_each_statement(block, &mut |stmt| {
        if first == usize::MAX {
            let hit = match stmt {
                naga::Statement::Emit(range) => {
                    range.clone().any(|h| expr_reads[h.index()] == Some(local))
                }
                other => {
                    let mut hit = false;
                    crate::ir::visit::visit_statement_operands(other, false, &mut |h| {
                        hit |= root_local_var(h, expressions) == Some(local);
                    });
                    hit
                }
            };
            if hit {
                first = pos;
            }
        }
        pos += 1;
    });
    first
}

/// `candidates[i]`: every reference of local `i` lies within `block`.
#[allow(clippy::too_many_arguments)]
fn scan_block_for_loop_vars(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    local_variables: &naga::Arena<naga::LocalVariable>,
    expr_reads: &[Option<naga::Handle<naga::LocalVariable>>],
    candidates: &[bool],
    result: &mut Vec<Option<naga::Handle<naga::Expression>>>,
    must_bind: &HandleSet<naga::Expression>,
    deferred: &[bool],
    // Past a `Loop`: a declaration's init moved into a nested `for` header would re-run every
    // outer iteration where the source ran it once; nested `for`s re-init through a `Store`.
    inside_loop: bool,
) {
    let local_len = result.len();
    if inside_loop || !candidates.iter().any(|&b| b) {
        return;
    }

    let ref_owner = compute_block_ownership(block, expressions, expr_reads, local_len);
    let stmts: Vec<_> = block.iter().collect();

    // A whole `Store` to a deferred local right before the loop is the emitter's `[Store, Loop]`
    // init, and keeps the header unless the loop's counter claims it: handing it to another
    // local gains no byte and detaches the counter, which costs tint its finiteness proof.
    let external_init = |owner: usize| {
        if owner > 0
            && let naga::Statement::Store { pointer, .. } = stmts[owner - 1]
            && let naga::Expression::LocalVariable(x) = expressions[*pointer]
        {
            deferred[x.index()]
                && !super::local_var_in_stmts(&stmts[..owner - 1], x, expressions)
                && !super::local_var_in_stmts(&stmts[owner + 1..], x, expressions)
        } else {
            false
        }
    };

    // Per loop, the most loop-variable-like local it alone references takes the header: the one
    // `continuing` stores; else, unless deferred (`var G=i;` at its first store beats
    // `for(var G=0i;..){G=i;`) or held by that `[Store, Loop]` init, the one the guard reads, then
    // one the body whole-stores, then any; ties to the one the body touches first, then the first
    // declared.  Declaration order alone is unstable across passes (naga lowers a top-level `for`
    // init to a declaration); the rank is not.
    type Key = (u8, std::cmp::Reverse<usize>);
    let mut best: Vec<Option<(Key, usize, naga::Handle<naga::Expression>)>> =
        vec![None; stmts.len()];
    for (h, _local) in local_variables.iter() {
        let i = h.index();
        if !candidates[i] || result[i].is_some() {
            continue;
        }
        let Some(owner) = ref_owner[i] else { continue };
        if owner == MULTI_OWNER {
            continue;
        }
        let naga::Statement::Loop {
            body,
            continuing,
            break_if,
        } = stmts[owner]
        else {
            continue;
        };
        let Some(shape) = crate::generator::stmt_emit::emittable_for_loop_shape(
            body,
            continuing,
            break_if,
            expressions,
            must_bind,
        ) else {
            continue;
        };
        let stores_whole = |block: &naga::Block| {
            crate::ir::visit::any_statement(block, &mut |s| {
                matches!(s, naga::Statement::Store { pointer, .. }
                    if matches!(expressions[*pointer], naga::Expression::LocalVariable(lh) if lh == h))
            })
        };
        let rank = if stores_whole(continuing) {
            3
        } else if deferred[i] || external_init(owner) {
            continue;
        } else if guard_reads(shape.condition, h, expressions, expr_reads) {
            2
        } else if stores_whole(body) {
            1
        } else {
            0
        };
        let key = (
            rank,
            std::cmp::Reverse(first_reference(body, h, expressions, expr_reads)),
        );
        if best[owner].is_none_or(|(k, ..)| key > k) {
            best[owner] = Some((key, i, shape.condition));
        }
    }
    for (_, i, condition) in best.into_iter().flatten() {
        result[i] = Some(condition);
    }

    for_each_owned_arm(
        block,
        expressions,
        expr_reads,
        candidates,
        result,
        |done, i| done[i].is_some(),
        &ref_owner,
        &mut |arm, cands, place, result| {
            scan_block_for_loop_vars(
                arm,
                expressions,
                local_variables,
                expr_reads,
                cands,
                result,
                must_bind,
                deferred,
                inside_loop || place != Arm::Branch,
            )
        },
    );
}
