//! Per-expression reference counts, standing in for how often the emitter renders each value.
//! Every emission-time collapse that renders one operand for several references needs a discount
//! here, or the pricing binds a `let` the text uses once, which a second pass drops.

use super::twins::Twins;
use crate::handle_set::HandleSet;
use crate::passes::expr_util::RefCount;

use crate::generator::core::FunctionExprInfo;
use crate::generator::expr_emit::{
    child_needs_parens, compose_is_all_zero, compose_is_splat, matrix_flatten_scalars,
    swizzle_component, unary_child_needs_parens,
};

use crate::analysis::{Classes, ExprClass};

/// [`crate::passes::expr_util::live_expression_ref_counts`] and the parenthesised uses, as the
/// generator caches them.
pub(super) fn compute_expression_ref_counts(func: &naga::Function) -> FunctionExprInfo {
    let (ref_counts, live) = crate::passes::expr_util::live_expression_ref_counts(func);
    let paren_uses = paren_uses_in(&func.expressions, &live);
    FunctionExprInfo {
        ref_counts,
        live,
        paren_uses,
    }
}

/// Per expression, how many live consumers parenthesise its inline text ([`child_needs_parens`],
/// or any operator under a postfix access): the binder charges an inlined use the parentheses,
/// which a `let` name never takes.
fn paren_uses_in(expressions: &naga::Arena<naga::Expression>, live: &[bool]) -> Vec<u16> {
    let mut uses = vec![0u16; expressions.len()];
    let mut wrap = |h: naga::Handle<naga::Expression>| {
        uses[h.index()] = uses[h.index()].saturating_add(1);
    };
    for (h, expr) in expressions.iter() {
        if !live[h.index()] {
            continue;
        }
        match expr {
            naga::Expression::Binary { op, left, right } => {
                if child_needs_parens(*left, expressions, *op, false, false) {
                    wrap(*left);
                }
                if child_needs_parens(*right, expressions, *op, true, false) {
                    wrap(*right);
                }
            }
            naga::Expression::Unary { expr, .. } => {
                if unary_child_needs_parens(*expr, expressions, false) {
                    wrap(*expr);
                }
            }
            naga::Expression::AccessIndex { base, .. }
            | naga::Expression::Access { base, .. }
            | naga::Expression::Swizzle { vector: base, .. } => {
                if matches!(
                    expressions[*base],
                    naga::Expression::Binary { .. }
                        | naga::Expression::Unary { .. }
                        | naga::Expression::Select { .. }
                ) {
                    wrap(*base);
                }
            }
            _ => {}
        }
    }
    uses
}

/// Discounts the references from initializer trees no body `let` can serve: a hoisted
/// `var x = <init>;` renders before any `Emit` is priced and a deferred or dead local never
/// renders its init; only a `for`-header local's renders after the `Emit`.  A subtree two
/// initializers share is discounted once.
pub(super) fn discount_initializer_refs(
    func: &naga::Function,
    for_loop_vars: &[Option<naga::Handle<naga::Expression>>],
    counts: &mut [RefCount],
) {
    let mut visited = vec![false; func.expressions.len()];
    let mut stack: Vec<_> = func
        .local_variables
        .iter()
        .filter(|(lh, _)| for_loop_vars[lh.index()].is_none())
        .filter_map(|(_, local)| local.init)
        .collect();
    while let Some(h) = stack.pop() {
        if std::mem::replace(&mut visited[h.index()], true) {
            continue;
        }
        crate::ir::visit::visit_expression_children(&func.expressions[h], |child| {
            counts[child.index()] = counts[child.index()].saturating_sub(1);
            stack.push(child);
        });
    }
}

/// The swizzle base a `Compose` component folds into ([`swizzle_component`]), as a value;
/// types come from `finfo`, the census running before any `FunctionCtx` exists.
fn swizzle_component_base<'t>(
    handle: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    finfo: &'t naga::valid::FunctionInfo,
    types: &'t naga::UniqueArena<naga::Type>,
    twins: &Twins,
) -> Option<naga::Handle<naga::Expression>> {
    swizzle_component(handle, expressions, types, &|b| {
        finfo[b].ty.inner_with(types)
    })
    .map(|(base, _)| twins.first_of(base).unwrap_or(base))
}

/// Whether `h`'s cone holds a statement result or an expensive op, where an over-discount costs
/// more than bytes: a call stashed on a count of one runs twice, and a fetch `loop_sunk_work`
/// modelled as bound (on the counts before this discount) could sink into a loop unpinned.
fn cone_has_call_or_image(h: naga::Handle<naga::Expression>, classes: &Classes) -> bool {
    classes[h].any(ExprClass::STMT_RESULT_IN_CONE | ExprClass::EXPENSIVE_IN_CONE)
}

/// Discounts the component references a `Compose` fold does not render, mirroring `emit_expr`'s
/// `Compose` arm in its order:
///
/// 1. all-zero -> `vecNf()`: recognised only to keep 2 and 3 off it (its zero leaves never bind);
/// 2. a run of same-base swizzle components -> `vec4(a.xy,0,1)`: the base renders once per run;
/// 3. splat -> `vec4f(d)`: only slot 0 renders.
///
/// 2 compares bases as values (a lane off a twin is a lane of its first spelling) and forms a run
/// only where every component is certain to inline (a count of one never binds by bytes;
/// `must_bind` covers the force-bind); a constant constructor forms only the whole swizzle.  3 is
/// withheld from a component a flat form spells lane by lane.  Both decline a cone holding a call
/// or an image op ([`cone_has_call_or_image`]); the over-discounts left (a component the
/// render-depth cap or a const-hazard binding names anyway, a run in a column the matrix arm
/// flattens) cost bytes, not meaning.
#[allow(clippy::too_many_arguments)]
pub(super) fn discount_compose_folds(
    func: &naga::Function,
    finfo: &naga::valid::FunctionInfo,
    types: &naga::UniqueArena<naga::Type>,
    classes: &Classes,
    must_bind: &HandleSet<naga::Expression>,
    live: &[bool],
    flat_composes: &[u8],
    twins: &Twins,
    counts: &mut [RefCount],
) {
    let expressions = &func.expressions;
    // Only a live `Compose` had its components counted.  Spelled flat: a column of a matrix the
    // emitter may flatten (which form wins turns on rendered lengths unknown here), and a
    // component of a constant vector constructor, which always spells its lanes.
    let mut spelled_flat = vec![false; expressions.len()];
    for (mh, expr) in expressions.iter() {
        if !live[mh.index()] {
            continue;
        }
        let naga::Expression::Compose { ty, components } = expr else {
            continue;
        };
        let const_vector = flat_composes[mh.index()] != 0
            && matches!(types[*ty].inner, naga::TypeInner::Vector { .. });
        if const_vector
            || matrix_flatten_scalars(*ty, components, types, expressions, &|_| false).is_some()
        {
            for &c in components.iter() {
                spelled_flat[c.index()] = true;
            }
        }
    }

    // Decisions read the census counts and land together: no run's discount decides another's.
    let mut deltas = vec![0 as RefCount; expressions.len()];
    let inlined = |c: naga::Handle<naga::Expression>, counts: &[RefCount]| {
        counts[c.index()] == 1 && !must_bind.contains(c)
    };

    for (ch, expr) in expressions.iter() {
        if !live[ch.index()] {
            continue;
        }
        let naga::Expression::Compose { ty, components } = expr else {
            continue;
        };
        // The all-zero fold takes matrices too; the swizzle and splat folds are vector-only.
        let vector_size = match types[*ty].inner {
            naga::TypeInner::Vector { size, .. } => Some(size as usize),
            naga::TypeInner::Matrix { .. } => None,
            _ => continue,
        };
        if components.len() < 2 {
            continue;
        }
        // 1. All-zero: recognised, not discounted.
        if counts[ch.index()] <= 1
            && components
                .iter()
                .all(|&c| compose_is_all_zero(c, expressions, &|_| false))
        {
            continue;
        }
        let Some(vector_size) = vector_size.filter(|_| components.len() <= 4) else {
            continue;
        };
        // 3. Splat: slot 0 alone renders.
        if components.len() == vector_size && compose_is_splat(components, expressions, &|_| false)
        {
            if !spelled_flat[ch.index()] {
                for &c in components[1..].iter() {
                    if !cone_has_call_or_image(c, classes) {
                        deltas[c.index()] += 1;
                    }
                }
            }
            continue;
        }
        // 2. Same-base swizzle runs; a constant constructor takes only the whole swizzle.
        let whole_only = flat_composes[ch.index()] != 0;
        let mut i = 0;
        while i < components.len() {
            let Some(base) =
                swizzle_component_base(components[i], expressions, finfo, types, twins)
                    .filter(|_| inlined(components[i], counts))
            else {
                i += 1;
                continue;
            };
            let mut j = i + 1;
            while j < components.len()
                && inlined(components[j], counts)
                && swizzle_component_base(components[j], expressions, finfo, types, twins)
                    == Some(base)
            {
                j += 1;
            }
            if j - i >= 2
                && (!whole_only || j - i == components.len())
                && !cone_has_call_or_image(base, classes)
            {
                deltas[base.index()] += (j - i - 1) as RefCount;
            }
            i = j;
        }
    }

    for (i, d) in deltas.into_iter().enumerate() {
        if d != 0 {
            counts[i] = counts[i].saturating_sub(d);
        }
    }
}
