//! Const-expression hazards: WGSL evaluates every all-constant expression at shader creation,
//! and tint rejects what naga's validator lets through (inf/NaN results, f16 overflow, builtin
//! argument rules: `clamp` bounds, `smoothstep` edges, `ldexp` exponents), so the self-check
//! passes and Chrome fails; a constant `extractBits` / `insertBits` range naga's front end
//! rejects as well. The input dodged the evaluation through a `let`
//! (`let bits = 0x7f800000u; bitcast<f32>(bits)`), which naga's IR erases; binding the offending
//! operand before its consumer (a `let`, or a `var` where naga's pipeline-time evaluation sees
//! through a `let`) restores the runtime evaluation. An all-constant `Binary` / `Math` that
//! `const_fold` left is re-evaluated here and binds only when the evaluation fails, so the fold's
//! gaps (f16, i64, vector and matrix shapes) cost nothing on a benign value.

use super::core::FunctionCtx;
use crate::analysis::ExprClass;
use crate::config::FloatPrecision;
use crate::passes::const_fold::math_domain_error;
use crate::passes::expr_util::int_literal;

/// `Some(opaque)` when `h` renders as one const-expression: literal, `const` and `override` leaves
/// under `@const` operators and builtins, nothing bound to a name. Opaque means nothing here
/// computes its value (a `bitcast`, an `unpack*`, or an `override`, which the host sets and
/// pipeline creation evaluates: `let n = N; if n > 0u { x / n }` must not print `x / N`), so the
/// caller binds on the operator's ability to fail alone. Any other constant tree whose value
/// neither evaluator computes binds nothing, but under a bitcast or an f16 target: tint evaluated
/// what the input spelled, and a pass-made one is the accepted residual, not worth its bytes.
/// Past the depth cap a tree reads opaque, never runtime: a splice manufactures operands of any
/// size, and an unknown operand of a failable operator must bind.
fn const_tree(
    exprs: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
    h: naga::Handle<naga::Expression>,
    depth: usize,
) -> Option<bool> {
    use naga::Expression as E;
    use naga::MathFunction as M;
    if bound(h) {
        return None;
    }
    if depth > 16 {
        return Some(true);
    }
    let class = ExprClass::node(&exprs[h]);
    if class.any(ExprClass::CONST_LEAF) {
        return Some(class.any(ExprClass::OVERRIDE));
    }
    if !class.any(ExprClass::PURE_OP) {
        return None;
    }
    let opaque = match &exprs[h] {
        E::Bitcast { .. } => true,
        E::Math { fun, .. } => matches!(
            fun,
            M::Unpack4x8snorm
                | M::Unpack4x8unorm
                | M::Unpack2x16snorm
                | M::Unpack2x16unorm
                | M::Unpack2x16float
                | M::Unpack4xI8
                | M::Unpack4xU8
        ),
        _ => false,
    };
    let mut acc = Some(opaque);
    crate::ir::visit::visit_expression_children(&exprs[h], |operand| {
        acc = acc.and_then(|seen| Some(seen | const_tree(exprs, bound, operand, depth + 1)?));
    });
    acc
}

/// Whether `h` is an array or a matrix naga's pipeline-time evaluation folds to an
/// override-expression: a constant cone with an `override` leaf, printed inline. naga 31.0.1's
/// `process_overrides` rejects a constant index into one (`array(vec4(1), vec4(k))[0]`:
/// `ExpressionAlreadyInScope`) yet reads one a `var` holds, as every bound one is
/// (`Generator::let_is_transparent`): an access chain rooted at a bound name reads at run time.
/// An input with the shape fails before nagami; forwarding a never-written local builds it.
pub(super) fn override_aggregate(
    module: &naga::Module,
    ctx: &FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
) -> bool {
    let mut root = h;
    while let naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } =
        ctx.exprs[root]
    {
        if ctx.expr_names.contains_key(root) {
            return false;
        }
        root = base;
    }
    !ctx.expr_names.contains_key(root)
        && matches!(
            ctx.ty(h).inner_with(&module.types),
            naga::TypeInner::Array { .. } | naga::TypeInner::Matrix { .. }
        )
        && ctx.classes[h].any(ExprClass::CONST_CONE)
        && ctx.classes[h].any(ExprClass::OVERRIDE_IN_CONE)
}

/// Scalar lanes of a constant tree; `None` once anything is runtime, a
/// `let`-bound subtree included. Bool lanes are kept so the tree still
/// reads as constant.
pub(super) fn const_lanes(
    module: &naga::Module,
    ctx: &FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
) -> Option<Vec<naga::Literal>> {
    lanes_in(module, ctx.exprs, &|h| ctx.expr_names.contains_key(h), h, 0)
}

fn lanes_in(
    module: &naga::Module,
    arena: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
    h: naga::Handle<naga::Expression>,
    depth: usize,
) -> Option<Vec<naga::Literal>> {
    if depth > 16 || bound(h) {
        return None;
    }
    match &arena[h] {
        naga::Expression::Literal(l) => Some(vec![*l]),
        naga::Expression::Constant(c) => lanes_in(
            module,
            &module.global_expressions,
            &|_| false,
            module.constants[*c].init,
            depth + 1,
        ),
        naga::Expression::Compose { components, .. } => {
            let mut out = Vec::new();
            for &c in components {
                out.extend(lanes_in(module, arena, bound, c, depth + 1)?);
            }
            Some(out)
        }
        naga::Expression::Splat { size, value } => {
            Some(lanes_in(module, arena, bound, *value, depth + 1)?.repeat(*size as usize))
        }
        naga::Expression::ZeroValue(ty) => match module.types[*ty].inner {
            naga::TypeInner::Scalar(s) => Some(vec![naga::Literal::zero(s)?]),
            naga::TypeInner::Vector { size, scalar } => {
                Some(vec![naga::Literal::zero(scalar)?; size as usize])
            }
            _ => None,
        },
        _ => None,
    }
}

/// A lane's value as the text prints it, `precision` applied: the rules judge the expression the
/// consumer parses (two `smoothstep` edges rounded together fail only in the output). `None` for
/// bool.
fn lane_f64(l: naga::Literal, precision: &FloatPrecision) -> Option<f64> {
    use naga::Literal as L;
    Some(match l {
        L::F64(v) => super::syntax::round_f64(v, precision.f64),
        L::F32(v) => super::syntax::round_f32(v, precision.f32) as f64,
        L::F16(v) => super::syntax::round_f16(f32::from(v), precision.f16) as f64,
        L::U16(v) => v as f64,
        L::I16(v) => v as f64,
        L::U32(v) => v as f64,
        L::I32(v) => v as f64,
        L::U64(v) => v as f64,
        L::I64(v) => v as f64,
        L::AbstractInt(v) => v as f64,
        // Printed unrounded; none reaches emission (`WidthError::Abstract`).
        L::AbstractFloat(v) => v,
        L::Bool(_) => return None,
    })
}

/// `None` for abstract / bool, which are never bitcast.
fn lane_bytes(l: naga::Literal) -> Option<Vec<u8>> {
    use naga::Literal as L;
    Some(match l {
        L::F64(v) => v.to_le_bytes().to_vec(),
        L::F32(v) => v.to_le_bytes().to_vec(),
        L::F16(v) => v.to_bits().to_le_bytes().to_vec(),
        L::U16(v) => v.to_le_bytes().to_vec(),
        L::I16(v) => v.to_le_bytes().to_vec(),
        L::U32(v) => v.to_le_bytes().to_vec(),
        L::I32(v) => v.to_le_bytes().to_vec(),
        L::U64(v) => v.to_le_bytes().to_vec(),
        L::I64(v) => v.to_le_bytes().to_vec(),
        L::Bool(_) | L::AbstractInt(_) | L::AbstractFloat(_) => return None,
    })
}

/// Any all-ones exponent when the byte image of `lanes` reads as `width`-byte floats, lane and
/// target widths apart (`vec2<f16>` <-> `u32`).
fn bitcast_non_finite(lanes: &[naga::Literal], width: u8) -> bool {
    let mut bytes = Vec::new();
    for &l in lanes {
        match lane_bytes(l) {
            Some(b) => bytes.extend(b),
            None => return false,
        }
    }
    bytes.chunks_exact(width as usize).any(|chunk| match width {
        2 => (u16::from_le_bytes([chunk[0], chunk[1]]) >> 10) & 0x1F == 0x1F,
        4 => (u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) >> 23) & 0xFF == 0xFF,
        8 => (u64::from_le_bytes(chunk.try_into().unwrap_or([0; 8])) >> 52) & 0x7FF == 0x7FF,
        _ => false,
    })
}

fn float_max(width: Option<u8>) -> f64 {
    match width {
        Some(2) => 65504.0,
        Some(4) => f32::MAX as f64,
        _ => f64::MAX,
    }
}

/// The type's least subnormal: a square below it is zero in that type.
fn float_min_positive(width: Option<u8>) -> f64 {
    match width {
        Some(2) => 2f64.powi(-24),
        Some(4) => 2f64.powi(-149),
        _ => f64::from_bits(1),
    }
}

fn result_float_width(
    module: &naga::Module,
    ctx: &FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
) -> Option<u8> {
    match ctx.ty(h).inner_with(&module.types).scalar()? {
        naga::Scalar {
            kind: naga::ScalarKind::Float | naga::ScalarKind::AbstractFloat,
            width,
        } => Some(width),
        _ => None,
    }
}

/// The operand when `e` prints as `Type(<one operand>)` in Dawn's MSL (a conversion or a splat);
/// a named expression prints as its name, ending the chain.
fn msl_type_constructor(
    exprs: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
    e: naga::Handle<naga::Expression>,
) -> Option<naga::Handle<naga::Expression>> {
    if bound(e) {
        return None;
    }
    match exprs[e] {
        naga::Expression::As { expr, .. } | naga::Expression::Splat { value: expr, .. } => {
            Some(expr)
        }
        _ => None,
    }
}

/// The second constructor of a unary operator's `T1(T2(..(x)))` operand, for the caller to bind:
/// in Dawn's MSL `~(uint(int(v)))` or `-(float4(int4(v)))`, Metal's C++ front-end reads the
/// innermost `T(identifier)` as a parameter declaration, making the operand a function type and
/// the operator a cast (`& 3u` becomes an address-of). Bound, it leaves `T1(name)`, which no
/// declarator matches. A multi-operand constructor (`int2(v, v)`) is no parameter list.
pub(super) fn msl_cast_ambiguity_operand(
    ctx: &FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
) -> Option<naga::Handle<naga::Expression>> {
    msl_cast_ambiguity_operand_in(ctx.exprs, &|e| ctx.expr_names.contains_key(e), h)
}

/// [`msl_cast_ambiguity_operand`] over a bare arena, for a `for` header, which renders before
/// any name is bound.
pub(super) fn msl_cast_ambiguity_operand_in(
    exprs: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
    h: naga::Handle<naga::Expression>,
) -> Option<naga::Handle<naga::Expression>> {
    use naga::Expression as E;
    let E::Unary { expr: outer, .. } = exprs[h] else {
        return None;
    };
    let inner = msl_type_constructor(exprs, bound, outer)?;
    let mut leaf = msl_type_constructor(exprs, bound, inner)?;
    while let Some(next) = msl_type_constructor(exprs, bound, leaf) {
        leaf = next;
    }
    let identifier = bound(leaf)
        || match exprs[leaf] {
            E::FunctionArgument(_) => true,
            E::Load { pointer } => {
                matches!(exprs[pointer], E::LocalVariable(_) | E::GlobalVariable(_))
            }
            _ => false,
        };
    identifier.then_some(inner)
}

/// The operand whose inlined text makes `h` fail shader or pipeline creation, for the caller to
/// bind before emitting `h`; an opaque tree binds wherever the operator can fail at all. A value
/// past `const_lanes`' constructors (a conversion, an operator, a builtin) is `const_fold`'s
/// evaluator's, sharing the emitter's memo.
pub(super) fn creation_error_operand(
    module: &naga::Module,
    tables: &crate::passes::const_fold::ConstTables,
    ctx: &mut FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
    precision: &FloatPrecision,
) -> Option<naga::Handle<naga::Expression>> {
    let memo = std::cell::RefCell::new(std::mem::take(&mut ctx.lane_memo));
    let lanes = |e: naga::Handle<naga::Expression>| {
        const_lanes(module, ctx, e).or_else(|| {
            crate::passes::const_fold::const_value_lanes(
                module,
                tables,
                ctx.exprs,
                &mut memo.borrow_mut(),
                e,
            )
        })
    };
    let operand = failing_operand(module, ctx, h, precision, &lanes);
    ctx.lane_memo = memo.into_inner();
    operand
}

fn failing_operand(
    module: &naga::Module,
    ctx: &FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
    precision: &FloatPrecision,
    lanes: &dyn Fn(naga::Handle<naga::Expression>) -> Option<Vec<naga::Literal>>,
) -> Option<naga::Handle<naga::Expression>> {
    use naga::Expression as E;
    let exprs = &ctx.exprs;
    let bound = |e: naga::Handle<naga::Expression>| ctx.expr_names.contains_key(e);
    let tree = |e: naga::Handle<naga::Expression>| const_tree(exprs, &bound, e, 0);
    match &exprs[h] {
        // An indexed override-expression aggregate binds, as a `var`.
        E::AccessIndex { base, .. } if !bound(*base) && override_aggregate(module, ctx, *base) => {
            Some(*base)
        }
        E::Access { base, index }
            if !bound(*base)
                && tree(*index).is_some()
                && override_aggregate(module, ctx, *base) =>
        {
            Some(*base)
        }
        E::As {
            expr,
            target:
                naga::Scalar {
                    kind: naga::ScalarKind::Float,
                    width,
                },
        } if let Some(opaque) = tree(*expr) => {
            let Some(src) = lanes(*expr) else {
                // An unknown value may overflow f16 (`f16(70000i)`), whoever built the tree; an
                // opaque float may overflow a narrower target (f32 spans every integer type).
                let hazard = *width == 2 || opaque && scalar_is_float(module, ctx, *expr);
                return hazard.then_some(*expr);
            };
            let max = float_max(Some(*width));
            let hazard = src
                .iter()
                .any(|&l| lane_f64(l, precision).is_some_and(|v| !v.is_finite() || v.abs() > max));
            hazard.then_some(*expr)
        }
        // A float target only: unknown bits may read as inf / NaN.
        E::Bitcast { expr, .. } if tree(*expr).is_some() => {
            let width = result_float_width(module, ctx, h)?;
            lanes(*expr)
                .is_none_or(|src| bitcast_non_finite(&src, width))
                .then_some(*expr)
        }
        E::Binary { op, left, right } => {
            let width = result_float_width(module, ctx, h);
            let (lo, ro) = (tree(*left), tree(*right));
            // Integer `/` `%` `<<` `>>` fail on the right operand alone, whatever the left: the
            // right binds (binding the left clears nothing), a value out of reach like an opaque
            // tree. Rules needing both operands (MIN / -1, a left shift losing bits) fall through.
            if width.is_none() && divisor_keyed(*op) {
                let bits = scalar_bits(module, ctx, *left);
                let fails = |e: naga::Handle<naga::Expression>| {
                    lanes(e).is_none_or(|r| {
                        r.iter().any(|&l| {
                            int_literal(l).is_some_and(|(y, _, _)| divisor_hazard(*op, y, bits))
                        })
                    })
                };
                if ro.is_some() {
                    if fails(*right) {
                        return Some(*right);
                    }
                } else if !module.overrides.is_empty() {
                    // naga judges each constant lane of a runtime constructor, again after
                    // pipeline-time evaluation (`d % vec2i(d.x, min(k, 0))` divides by zero), and
                    // the lane's binding there is a `var`, read at run time. Without an override
                    // naga's parse folds such a lane through a `let` too, so forwarding keeps it
                    // out instead.
                    let mut lanes = Vec::new();
                    let nested = crate::passes::const_fold::failable_op_role(*op)
                        .is_some_and(|role| role.nested_lanes());
                    crate::passes::expr_util::slot_lanes(exprs, *right, nested, &bound, &mut lanes);
                    if let Some(lane) = lanes.into_iter().find(|&c| tree(c).is_some() && fails(c)) {
                        return Some(lane);
                    }
                }
            }
            let (Some(lo), Some(ro)) = (lo, ro) else {
                return None;
            };
            // For the integer operators a value `const_lanes` cannot compute binds like an opaque
            // one: `-100i << (reverseBits(u32(-100i)) & 31u)` overflows at const-evaluation.
            // Float add / sub / mul keep the residual.
            let hazard = match (lanes(*left), lanes(*right)) {
                (Some(l), Some(r)) => binary_hazard(*op, &l, &r, width, precision),
                _ => {
                    let integer_op = matches!(
                        op,
                        naga::BinaryOperator::Divide
                            | naga::BinaryOperator::Modulo
                            | naga::BinaryOperator::ShiftLeft
                            | naga::BinaryOperator::ShiftRight
                    );
                    (lo || ro || integer_op) && binary_can_fail(*op, width)
                }
            };
            hazard.then_some(*left)
        }
        // A const-expression index past the base's static length fails shader creation. A value
        // in reach was judged before emission (naga's validator, the driver's slot check), so a
        // tree the driver cannot compute (`unpack4xU8(..).w`) arrives here and binds, as under
        // any failable operator; a runtime-sized base bounds only the sign, an override-sized one
        // everything but index 0.
        E::Access { base, index } if tree(*index).is_some() => {
            let bound = crate::passes::expr_util::static_index_bound(
                ctx.ty(*base).inner_with(&module.types),
                module,
            )?
            .with_index(ctx.ty(*index).inner_with(&module.types));
            let hazard = match lanes(*index) {
                Some(l) => l
                    .iter()
                    .any(|lit| crate::passes::expr_util::index_is_static_error(bound.len, lit)),
                None => crate::passes::const_fold::operand_is_static_error(
                    &module.types,
                    &crate::passes::const_fold::constant_literals(module),
                    exprs,
                    crate::passes::const_fold::Role::index(bound),
                    *index,
                ),
            };
            hazard.then_some(*index)
        }
        E::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => {
            let width = result_float_width(module, ctx, h);
            let values = |e: Option<naga::Handle<naga::Expression>>| -> ConstArg {
                let Some(e) = e.filter(|&e| tree(e).is_some()) else {
                    return ConstArg::Runtime;
                };
                let known: Option<Vec<f64>> = lanes(e)
                    .and_then(|ls| ls.into_iter().map(|l| lane_f64(l, precision)).collect());
                known.map_or(ConstArg::Opaque, ConstArg::Known)
            };
            // Argument rules first: they name the operand tint checks, which an all-constant
            // call must bind (`extractBits(a,40,1)` stays rejected).
            let scalar_width = ctx
                .ty(h)
                .inner_with(&module.types)
                .scalar()
                .map(|s| s.width);
            if let Some(operand) =
                argument_rule_hazard(*fun, *arg, *arg1, *arg2, *arg3, scalar_width, &values)
            {
                return Some(operand);
            }
            let args: Vec<_> = [Some(*arg), *arg1, *arg2, *arg3]
                .into_iter()
                .flatten()
                .collect();
            // Any runtime argument makes the call runtime.
            args.iter()
                .try_fold(false, |acc, &a| Some(acc | tree(a)?))?;
            let mut known = Vec::with_capacity(args.len());
            let mut unknown = false;
            for &a in &args {
                match values(Some(a)) {
                    ConstArg::Known(v) => known.push(v),
                    // A constant `const_lanes` cannot compute (a bitcast, an unpack, a `dot` or
                    // `length`) binds wherever the builtin can fail at all:
                    // `inverseSqrt(dot(vec2f(1), vec2f(0)))` is `inf` at const-evaluation.
                    ConstArg::Opaque => unknown = true,
                    ConstArg::Runtime => return None,
                }
            }
            let hazard = if unknown {
                math_can_fail(*fun)
            } else {
                math_hazard(*fun, &known, width)
            };
            hazard.then_some(*arg)
        }
        _ => None,
    }
}

/// A float scalar or vector, abstract included.
fn scalar_is_float(
    module: &naga::Module,
    ctx: &FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
) -> bool {
    matches!(
        ctx.ty(h).inner_with(&module.types).scalar(),
        Some(naga::Scalar {
            kind: naga::ScalarKind::Float | naga::ScalarKind::AbstractFloat,
            ..
        })
    )
}

/// A builtin operand as tint's argument rules see it.
enum ConstArg {
    /// Not a const-expression: no rule reads it.
    Runtime,
    /// A const-expression tint evaluates and nagami cannot: it binds in any
    /// position a rule would read.
    Opaque,
    Known(Vec<f64>),
}

/// The per-argument rules, enforced even beside a runtime value: bit ranges (a constant past 32
/// bits binds, and a constant pair summing past 32, which tint rejects; naga rejects the pair
/// against the operand's own width, so past 16 on its `i16` / `u16`), and tint's `clamp` bounds,
/// `smoothstep` edges and `ldexp` exponents by float width. `width` is the result scalar's, in
/// bytes. The operand to bind: an offending known value, or an opaque one where the rule would
/// read it.
fn argument_rule_hazard(
    fun: naga::MathFunction,
    arg: naga::Handle<naga::Expression>,
    arg1: Option<naga::Handle<naga::Expression>>,
    arg2: Option<naga::Handle<naga::Expression>>,
    arg3: Option<naga::Handle<naga::Expression>>,
    width: Option<u8>,
    values: &dyn Fn(Option<naga::Handle<naga::Expression>>) -> ConstArg,
) -> Option<naga::Handle<naga::Expression>> {
    use naga::MathFunction as M;
    match fun {
        M::ExtractBits | M::InsertBits => {
            let (offset, count) = if fun == M::ExtractBits {
                (arg1, arg2)
            } else {
                (arg2, arg3)
            };
            let (o, c) = (values(offset), values(count));
            let over = |v: &ConstArg| match v {
                ConstArg::Runtime => false,
                ConstArg::Opaque => true,
                ConstArg::Known(v) => v.iter().any(|&x| x > 32.0),
            };
            if over(&o) {
                return offset;
            }
            if over(&c) {
                return count;
            }
            let bits = if width == Some(2) { 16.0 } else { 32.0 };
            match (o, c) {
                (ConstArg::Known(o), ConstArg::Known(c))
                    if o.iter().zip(&c).any(|(a, b)| a + b > bits) =>
                {
                    offset
                }
                _ => None,
            }
        }
        M::Clamp => edge_rule(arg1?, arg2?, values, |lo, hi| lo > hi),
        // tint evaluates `smoothstep(low, high, high)` once both edges are
        // const: equal edges fail, and so does `high - low` leaving the
        // type's range (`smoothstep(-3e38, 3e38, x)`).
        M::SmoothStep => {
            let max = float_max(width);
            edge_rule(arg, arg1?, values, |lo, hi| {
                lo == hi || !(hi - lo).is_finite() || (hi - lo).abs() > max
            })
        }
        M::Ldexp => {
            let limit = match width {
                Some(2) => 16.0,
                Some(4) => 128.0,
                _ => 1024.0,
            };
            match values(arg1) {
                ConstArg::Runtime => None,
                ConstArg::Opaque => arg1,
                ConstArg::Known(e) => e.iter().any(|&e| e > limit).then_some(arg1?),
            }
        }
        _ => None,
    }
}

/// A rule over two edges that tint checks only when both are const: an
/// opaque edge binds, a known pair binds the low edge on `violates`.
fn edge_rule(
    lo: naga::Handle<naga::Expression>,
    hi: naga::Handle<naga::Expression>,
    values: &dyn Fn(Option<naga::Handle<naga::Expression>>) -> ConstArg,
    violates: impl Fn(f64, f64) -> bool,
) -> Option<naga::Handle<naga::Expression>> {
    match (values(Some(lo)), values(Some(hi))) {
        (ConstArg::Runtime, _) | (_, ConstArg::Runtime) => None,
        (ConstArg::Opaque, _) => Some(lo),
        (_, ConstArg::Opaque) => Some(hi),
        (ConstArg::Known(l), ConstArg::Known(h)) => l
            .iter()
            .zip(&h)
            .any(|(&a, &b)| violates(a, b))
            .then_some(lo),
    }
}

fn is_float_lane(l: naga::Literal) -> bool {
    matches!(
        l,
        naga::Literal::F16(_)
            | naga::Literal::F32(_)
            | naga::Literal::F64(_)
            | naga::Literal::AbstractFloat(_)
    )
}

/// Lane pairs, a scalar broadcast; `None` when the shapes do not line up (matrix operands).
fn pair_lanes(
    l: &[naga::Literal],
    r: &[naga::Literal],
) -> Option<Vec<(naga::Literal, naga::Literal)>> {
    if l.len() == r.len() {
        Some(l.iter().copied().zip(r.iter().copied()).collect())
    } else if l.len() == 1 {
        Some(r.iter().map(|&b| (l[0], b)).collect())
    } else if r.len() == 1 {
        Some(l.iter().map(|&a| (a, r[0])).collect())
    } else {
        None
    }
}

/// Every lane within `max^(1/4)`, so a product of up to four (matrix product, determinant) stays
/// finite.
fn moderate(lanes: &[naga::Literal], max: f64, precision: &FloatPrecision) -> bool {
    let bound = max.powf(0.25);
    lanes
        .iter()
        .all(|&l| lane_f64(l, precision).is_none_or(|v| v.is_finite() && v.abs() <= bound))
}

/// Operators [`binary_hazard`] can ever reject, for an operand out of reach: division and shifts
/// at any width, add / sub / mul where a float result can leave the finite range.
fn binary_can_fail(op: naga::BinaryOperator, width: Option<u8>) -> bool {
    use naga::BinaryOperator as B;
    match op {
        B::Divide | B::Modulo | B::ShiftLeft | B::ShiftRight => true,
        B::Add | B::Subtract | B::Multiply => width.is_some(),
        _ => false,
    }
}

/// Float results outside the finite range, integer division by zero or MIN
/// / -1, shifts by the width or more, left shifts losing bits or the sign;
/// wrapping add/sub/mul and comparisons never fail.
fn binary_hazard(
    op: naga::BinaryOperator,
    l: &[naga::Literal],
    r: &[naga::Literal],
    width: Option<u8>,
    precision: &FloatPrecision,
) -> bool {
    use naga::BinaryOperator as B;
    let max = float_max(width);
    let Some(pairs) = pair_lanes(l, r) else {
        return matches!(op, B::Multiply | B::Add | B::Subtract)
            && !(moderate(l, max, precision) && moderate(r, max, precision));
    };
    pairs.into_iter().any(|(a, b)| {
        if is_float_lane(a) || is_float_lane(b) {
            let (Some(x), Some(y)) = (lane_f64(a, precision), lane_f64(b, precision)) else {
                return false;
            };
            let res = match op {
                B::Add => x + y,
                B::Subtract => x - y,
                B::Multiply => x * y,
                B::Divide => x / y,
                // Const `%` is exact `fmod`, the GPU's f32 `x - y * trunc(x / y)` a whole divisor
                // off where the rounded quotient crosses an integer (`0x1p25 % 3`: 2 vs 0), and
                // the input's slot was runtime (naga folds a const pair first), so the pair
                // always binds. `/` is correctly rounded either way.
                B::Modulo => return true,
                _ => return false,
            };
            return !res.is_finite() || res.abs() > max;
        }
        let (Some((x, bits, signed)), Some((y, _, _))) = (int_literal(a), int_literal(b)) else {
            return false;
        };
        if divisor_hazard(op, y, bits) {
            return true;
        }
        let min = -(1i128 << (bits - 1));
        match op {
            B::Divide | B::Modulo => signed && y == -1 && x == min,
            B::ShiftLeft => {
                let shifted = x << y;
                if signed {
                    shifted < min || shifted > -min - 1
                } else {
                    shifted >> bits != 0
                }
            }
            _ => false,
        }
    })
}

/// The operators with a rule on the right operand alone.
fn divisor_keyed(op: naga::BinaryOperator) -> bool {
    use naga::BinaryOperator as B;
    matches!(op, B::Divide | B::Modulo | B::ShiftLeft | B::ShiftRight)
}

/// The right-operand rule of the [`divisor_keyed`] operators: a zero divisor,
/// a shift amount at the shifted operand's bit width or beyond.
fn divisor_hazard(op: naga::BinaryOperator, y: i128, bits: u32) -> bool {
    use naga::BinaryOperator as B;
    match op {
        B::Divide | B::Modulo => y == 0,
        B::ShiftLeft | B::ShiftRight => y < 0 || y >= i128::from(bits),
        _ => false,
    }
}

/// Bit width of `h`'s scalar; 32, WGSL's default, for anything without one.
fn scalar_bits(
    module: &naga::Module,
    ctx: &FunctionCtx<'_, '_>,
    h: naga::Handle<naga::Expression>,
) -> u32 {
    ctx.ty(h)
        .inner_with(&module.types)
        .scalar()
        .map_or(32, |s| u32::from(s.width) * 8)
}

/// Builtins with a [`math_hazard`] arm, for arguments whose value is out of
/// reach; the two lists must move together.
fn math_can_fail(fun: naga::MathFunction) -> bool {
    use naga::MathFunction as M;
    matches!(
        fun,
        M::Sqrt
            | M::InverseSqrt
            | M::Log
            | M::Log2
            | M::Acos
            | M::Asin
            | M::Acosh
            | M::Atanh
            | M::Exp
            | M::Exp2
            | M::Sinh
            | M::Cosh
            | M::Ldexp
            | M::Pow
            | M::Atan2
            | M::Normalize
            | M::Refract
            | M::Dot
            | M::Cross
            | M::Length
            | M::Distance
            | M::Fma
            | M::Outer
            | M::Reflect
            | M::Degrees
            | M::Radians
            | M::Determinant
            | M::Mix
            | M::FaceForward
            | M::QuantizeToF16
            | M::Pack2x16float
            | M::Unpack2x16float
            | M::SmoothStep
    )
}

/// Domain errors (the scalar ones from the folder's list, `math_domain_error`, so what it
/// declines binds here; `normalize(vec(0))` and the aggregate rules are this guard's own),
/// result overflow, packing / quantizing range; functions absent here are total on finite
/// input.
fn math_hazard(fun: naga::MathFunction, args: &[Vec<f64>], width: Option<u8>) -> bool {
    use naga::MathFunction as M;
    let max = float_max(width);
    let a = |i: usize| args.get(i).map(Vec::as_slice).unwrap_or(&[]);
    let any = |v: &[f64], f: &dyn Fn(f64) -> bool| v.iter().any(|&x| f(x));
    let bound = max.powf(0.25);
    let big = |v: &[f64]| any(v, &|x| !x.is_finite() || x.abs() > bound);
    match fun {
        M::Sqrt | M::InverseSqrt | M::Log | M::Log2 | M::Acos | M::Asin | M::Acosh | M::Atanh => {
            any(a(0), &|x| math_domain_error(fun, x, None))
        }
        M::Exp => any(a(0), &|x| x.exp() > max),
        M::Exp2 => any(a(0), &|x| x.exp2() > max),
        M::Sinh | M::Cosh => any(a(0), &|x| x.cosh() > max),
        // `argument_rule_hazard` bounds e2 alone; the RESULT overflows well
        // inside it (`ldexp(1f, 128)`).
        M::Ldexp => a(0).iter().zip(a(1).iter().cycle()).any(|(&m, &e)| {
            let r = m * e.exp2();
            !r.is_finite() || r.abs() > max
        }),
        M::Pow => a(0).iter().zip(a(1).iter().cycle()).any(|(&b, &e)| {
            let r = b.powf(e);
            math_domain_error(fun, b, Some(e)) || !r.is_finite() || r.abs() > max
        }),
        M::Atan2 => a(0)
            .iter()
            .zip(a(1))
            .any(|(&y, &x)| math_domain_error(fun, y, Some(x))),
        // The length divides: it is zero where no lane's square survives the type (tint squares
        // each lane in it: f16 lanes all below 2^-12 give 0), and it fails past the type's range
        // (`normalize(vec2h(300))`).
        M::Normalize => {
            let min = float_min_positive(width);
            let squared: f64 = a(0).iter().map(|&x| x * x).sum();
            a(0).iter().all(|&x| x * x < min) || !squared.is_finite() || squared > max
        }
        // The edges' own rule is `argument_rule_hazard`'s; all three const,
        // tint also divides `x - low` by `high - low` (`3e38 / 1e-38`).
        M::SmoothStep => a(0)
            .iter()
            .zip(a(1).iter().cycle())
            .zip(a(2).iter().cycle())
            .any(|((&lo, &hi), &x)| {
                let t = (x - lo) / (hi - lo);
                [x - lo, t].iter().any(|v| !v.is_finite() || v.abs() > max)
            }),
        M::Refract => true,
        // tint expands a 4x4 determinant into 24 products of four lanes and
        // sums them: the lane bound keeps each product finite, not the sum.
        M::Determinant if a(0).len() == 16 => {
            let bound = (max / 24.0).powf(0.25);
            any(a(0), &|x| !x.is_finite() || x.abs() > bound)
        }
        M::Dot
        | M::Cross
        | M::Length
        | M::Distance
        | M::Fma
        | M::Outer
        | M::Reflect
        | M::Degrees
        | M::Radians
        | M::Determinant
        | M::Mix
        | M::FaceForward => args.iter().any(|v| big(v)),
        M::QuantizeToF16 | M::Pack2x16float => {
            any(a(0), &|x| !x.is_finite() || x.abs() > float_max(Some(2)))
        }
        M::Unpack2x16float => any(a(0), &|x| {
            let bits = x as u32;
            [bits & 0xFFFF, bits >> 16]
                .iter()
                .any(|h| (h >> 10) & 0x1F == 0x1F)
        }),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    fn prec() -> FloatPrecision {
        FloatPrecision::default()
    }
    fn bh(
        op: naga::BinaryOperator,
        l: &[naga::Literal],
        r: &[naga::Literal],
        width: Option<u8>,
    ) -> bool {
        binary_hazard(op, l, r, width, &prec())
    }

    use super::*;
    use naga::BinaryOperator as B;
    use naga::Literal as L;

    #[test]
    fn bitcast_lanes_detect_inf_and_nan_across_widths() {
        assert!(bitcast_non_finite(&[L::U32(0x7f80_0000)], 4));
        assert!(bitcast_non_finite(&[L::I32(0x7fc0_0000)], 4));
        assert!(!bitcast_non_finite(&[L::U32(0x3f80_0000)], 4));
        // Two f16 halves packed in one u32: the high half is inf.
        assert!(bitcast_non_finite(&[L::U32(0x7c00_3c00)], 2));
        assert!(!bitcast_non_finite(&[L::U32(0x3c00_3c00)], 2));
        // vec2<u32> -> vec2<f32>: only the second lane is NaN.
        assert!(bitcast_non_finite(&[L::U32(1), L::U32(0xffc0_0000)], 4));
    }

    #[test]
    fn integer_binary_rules_are_exact() {
        assert!(bh(B::Divide, &[L::U32(5)], &[L::U32(0)], None));
        assert!(bh(B::Divide, &[L::I32(i32::MIN)], &[L::I32(-1)], None));
        assert!(!bh(B::Divide, &[L::I32(i32::MIN)], &[L::I32(1)], None));
        assert!(bh(B::ShiftLeft, &[L::U32(1)], &[L::U32(32)], None));
        assert!(bh(B::ShiftLeft, &[L::U32(0xF000_0000)], &[L::U32(4)], None));
        assert!(!bh(
            B::ShiftLeft,
            &[L::U32(0x0F00_0000)],
            &[L::U32(4)],
            None
        ));
        assert!(bh(B::ShiftLeft, &[L::I32(1)], &[L::U32(31)], None));
        assert!(!bh(B::ShiftLeft, &[L::I32(-1)], &[L::U32(31)], None));
        assert!(!bh(B::ShiftRight, &[L::U32(u32::MAX)], &[L::U32(31)], None));
        // Wrapping arithmetic is never a creation error.
        assert!(!bh(B::Multiply, &[L::I32(i32::MAX)], &[L::I32(2)], None));
        // i64 is exact past f64's 53 bits.
        assert!(!bh(
            B::ShiftLeft,
            &[L::I64(1 << 52 | 1)],
            &[L::U32(10)],
            None
        ));
        assert!(bh(B::ShiftLeft, &[L::U64(1 << 63 | 1)], &[L::U32(1)], None));
    }

    #[test]
    fn float_binary_rules_track_the_result_width() {
        assert!(bh(B::Multiply, &[L::F32(1e38)], &[L::F32(10.0)], Some(4)));
        assert!(!bh(B::Multiply, &[L::F32(1e37)], &[L::F32(10.0)], Some(4)));
        assert!(bh(B::Divide, &[L::F32(1.0)], &[L::F32(0.0)], Some(4)));
        // Broadcast scalar against a vector's lanes; f16 range applies.
        assert!(bh(
            B::Multiply,
            &[L::F32(1000.0), L::F32(1.0)],
            &[L::F32(100.0)],
            Some(2)
        ));
        assert!(!bh(
            B::Multiply,
            &[L::F32(2.0), L::F32(3.0)],
            &[L::F32(4.0)],
            Some(2)
        ));
    }

    #[test]
    fn interpolation_builtins_can_overflow() {
        use naga::MathFunction as M;
        // tint rejects `mix(3e38, -3e38, 2.0)` and a `faceForward` whose dot product leaves f32.
        assert!(math_hazard(
            M::Mix,
            &[vec![3e38], vec![-3e38], vec![2.0]],
            Some(4)
        ));
        assert!(!math_hazard(
            M::Mix,
            &[vec![1.0], vec![2.0], vec![0.5]],
            Some(4)
        ));
        assert!(math_hazard(
            M::FaceForward,
            &[vec![1e38, 1e38], vec![1e38, 1e38], vec![1e38, 1e38]],
            Some(4)
        ));
        assert!(math_can_fail(M::Mix) && math_can_fail(M::FaceForward));
        assert!(!math_can_fail(M::Step));
    }

    #[test]
    fn normalize_fails_where_no_lane_square_survives_the_type() {
        use naga::MathFunction as M;
        let nz = |lanes: &[f64], width| math_hazard(M::Normalize, &[lanes.to_vec()], Some(width));
        assert!(nz(&[0.0, 0.0], 4));
        assert!(
            nz(&[1e-4, 1e-4, 1e-4], 2),
            "every f16 square is below 2^-24"
        );
        assert!(!nz(&[3e-4, 0.0], 2), "one f16 square survives");
        assert!(!nz(&[1e-4, 1e-4, 1e-4], 4));
        assert!(nz(&[1e-38, 1e-38], 4), "every f32 square is below 2^-149");
    }

    /// A 3x3 determinant sums six products of three lanes, which the lane bound covers.
    #[test]
    fn a_4x4_determinant_bounds_its_sum() {
        use naga::MathFunction as M;
        let det =
            |lane: f64, n: usize, width| math_hazard(M::Determinant, &[vec![lane; n]], Some(width));
        assert!(det(3e9, 16, 4) && det(8.0, 16, 2));
        assert!(!det(1e9, 16, 4) && !det(7.0, 16, 2));
        assert!(!det(3e9, 9, 4) && !det(8.0, 9, 2));
    }
}
