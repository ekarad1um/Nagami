//! Classifiers for [`naga::Expression`] and [`naga::Statement`] shapes and literal values,
//! shared by the passes and the generator; the walks over them live in `crate::ir`. The shape
//! classifiers match exhaustively (here or through `ExprClass::node`), so a variant naga adds
//! fails the build instead of drifting through a consumer's private deny-list.

use crate::analysis::ExprClass;
use crate::ir::visit::{
    all_functions, any_statement, for_each_statement, visit_expression_children,
    visit_statement_operands,
};

/// No entry points: the host that splices the fragment may reference any declaration, so
/// compaction keeps them all (`KeepUnused::Yes`) and only lexical and function-local rewrites
/// apply.
pub(crate) fn is_library_module(module: &naga::Module) -> bool {
    module.entry_points.is_empty()
}

/// What tint's uniformity analysis constrains ([`ExprClass::CONVERGENT`]).
pub(crate) fn is_uniformity_constrained_expr(expr: &naga::Expression) -> bool {
    ExprClass::node(expr).any(ExprClass::CONVERGENT)
}

/// [`ExprClass::EXPENSIVE`]; calls and atomics are statements, never here.
pub(crate) fn is_expensive_expr(expr: &naga::Expression) -> bool {
    ExprClass::node(expr).any(ExprClass::EXPENSIVE)
}

/// The module holds something tint's uniformity analysis can reject (a barrier, a
/// workgroup-uniform load, a subgroup operation, an [`is_uniformity_constrained_expr`]).
pub(crate) fn module_has_uniformity_constraint(module: &naga::Module) -> bool {
    all_functions(module).any(|f| {
        f.expressions
            .iter()
            .any(|(_, e)| is_uniformity_constrained_expr(e))
            || any_statement(&f.body, &mut |s| {
                matches!(
                    s,
                    naga::Statement::ControlBarrier(_)
                        | naga::Statement::MemoryBarrier(_)
                        | naga::Statement::WorkGroupUniformLoad { .. }
                        | naga::Statement::SubgroupBallot { .. }
                        | naga::Statement::SubgroupGather { .. }
                        | naga::Statement::SubgroupCollectiveOperation { .. }
                )
            })
    })
}

// MARK: Expression classifiers

/// Whether `expression` must sit inside an `Emit` range: declarations and statement results
/// are produced without one, every computation is not.
pub fn expression_needs_emit(expression: &naga::Expression) -> bool {
    !ExprClass::node(expression).any(ExprClass::PRE_EMIT)
}

/// Whether `expression` cannot be cloned into a caller: a local names a function-scoped slot,
/// and a statement result, cursor or lane read exists only where it stands. A global remaps
/// 1-to-1 and an argument is substituted from the call site.
pub fn is_disallowed_inline_expression(expression: &naga::Expression) -> bool {
    ExprClass::node(expression).any(ExprClass::NOT_RELOCATABLE | ExprClass::LOCAL_REF)
}

/// The operand of `expression` evaluated CONDITIONALLY: the right side of `&&` / `||`. A
/// relocation that needs its landing site evaluated exactly once per evaluation of the parent
/// must refuse it; `select` and every other operator evaluate all operands.
pub fn short_circuit_rhs(expression: &naga::Expression) -> Option<naga::Handle<naga::Expression>> {
    match expression {
        naga::Expression::Binary {
            op: naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::LogicalOr,
            right,
            ..
        } => Some(*right),
        _ => None,
    }
}

/// The result expression `stmt` defines, if any: it has no text of its own and can only be
/// referenced by name AFTER its statement.
pub fn statement_result(stmt: &naga::Statement) -> Option<naga::Handle<naga::Expression>> {
    use naga::Statement as S;
    match stmt {
        S::Call { result, .. } | S::Atomic { result, .. } => *result,
        S::WorkGroupUniformLoad { result, .. }
        | S::SubgroupBallot { result, .. }
        | S::SubgroupGather { result, .. }
        | S::SubgroupCollectiveOperation { result, .. }
        | S::SubgroupBallotFindBit { result, .. } => Some(*result),
        S::RayQuery {
            fun: naga::RayQueryFunction::Proceed { result },
            ..
        } => Some(*result),
        S::RayQuery { .. }
        | S::RayPipelineFunction(_)
        | S::HitObject { .. }
        | S::DebugPrintf { .. }
        | S::Emit(_)
        | S::Block(_)
        | S::If { .. }
        | S::Switch { .. }
        | S::Loop { .. }
        | S::Break
        | S::Continue
        | S::Return { .. }
        | S::Kill
        | S::ControlBarrier(_)
        | S::MemoryBarrier(_)
        | S::Store { .. }
        | S::ImageStore { .. }
        | S::ImageAtomic { .. }
        | S::CooperativeStore { .. } => None,
    }
}

// MARK: Literal predicates

/// Convert an `F64` / `U64` / `I64` literal to an `f32` / `f16` / `i32` / `u32` / `bool`
/// `target`, `None` for any other pair. naga's front-end refuses to fold these (non-standard
/// WGSL), so the `As` survives and an emitted `f32(<F64 literal>)` fails the re-parse. Semantics
/// as `naga::proc::ConstantEvaluator::cast`: a float rounds to nearest (a non-finite result
/// declines) or clamps into an integer, an integer wraps (`i64(-1) -> u32` is `4294967295u`),
/// and `-> bool` is `v != 0`.
pub(crate) fn cast_width8_to(src: naga::Literal, target: naga::Scalar) -> Option<naga::Literal> {
    use naga::Literal as L;
    use naga::ScalarKind as K;
    if let L::F64(v) = src {
        return match (target.kind, target.width) {
            (K::Float, 4) => {
                let r = v as f32;
                r.is_finite().then_some(L::F32(r))
            }
            (K::Float, 2) => {
                let r = half::f16::from_f64(v);
                r.is_finite().then_some(L::F16(r))
            }
            (K::Sint, 4) => Some(L::I32(v.clamp(i32::MIN as f64, i32::MAX as f64) as i32)),
            (K::Uint, 4) => Some(L::U32(v.clamp(u32::MIN as f64, u32::MAX as f64) as u32)),
            (K::Bool, _) => Some(L::Bool(v != 0.0)),
            _ => None,
        };
    }
    let v: i128 = match src {
        L::U64(v) => v as i128,
        L::I64(v) => v as i128,
        _ => return None,
    };
    match (target.kind, target.width) {
        (K::Float, 4) => Some(L::F32(v as f32)),
        (K::Float, 2) => narrow_to_f16(v as f32),
        (K::Sint, 4) => Some(L::I32(v as i32)),
        (K::Uint, 4) => Some(L::U32(v as u32)),
        (K::Bool, _) => Some(L::Bool(v != 0)),
        _ => None,
    }
}

pub(crate) fn is_bool_true(
    arena: &naga::Arena<naga::Expression>,
    h: naga::Handle<naga::Expression>,
) -> bool {
    matches!(
        arena[h],
        naga::Expression::Literal(naga::Literal::Bool(true))
    )
}

pub(crate) fn is_bool_false(
    arena: &naga::Arena<naga::Expression>,
    h: naga::Handle<naga::Expression>,
) -> bool {
    matches!(
        arena[h],
        naga::Expression::Literal(naga::Literal::Bool(false))
    )
}

pub(crate) fn const_expression_leaf(expr: &naga::Expression) -> Option<bool> {
    ExprClass::node(expr).const_leaf()
}

/// Per handle, whether the cone reads as a WGSL const-expression, in one forward pass: a leaf
/// by [`const_expression_leaf`], a node by every child, either overridden by `leaf` (a read a
/// pending rewrite turns const, a forward's target), which sees the entries already filled.
pub(crate) fn const_cones(
    arena: &naga::Arena<naga::Expression>,
    mut leaf: impl FnMut(naga::Handle<naga::Expression>, &naga::Expression, &[bool]) -> Option<bool>,
) -> Vec<bool> {
    let mut is_const = vec![false; arena.len()];
    for (handle, expr) in arena.iter() {
        is_const[handle.index()] =
            match leaf(handle, expr, &is_const).or_else(|| const_expression_leaf(expr)) {
                Some(known) => known,
                None => {
                    let mut all = true;
                    visit_expression_children(expr, |child| all &= is_const[child.index()]);
                    all
                }
            };
    }
    is_const
}

/// A `ZeroValue` of `ty` is a FLOAT zero, the only kind `-x` / `x * y` / `x / y` can re-sign:
/// an integer `vec4i()` answers false, or the untyped sign-sensitive guards decline integer
/// slots. A type that is no numeric scalar / vector / matrix cannot be such an operand, so it
/// answers true at no cost.
pub(crate) fn zero_value_is_float(
    types: &naga::UniqueArena<naga::Type>,
    ty: naga::Handle<naga::Type>,
) -> bool {
    match types[ty].inner {
        naga::TypeInner::Scalar(scalar) | naga::TypeInner::Vector { scalar, .. } => matches!(
            scalar.kind,
            naga::ScalarKind::Float | naga::ScalarKind::AbstractFloat
        ),
        naga::TypeInner::Matrix { .. } => true,
        _ => true,
    }
}

/// The zero a literal is, if any: the one table every zero predicate reads, each keeping its
/// own answer for the sign and for `bool`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Zero {
    /// A float `+0.0`, bit for bit.
    Positive,
    /// A float `-0.0`.
    Negative,
    /// An integer `0` of any width, abstract included.
    Integer,
    False,
}

/// Not inlined: every reader would carry the match.
#[inline(never)]
pub(crate) fn zero_of(lit: &naga::Literal) -> Option<Zero> {
    use naga::Literal as L;
    let float = |zero: bool, negative: bool| {
        zero.then_some(if negative {
            Zero::Negative
        } else {
            Zero::Positive
        })
    };
    match *lit {
        L::F32(v) => float(v == 0.0, v.is_sign_negative()),
        L::F64(v) | L::AbstractFloat(v) => float(v == 0.0, v.is_sign_negative()),
        L::F16(v) => float(v.to_bits() & 0x7FFF == 0, v.to_bits() == 0x8000),
        L::I16(0) | L::U16(0) | L::I32(0) | L::U32(0) | L::I64(0) | L::U64(0) => {
            Some(Zero::Integer)
        }
        L::AbstractInt(0) => Some(Zero::Integer),
        L::Bool(false) => Some(Zero::False),
        _ => None,
    }
}

/// A float zero of either sign: an enclosing `-x` / `x * y` / `x / y` may re-sign either.
pub(crate) fn is_float_zero_literal(lit: &naga::Literal) -> bool {
    matches!(zero_of(lit), Some(Zero::Positive | Zero::Negative))
}

/// The value a declaration without an initializer holds, bit for bit: `-0.0` is not.
pub(crate) fn is_zero_literal(lit: &naga::Literal) -> bool {
    matches!(
        zero_of(lit),
        Some(Zero::Positive | Zero::Integer | Zero::False)
    )
}

pub(crate) fn is_float_literal(lit: &naga::Literal) -> bool {
    matches!(
        *lit,
        naga::Literal::F32(_)
            | naga::Literal::F64(_)
            | naga::Literal::AbstractFloat(_)
            | naga::Literal::F16(_)
    )
}

/// A literal `-0.0` of any float width. WGSL leaves a zero's sign to the implementation, and
/// Dawn on Metal flushes a LITERAL `-0.0` to `+0.0` while keeping the sign of a runtime
/// negation: the asymmetry every `-0.0` guard in the passes exists to respect.
pub(crate) fn is_negative_zero_literal(lit: &naga::Literal) -> bool {
    zero_of(lit) == Some(Zero::Negative)
}

/// `h` may carry a `-0.0` only a const-evaluator sees, which substituted for a runtime read
/// flips the sign the input shipped: a `-0.0` literal, a splat / compose of one, or a
/// `Constant` / `Override` (unresolved from a function arena; an override has no fixed value).
pub fn has_negative_zero_leaf(
    arena: &naga::Arena<naga::Expression>,
    h: naga::Handle<naga::Expression>,
) -> bool {
    has_negative_zero_leaf_through(arena, h, &|h| h)
}

/// [`has_negative_zero_leaf`] over the arena as a pending rewrite will leave it, every handle
/// read through `resolve` (an earlier splice's replacement, a forward).
pub(crate) fn has_negative_zero_leaf_through(
    arena: &naga::Arena<naga::Expression>,
    h: naga::Handle<naga::Expression>,
    resolve: &dyn Fn(naga::Handle<naga::Expression>) -> naga::Handle<naga::Expression>,
) -> bool {
    match &arena[resolve(h)] {
        naga::Expression::Literal(lit) => is_negative_zero_literal(lit),
        naga::Expression::Constant(_) | naga::Expression::Override(_) => true,
        naga::Expression::Splat { value, .. } => {
            has_negative_zero_leaf_through(arena, *value, resolve)
        }
        naga::Expression::Compose { components, .. } => components
            .iter()
            .any(|&c| has_negative_zero_leaf_through(arena, c, resolve)),
        _ => false,
    }
}

/// [`ExprClass::SIGN_SENSITIVE_OP`], the operators whose value depends on being a
/// const-expression: float `-x`, `x * y`, `x / y`, whose zero takes its sign from the operands
/// (Dawn on Metal flushes a const `-0.0`); float `x % y`, exact `fmod` when const but
/// `x - y * trunc(x / y)` at run time; and `dot`, whose const sum naga's evaluator starts from
/// `+0` (a sum of `-0` products reads `+0` in wgpu and Firefox, `-0` at run time and in tint).
/// `+` / `-` give a zero one sign either way. Rooted at the OPERATOR, const only once every
/// operand is, so a guard walking down from it sees a zero in the SIBLING of the operand that
/// crosses. Untyped: an integer slot carries no float leaf, so [`float_leaf_bits`] leaves it
/// inert (a `Constant` / `Override` costs a decline, never a miscompile).
pub(crate) fn is_sign_sensitive_op(expr: &naga::Expression) -> bool {
    ExprClass::node(expr).any(ExprClass::SIGN_SENSITIVE_OP)
}

/// Leaf classes a [`float_leaf_bits`] cone can carry.
pub(crate) const LEAF_FLOAT_ZERO: u8 = 1;
pub(crate) const LEAF_FLOAT: u8 = 2;

/// The leaves an [`is_sign_sensitive_op`] slot must reach for its const-ness to change its
/// value: a zero of either sign for `-x` / `x * y` / `x / y`, any float for `x % y`.
pub(crate) fn sensitive_leaves(expr: &naga::Expression) -> u8 {
    match expr {
        naga::Expression::Binary {
            op: naga::BinaryOperator::Modulo,
            ..
        } => LEAF_FLOAT,
        _ => LEAF_FLOAT_ZERO,
    }
}

/// Whether an [`is_sign_sensitive_op`] `op` whose cone has just turned const reads differently,
/// from the cone's [`float_leaf_bits`] `leaves` and, where they do not decide, `cone`: the cone
/// evaluated as the rewrite leaves it, to "holds a `-0.0` lane" (`None`: beyond the evaluator).
/// A [`sensitive_leaves`] hit decides, an integer cone has no zero sign to lose, and a float
/// cone is evaluated, since a zero leaf is not the only source of `-0.0` (`-(p - 1.0)` with
/// `p = 1.0`); beyond the evaluator it changes, as tint evaluates what this one cannot.
pub(crate) fn const_sign_changes(
    op: &naga::Expression,
    leaves: u8,
    cone: impl FnOnce() -> Option<bool>,
) -> bool {
    if leaves & sensitive_leaves(op) != 0 {
        true
    } else if leaves & LEAF_FLOAT == 0 {
        false
    } else {
        cone().unwrap_or(true)
    }
}

/// The leaf bits of `expr`, none for a non-leaf, so a cone's bits are the OR over its nodes. A
/// float `ZeroValue` is a zero and a `Constant` / `Override` hides its value, so both carry both
/// bits. A conversion, `bitcast` or unpacking that makes a float of integers
/// (`f32(0u & 0xFFFFu)`, `unpack4x8snorm(p).x`) carries [`LEAF_FLOAT`], so a zero it computes is
/// judged by evaluating the cone rather than missed.
pub(crate) fn float_leaf_bits(
    expr: &naga::Expression,
    types: &naga::UniqueArena<naga::Type>,
) -> u8 {
    use naga::MathFunction as M;
    match expr {
        naga::Expression::Literal(lit) if is_float_zero_literal(lit) => {
            LEAF_FLOAT_ZERO | LEAF_FLOAT
        }
        naga::Expression::Literal(lit) if is_float_literal(lit) => LEAF_FLOAT,
        naga::Expression::ZeroValue(ty) if zero_value_is_float(types, *ty) => {
            LEAF_FLOAT_ZERO | LEAF_FLOAT
        }
        naga::Expression::Constant(_) | naga::Expression::Override(_) => {
            LEAF_FLOAT_ZERO | LEAF_FLOAT
        }
        naga::Expression::As {
            target:
                naga::Scalar {
                    kind: naga::ScalarKind::Float | naga::ScalarKind::AbstractFloat,
                    ..
                },
            ..
        } => LEAF_FLOAT,
        naga::Expression::Bitcast { ty, .. }
            if types[*ty].inner.scalar_kind() == Some(naga::ScalarKind::Float) =>
        {
            LEAF_FLOAT
        }
        naga::Expression::Math {
            fun:
                M::Unpack4x8snorm
                | M::Unpack4x8unorm
                | M::Unpack2x16snorm
                | M::Unpack2x16unorm
                | M::Unpack2x16float,
            ..
        } => LEAF_FLOAT,
        _ => 0,
    }
}

/// A literal's hash key, its kind and its bits: `-0.0` / `+0.0` and distinct NaNs never
/// collide, so no merge conflates values a shader can tell apart.
pub(crate) type KeyToken = (u8, u64);

pub(crate) fn lit_key(l: naga::Literal) -> KeyToken {
    use naga::Literal as L;
    match l {
        L::F32(v) => (0, v.to_bits() as u64),
        L::F64(v) => (1, v.to_bits()),
        L::F16(v) => (2, v.to_bits() as u64),
        L::I32(v) => (3, v as u32 as u64),
        L::U32(v) => (4, v as u64),
        L::I64(v) => (5, v as u64),
        L::U64(v) => (6, v),
        L::Bool(v) => (7, v as u64),
        L::AbstractInt(v) => (8, v as u64),
        L::AbstractFloat(v) => (9, v.to_bits()),
        L::I16(v) => (10, v as u16 as u64),
        L::U16(v) => (11, v as u64),
    }
}

/// `lit_key` equality.
pub fn literal_bit_eq(a: &naga::Literal, b: &naga::Literal) -> bool {
    lit_key(*a) == lit_key(*b)
}

/// Live consumers of an expression; `u32` halves the count vectors and no shader nears its range.
pub(crate) type RefCount = u32;

/// Per-handle live consumer counts plus the liveness bitmap (inside an `Emit` range), in one
/// walk: dead code's children count zero and never claim a short name, a statement result
/// counts only its consumers, and an `Emit` entry is sequencing, not a use. The one census for
/// the generator's pricing and `rename`'s naming, which must agree, or a name the generator
/// inlines away takes the shortest identifier with it.
pub fn live_expression_ref_counts(function: &naga::Function) -> (Vec<RefCount>, Vec<bool>) {
    let len = function.expressions.len();

    let mut live = vec![false; len];
    for_each_statement(&function.body, &mut |stmt| {
        if let naga::Statement::Emit(range) = stmt {
            for h in range.clone() {
                live[h.index()] = true;
            }
        }
    });

    let mut counts = vec![0 as RefCount; len];
    for (h, expr) in function.expressions.iter() {
        if live[h.index()] {
            visit_expression_children(expr, |child| counts[child.index()] += 1);
        }
    }
    for_each_statement(&function.body, &mut |stmt| {
        visit_statement_operands(
            stmt,
            /*include_emit_handles=*/ false,
            &mut |h| counts[h.index()] += 1,
        );
    });

    (counts, live)
}

/// A literal that turns a legal RUNTIME `/` `%` into a WGSL shader-creation error once it lands
/// in the divisor; float `x / 0.0` is a defined `inf` / `nan`.
pub(crate) fn is_integer_zero_literal(lit: &naga::Literal) -> bool {
    zero_of(lit) == Some(Zero::Integer)
}

/// An integer literal's value, bit width and signedness (an abstract one is a signed 64-bit);
/// `None` for a float or a `bool`.
pub(crate) fn int_literal(lit: naga::Literal) -> Option<(i128, u32, bool)> {
    use naga::Literal as L;
    Some(match lit {
        L::U16(v) => (v as i128, 16, false),
        L::I16(v) => (v as i128, 16, true),
        L::U32(v) => (v as i128, 32, false),
        L::I32(v) => (v as i128, 32, true),
        L::U64(v) => (v as i128, 64, false),
        L::I64(v) => (v as i128, 64, true),
        L::AbstractInt(v) => (v as i128, 64, true),
        _ => return None,
    })
}

/// [`cast_width8_to`]'s counterpart for the 32-bit and `f16` sources: a conversion naga's
/// front-end folds at parse, re-created when a pass puts a literal under it. Only exactly-rounded
/// arms both front-ends fold alike: a float truncates into an integer when finite and in range
/// (tint and naga disagree about the rest), an integer rounds to nearest even into `f32`,
/// `i32` / `u32` reinterpret each other, `f16` widens exactly, an `f16` target rounds to nearest
/// even (an overflow to infinity declines: naga's validator lets a non-finite `f16` through,
/// tint does not), and an identity conversion is the literal itself.
pub(crate) fn cast_width4_to(src: naga::Literal, target: naga::Scalar) -> Option<naga::Literal> {
    use naga::Literal as L;
    use naga::ScalarKind as K;
    let float = match src {
        L::F32(v) => Some(v),
        L::F16(v) => Some(v.to_f32()),
        _ => None,
    };
    if let Some(v) = float {
        let wide = f64::from(v);
        return match (target.kind, target.width) {
            (K::Float, 4) => Some(L::F32(v)),
            (K::Float, 2) => narrow_to_f16(v),
            (K::Sint, 4) if wide >= f64::from(i32::MIN) && wide < -f64::from(i32::MIN) => {
                Some(L::I32(v as i32))
            }
            (K::Uint, 4) if wide >= 0.0 && wide < f64::from(u32::MAX) + 1.0 => {
                Some(L::U32(v as u32))
            }
            (K::Bool, _) if v.is_finite() => Some(L::Bool(v != 0.0)),
            _ => None,
        };
    }
    let int: i64 = match src {
        L::I32(v) => i64::from(v),
        L::U32(v) => i64::from(v),
        _ => return None,
    };
    match (target.kind, target.width) {
        (K::Float, 4) => Some(L::F32(int as f32)),
        (K::Float, 2) => narrow_to_f16(int as f32),
        (K::Sint, 4) => Some(L::I32(int as i32)),
        (K::Uint, 4) => Some(L::U32(int as u32)),
        (K::Bool, _) => Some(L::Bool(int != 0)),
        _ => None,
    }
}

/// `f16(v)` as both front-ends fold it, ties to even; a value past `f16::MAX` rounds to
/// infinity and declines.
fn narrow_to_f16(v: f32) -> Option<naga::Literal> {
    let r = half::f16::from_f32(v);
    r.is_finite().then_some(naga::Literal::F16(r))
}

/// [`is_integer_zero_literal`]'s counterpart for a shift amount: at least the left operand's
/// bit `width`. `0` reads as the ubiquitous 32 where the width is unknown: a 64-bit operand is
/// then over-declined (a missed optimization; the whole-module check knows the width), and a
/// 16-bit one shifted by `[16, 32)` slips through to that check.
pub(crate) fn shift_amount_is_static_error(lit: &naga::Literal, width: u8) -> bool {
    let width = if width == 0 { 32 } else { i128::from(width) };
    int_literal(*lit).is_some_and(|(amount, _, _)| amount >= width)
}

/// An index literal that is a shader-creation error: below zero, or at or past a nonzero `len`
/// ([`static_index_bound`]).
/// The lanes naga's validator judges in the static-error slot `root`, in arena order: a
/// `Compose`'s components and a `Splat`'s value, `nested` constructors too (a divisor's zero check
/// recurses, a shift amount's reads one level); a `bound` name, which prints as itself, and any
/// other slot are their own lane.
pub(crate) fn slot_lanes(
    arena: &naga::Arena<naga::Expression>,
    root: naga::Handle<naga::Expression>,
    nested: bool,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
    out: &mut Vec<naga::Handle<naga::Expression>>,
) {
    let mut stack = vec![(root, true)];
    while let Some((h, top)) = stack.pop() {
        if !bound(h) && (top || nested) {
            match arena[h] {
                naga::Expression::Compose { ref components, .. } => {
                    stack.extend(components.iter().rev().map(|&c| (c, false)));
                    continue;
                }
                naga::Expression::Splat { value, .. } => {
                    stack.push((value, false));
                    continue;
                }
                _ => {}
            }
        }
        out.push(h);
    }
}

pub(crate) fn index_is_static_error(len: u32, lit: &naga::Literal) -> bool {
    int_literal(*lit)
        .is_some_and(|(index, _, _)| index < 0 || (len != 0 && index >= i128::from(len)))
}

/// The bound a const-expression index into `inner` is judged against: the element count of a
/// vector, matrix or fixed-size array (through a pointer too); `0` for a runtime-sized array,
/// which clamps at run time; `1` for an override-sized one ([`IndexBound::pending`]); `None` for
/// a type an index cannot reach.
pub(crate) fn static_index_bound(
    inner: &naga::TypeInner,
    module: &naga::Module,
) -> Option<IndexBound> {
    match inner.indexable_length(module) {
        Ok(naga::proc::IndexableLength::Known(n)) => Some(IndexBound {
            len: n,
            pending: false,
            unsigned_index: false,
        }),
        Ok(naga::proc::IndexableLength::Dynamic) => Some(IndexBound {
            len: 0,
            pending: false,
            unsigned_index: false,
        }),
        Err(naga::proc::IndexableLengthError::Pending(_)) => Some(IndexBound {
            len: 1,
            pending: true,
            unsigned_index: false,
        }),
        Err(_) => None,
    }
}

/// [`static_index_bound`]'s answer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct IndexBound {
    /// As [`index_is_static_error`] judges it.
    pub(crate) len: u32,
    /// An override-sized base: Dawn substitutes the count at pipeline creation and rejects a
    /// const index at or past it, so `len` is 1 (index 0 fits every count). The post-pass check
    /// must not report the slot: naga's front-end folds `let i = 8u; wg[i]` into the shape at
    /// parse, so an input carries it.
    pub(crate) pending: bool,
    /// The index is unsigned: into a runtime-sized base it has no error to reach, so a value
    /// beyond the evaluator passes.
    pub(crate) unsigned_index: bool,
}

impl IndexBound {
    pub(crate) fn with_index(self, index: &naga::TypeInner) -> IndexBound {
        IndexBound {
            unsigned_index: matches!(
                index.scalar(),
                Some(naga::Scalar {
                    kind: naga::ScalarKind::Uint,
                    ..
                })
            ),
            ..self
        }
    }
}

/// Per `Access` expression of `function`, [`static_index_bound`] of its base's type (`None` for
/// any other handle); empty when the arena holds no `Access`. `finfo`, the validator's typing
/// of the same expressions, spares running naga's typifier.
pub(crate) fn access_static_lengths(
    function: &naga::Function,
    module: &naga::Module,
    finfo: Option<&naga::valid::FunctionInfo>,
) -> Vec<Option<IndexBound>> {
    let arena = &function.expressions;
    if !arena
        .iter()
        .any(|(_, e)| matches!(e, naga::Expression::Access { .. }))
    {
        return Vec::new();
    }
    let mut typifier = naga::front::Typifier::new();
    let resolve = naga::proc::ResolveContext::with_locals(
        module,
        &function.local_variables,
        &function.arguments,
    );
    let mut lens = vec![None; arena.len()];
    for (h, expr) in arena.iter() {
        let naga::Expression::Access { base, index } = *expr else {
            continue;
        };
        let (base, index) = match finfo {
            Some(finfo) => (&finfo[base].ty, &finfo[index].ty),
            None => {
                if typifier.grow(base, arena, &resolve).is_err()
                    || typifier.grow(index, arena, &resolve).is_err()
                {
                    continue;
                }
                (&typifier[base], &typifier[index])
            }
        };
        lens[h.index()] = static_index_bound(base.inner_with(&module.types), module)
            .map(|bound| bound.with_index(index.inner_with(&module.types)));
    }
    lens
}

/// The `LocalVariable` a pointer's `Access` / `AccessIndex` chain bottoms out in; `None` for any
/// other root (a global, a pointer argument). Shared so every analysis names the same local, or
/// one drops a store another still reads.
pub fn root_local_var(
    pointer: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> Option<naga::Handle<naga::LocalVariable>> {
    match &expressions[pointer] {
        naga::Expression::LocalVariable(local) => Some(*local),
        naga::Expression::AccessIndex { base, .. } | naga::Expression::Access { base, .. } => {
            root_local_var(*base, expressions)
        }
        _ => None,
    }
}

/// The value of a 32- or 64-bit integer `Literal` index, `None` for any other expression; a
/// `u64` past `i64::MAX` saturates, out of bounds for any composite.
pub fn const_index_value(
    handle: naga::Handle<naga::Expression>,
    arena: &naga::Arena<naga::Expression>,
) -> Option<i64> {
    let naga::Expression::Literal(lit) = arena[handle] else {
        return None;
    };
    match int_literal(lit)? {
        (_, 16, _) => None,
        (v, _, _) => Some(i64::try_from(v).unwrap_or(i64::MAX)),
    }
}

// MARK: Tests

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_handles() -> (
        naga::Arena<naga::Expression>,
        naga::Handle<naga::Expression>,
    ) {
        let mut arena = naga::Arena::<naga::Expression>::new();
        let h = arena.append(
            naga::Expression::Literal(naga::Literal::I32(0)),
            naga::Span::UNDEFINED,
        );
        (arena, h)
    }

    fn dummy_type_handle() -> naga::Handle<naga::Type> {
        let mut u = naga::UniqueArena::<naga::Type>::new();
        u.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Scalar(naga::Scalar::I32),
            },
            naga::Span::UNDEFINED,
        )
    }

    fn dummy_const_handle() -> naga::Handle<naga::Constant> {
        let mut a = naga::Arena::<naga::Constant>::new();
        let ty = dummy_type_handle();
        a.append(
            naga::Constant {
                name: None,
                ty,
                init: {
                    let (_, h) = dummy_handles();
                    h
                },
            },
            naga::Span::UNDEFINED,
        )
    }

    #[test]
    fn a_literals_key_is_its_kind_and_bits() {
        use naga::Literal as L;
        assert_ne!(lit_key(L::F32(0.0)), lit_key(L::F32(-0.0)));
        let (nan_a, nan_b) = (f32::from_bits(0x7FC0_0000), f32::from_bits(0x7FC0_0001));
        assert_ne!(lit_key(L::F32(nan_a)), lit_key(L::F32(nan_b)));
        assert!(literal_bit_eq(&L::F32(nan_a), &L::F32(nan_a)));
        assert_ne!(lit_key(L::I32(1)), lit_key(L::U32(1)));
        assert_eq!(lit_key(L::AbstractInt(-1)), lit_key(L::AbstractInt(-1)));
    }

    #[test]
    fn the_literal_tables_answer_as_the_predicates_they_replaced() {
        use half::f16;
        use naga::Literal as L;
        fn old_float_zero(lit: &L) -> bool {
            match *lit {
                L::F32(v) => v == 0.0,
                L::F64(v) | L::AbstractFloat(v) => v == 0.0,
                L::F16(v) => v.to_f32() == 0.0,
                _ => false,
            }
        }
        fn old_negative_zero(lit: &L) -> bool {
            match *lit {
                L::F32(v) => v == 0.0 && v.is_sign_negative(),
                L::F64(v) | L::AbstractFloat(v) => v == 0.0 && v.is_sign_negative(),
                L::F16(v) => v.to_bits() == 0x8000,
                _ => false,
            }
        }
        fn old_integer_zero(lit: &L) -> bool {
            matches!(
                lit,
                L::I16(0)
                    | L::U16(0)
                    | L::I32(0)
                    | L::U32(0)
                    | L::I64(0)
                    | L::U64(0)
                    | L::AbstractInt(0)
            )
        }
        fn old_zero_init(lit: &L) -> bool {
            match lit {
                L::Bool(false) => true,
                L::I16(0) | L::U16(0) => true,
                L::I32(0) | L::U32(0) => true,
                L::I64(0) | L::U64(0) => true,
                L::AbstractInt(0) => true,
                L::F32(v) => v.to_bits() == 0,
                L::F64(v) => v.to_bits() == 0,
                L::F16(v) => v.to_bits() == 0,
                L::AbstractFloat(v) => v.to_bits() == 0,
                _ => false,
            }
        }
        fn old_numeric_zero(lit: L) -> bool {
            match lit {
                L::F16(v) => v.to_bits() == 0 || v.to_bits() == 0x8000,
                L::F32(v) => v == 0.0,
                L::F64(v) => v == 0.0,
                L::AbstractFloat(v) => v == 0.0,
                L::I16(v) => v == 0,
                L::U16(v) => v == 0,
                L::I32(v) => v == 0,
                L::U32(v) => v == 0,
                L::I64(v) => v == 0,
                L::U64(v) => v == 0,
                L::AbstractInt(v) => v == 0,
                L::Bool(v) => !v,
            }
        }
        fn old_strict_zero(l: L) -> bool {
            match l {
                L::F16(v) => v.to_bits() == 0,
                L::F32(v) => v.to_bits() == 0,
                L::F64(v) => v.to_bits() == 0,
                L::AbstractFloat(v) => v.to_bits() == 0,
                L::I16(v) => v == 0,
                L::U16(v) => v == 0,
                L::I32(v) => v == 0,
                L::U32(v) => v == 0,
                L::I64(v) => v == 0,
                L::U64(v) => v == 0,
                L::AbstractInt(v) => v == 0,
                L::Bool(_) => false,
            }
        }
        fn old_int(lit: &L) -> Option<i128> {
            Some(match lit {
                L::U32(v) => i128::from(*v),
                L::U16(v) => i128::from(*v),
                L::I32(v) => i128::from(*v),
                L::I16(v) => i128::from(*v),
                L::U64(v) => i128::from(*v),
                L::I64(v) => i128::from(*v),
                L::AbstractInt(v) => i128::from(*v),
                _ => return None,
            })
        }
        fn old_index(lit: L) -> Option<i64> {
            match lit {
                L::I32(v) => Some(v as i64),
                L::U32(v) => Some(v as i64),
                L::I64(v) => Some(v),
                L::U64(v) => Some(i64::try_from(v).unwrap_or(i64::MAX)),
                L::AbstractInt(v) => Some(v),
                _ => None,
            }
        }
        let mut lits = vec![L::Bool(false), L::Bool(true)];
        for v in [
            0.0f64,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            5e-324,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
        ] {
            lits.extend([
                L::F32(v as f32),
                L::F64(v),
                L::AbstractFloat(v),
                L::F16(f16::from_f64(v)),
            ]);
        }
        lits.extend([
            L::F16(f16::from_bits(1)),
            L::F16(f16::from_bits(0x8001)),
            L::F32(f32::from_bits(0x8000_0001)),
        ]);
        for v in [
            0i64,
            1,
            -1,
            31,
            32,
            33,
            4,
            5,
            i64::from(i32::MIN),
            i64::from(u32::MAX),
            i64::MAX,
            i64::MIN,
        ] {
            lits.extend([
                L::I16(v as i16),
                L::U16(v as u16),
                L::I32(v as i32),
                L::U32(v as u32),
                L::I64(v),
                L::U64(v as u64),
                L::AbstractInt(v),
            ]);
        }
        lits.push(L::U64(u64::MAX));
        for lit in lits {
            assert_eq!(is_float_zero_literal(&lit), old_float_zero(&lit), "{lit:?}");
            assert_eq!(
                is_negative_zero_literal(&lit),
                old_negative_zero(&lit),
                "{lit:?}"
            );
            assert_eq!(
                is_integer_zero_literal(&lit),
                old_integer_zero(&lit),
                "{lit:?}"
            );
            assert_eq!(is_zero_literal(&lit), old_zero_init(&lit), "{lit:?}");
            assert_eq!(zero_of(&lit).is_some(), old_numeric_zero(lit), "{lit:?}");
            assert_eq!(
                matches!(zero_of(&lit), Some(Zero::Positive | Zero::Integer)),
                old_strict_zero(lit),
                "{lit:?}"
            );
            assert_eq!(
                int_literal(lit).map(|(v, _, _)| v),
                old_int(&lit),
                "{lit:?}"
            );
            assert_eq!(
                shift_amount_is_static_error(&lit, 0),
                old_int(&lit).is_some_and(|a| a >= 32)
            );
            assert_eq!(
                shift_amount_is_static_error(&lit, 64),
                old_int(&lit).is_some_and(|a| a >= 64)
            );
            for len in [0u32, 1, 4, 5, u32::MAX] {
                assert_eq!(
                    index_is_static_error(len, &lit),
                    old_int(&lit).is_some_and(|i| i < 0 || (len != 0 && i >= i128::from(len))),
                    "{lit:?} {len}"
                );
            }
            let mut arena = naga::Arena::new();
            let h = arena.append(naga::Expression::Literal(lit), naga::Span::UNDEFINED);
            assert_eq!(const_index_value(h, &arena), old_index(lit), "{lit:?}");
        }
    }

    #[test]
    fn needs_emit_declarative_false() {
        assert!(!expression_needs_emit(&naga::Expression::Literal(
            naga::Literal::I32(0)
        )));
        assert!(!expression_needs_emit(&naga::Expression::Constant(
            dummy_const_handle()
        )));
        assert!(!expression_needs_emit(&naga::Expression::ZeroValue(
            dummy_type_handle()
        )));
        assert!(!expression_needs_emit(&naga::Expression::FunctionArgument(
            0
        )));
    }

    #[test]
    fn needs_emit_statement_results_false() {
        let (_, h) = dummy_handles();
        assert!(!expression_needs_emit(&naga::Expression::CallResult(
            naga::Arena::<naga::Function>::new()
                .append(naga::Function::default(), naga::Span::UNDEFINED)
        )));
        let _ = h;
        assert!(!expression_needs_emit(
            &naga::Expression::RayQueryProceedResult
        ));
        assert!(!expression_needs_emit(
            &naga::Expression::SubgroupBallotResult
        ));
    }

    #[test]
    fn needs_emit_computational_true() {
        let (_, h) = dummy_handles();
        assert!(expression_needs_emit(&naga::Expression::AccessIndex {
            base: h,
            index: 0
        }));
        assert!(expression_needs_emit(&naga::Expression::Unary {
            op: naga::UnaryOperator::Negate,
            expr: h
        }));
        assert!(expression_needs_emit(&naga::Expression::Load {
            pointer: h
        }));
        assert!(expression_needs_emit(&naga::Expression::ArrayLength(h)));
    }

    #[test]
    fn disallowed_inline_statement_results_true() {
        let mut locals = naga::Arena::<naga::LocalVariable>::new();
        let lv = locals.append(
            naga::LocalVariable {
                name: None,
                ty: dummy_type_handle(),
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        assert!(is_disallowed_inline_expression(
            &naga::Expression::LocalVariable(lv)
        ));
        assert!(is_disallowed_inline_expression(
            &naga::Expression::RayQueryProceedResult
        ));
        assert!(is_disallowed_inline_expression(
            &naga::Expression::SubgroupBallotResult
        ));
    }

    #[test]
    fn disallowed_inline_declarative_false() {
        assert!(!is_disallowed_inline_expression(
            &naga::Expression::Literal(naga::Literal::I32(0))
        ));
        assert!(!is_disallowed_inline_expression(
            &naga::Expression::FunctionArgument(0)
        ));

        let mut globals = naga::Arena::<naga::GlobalVariable>::new();
        let gv = globals.append(
            naga::GlobalVariable {
                name: None,
                space: naga::AddressSpace::Private,
                binding: None,
                ty: dummy_type_handle(),
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        assert!(!is_disallowed_inline_expression(
            &naga::Expression::GlobalVariable(gv)
        ));
    }

    #[test]
    fn disallowed_inline_computational_false() {
        let (_, h) = dummy_handles();
        assert!(!is_disallowed_inline_expression(&naga::Expression::Unary {
            op: naga::UnaryOperator::Negate,
            expr: h,
        }));
        assert!(!is_disallowed_inline_expression(&naga::Expression::Load {
            pointer: h,
        }));
    }
}
