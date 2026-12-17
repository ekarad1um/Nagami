//! Where a literal prints decides its spelling: its extracted `const` name, its bare token or its
//! typed token. The name and the bare token are abstract, so the position must convert them to
//! the literal's type or the bare default (i32 / f32) must be that type already. One
//! classification of the positions serves the emitter, which spells, and the extraction census,
//! which counts the spellings that will consult it; the rules a position applies live here too.

use super::expr_emit::is_arithmetic_op;
use super::syntax::literal_to_wgsl_bare;
use crate::config::FloatPrecision;

// MARK: Literal facets

/// Whether `literal`'s name and open forms are typed (its `const` carries the type, a declaration
/// it initialises needs the suffix) and its bare token converts only as an integer
/// ([`bare_int_converts_exactly`]); the others drop the suffix wherever the position pins the type
/// (a typed operand partner, an argument, return or store slot). A position that pins nothing (a
/// switch selector, a literal pair, `ldexp`'s mantissa) retypes any bare literal: a new one needs
/// its own site.
pub(super) fn literal_needs_typed_form_outside_constructor(literal: naga::Literal) -> bool {
    matches!(
        literal,
        naga::Literal::F16(_)
            | naga::Literal::F64(_)
            | naga::Literal::I64(_)
            | naga::Literal::U64(_)
    )
}

/// Whether the bare form retypes in a position nothing pins (a module-scope initializer's root):
/// only i32, f32 and bool are abstract defaults.
pub(super) fn literal_bare_form_changes_type(literal: naga::Literal) -> bool {
    !matches!(
        literal,
        naga::Literal::I32(_) | naga::Literal::F32(_) | naga::Literal::Bool(_)
    )
}

/// Whether bare `literal` in a constructor re-infers exactly `scalar`, pinning a bare `vecN(..)`:
/// an i32 literal pins i32, an f32 one whose shipped spelling (precision rounding included) keeps a
/// float shape pins f32 (`.5`; a whole `1` re-infers i32), and no other scalar is literal-pinned.
/// One float lane makes the rest AbstractFloat too: `vec4(.5,1,1,1)` is f32.
pub(super) fn literal_bare_form_pins_scalar(
    literal: naga::Literal,
    scalar: naga::Scalar,
    precision: &FloatPrecision,
) -> bool {
    match scalar {
        naga::Scalar::I32 => matches!(literal, naga::Literal::I32(_)),
        naga::Scalar::F32 => {
            if !matches!(literal, naga::Literal::F32(_)) {
                return false;
            }
            let bare = literal_to_wgsl_bare(literal, precision);
            !bare.bytes().all(|b| b.is_ascii_digit() || b == b'-')
        }
        _ => false,
    }
}

/// Whether the bare token re-parses as the literal's own type: a bool, an i32, or an f32 whose
/// shipped spelling keeps a float shape.
pub(super) fn bare_default_is(literal: naga::Literal, precision: &FloatPrecision) -> bool {
    match literal {
        naga::Literal::Bool(_) | naga::Literal::I32(_) => true,
        // A `-0.0` keeps its typed form: the sign guards key on the literal, and the bare
        // `-0.` is no shorter.
        naga::Literal::F32(v) => {
            !(v == 0.0 && v.is_sign_negative())
                && literal_bare_form_pins_scalar(literal, naga::Scalar::F32, precision)
        }
        _ => false,
    }
}

/// Whether the bare token is an integer an AbstractInt carries exactly to the literal's type, so
/// a half or wide literal drops its suffix where the position converts: an f16 or f64 whose
/// shipped spelling is all digits, an i64, a u64 within i64 (an AbstractInt is 64-bit signed). A
/// float-shaped token would re-round through AbstractFloat; `-0.` stays float-shaped.
pub(super) fn bare_int_converts_exactly(
    literal: naga::Literal,
    precision: &FloatPrecision,
) -> bool {
    match literal {
        naga::Literal::F16(_) | naga::Literal::F64(_) => literal_to_wgsl_bare(literal, precision)
            .parse::<i64>()
            .is_ok(),
        naga::Literal::I64(v) => v != i64::MIN,
        naga::Literal::U64(v) => v <= i64::MAX as u64,
        _ => false,
    }
}

/// The literal an unnamed constant holds, which prints inline as a `Literal` does (a named one
/// prints its name, any other initializer its own text).
pub(super) fn unnamed_constant_literal(
    module: &naga::Module,
    constant: naga::Handle<naga::Constant>,
) -> Option<naga::Literal> {
    let c = &module.constants[constant];
    match module.global_expressions[c.init] {
        naga::Expression::Literal(lit) if c.name.is_none() => Some(lit),
        _ => None,
    }
}

/// The literal `expr` spells: a `Literal`, or an unnamed constant of one.
pub(super) fn spelled_literal(
    module: &naga::Module,
    expr: &naga::Expression,
) -> Option<naga::Literal> {
    match *expr {
        naga::Expression::Literal(lit) => Some(lit),
        naga::Expression::Constant(c) => unnamed_constant_literal(module, c),
        _ => None,
    }
}

/// `lit` retyped as `target` for a position naga's lowerer gives no expected type: an integer
/// moving between signed and unsigned where its value fits, a float of the target's width (typed,
/// since the default path prints `10.0` as `10`, a float only where the position converts it);
/// `None` for any other pairing.
pub(super) fn hint_retypes(lit: naga::Literal, target: naga::Scalar) -> Option<naga::Literal> {
    use naga::Literal as L;
    use naga::ScalarKind as K;
    match lit {
        L::I32(v) => match (target.kind, target.width) {
            (K::Uint, 4) if v >= 0 => Some(L::U32(v as u32)),
            (K::Sint, 4) => Some(L::I32(v)),
            _ => None,
        },
        L::I64(v) => match (target.kind, target.width) {
            (K::Uint, 8) if v >= 0 => Some(L::U64(v as u64)),
            (K::Sint, 8) => Some(L::I64(v)),
            _ => None,
        },
        L::U32(v) => match (target.kind, target.width) {
            (K::Sint, 4) if v <= i32::MAX as u32 => Some(L::I32(v as i32)),
            (K::Uint, 4) => Some(L::U32(v)),
            _ => None,
        },
        L::U64(v) => match (target.kind, target.width) {
            (K::Sint, 8) if v <= i64::MAX as u64 => Some(L::I64(v as i64)),
            (K::Uint, 8) => Some(L::U64(v)),
            _ => None,
        },
        L::F32(_) if target == naga::Scalar::F32 => Some(lit),
        L::F64(_) if target == naga::Scalar::F64 => Some(lit),
        L::F16(_) if target == naga::Scalar::F16 => Some(lit),
        _ => None,
    }
}

// MARK: Site rules

/// Both operands are `i32` or `u32` literals whose wrapping result differs from the exact
/// AbstractInt one their bare pair evaluates to (the checked operation fails: `f32(1u - 2u)` is
/// 4294967295, not -1); shifts type as their left operand.
fn int_pair_widens(op: naga::BinaryOperator, left: naga::Literal, right: naga::Literal) -> bool {
    use naga::BinaryOperator as B;
    use naga::Literal as L;
    match (left, right) {
        (L::I32(l), L::I32(r)) => match op {
            B::Add => l.checked_add(r).is_none(),
            B::Subtract => l.checked_sub(r).is_none(),
            B::Multiply => l.checked_mul(r).is_none(),
            B::Divide => l.checked_div(r).is_none(),
            B::Modulo => l.checked_rem(r).is_none(),
            _ => false,
        },
        (L::U32(l), L::U32(r)) => match op {
            B::Add => l.checked_add(r).is_none(),
            B::Subtract => l.checked_sub(r).is_none(),
            B::Multiply => l.checked_mul(r).is_none(),
            _ => false,
        },
        _ => false,
    }
}

/// An arithmetic pair of `f32` literals one of whose bare spellings is no `f32` value: the pair
/// computes AbstractFloat over the decimals (`2.501+-7.649` is -5.148, the `f32` sum
/// -5.1480002). Over `f32` values one binary64 operation rounds as the `f32` one does.
fn float_pair_inexact(
    op: naga::BinaryOperator,
    left: naga::Literal,
    right: naga::Literal,
    precision: &FloatPrecision,
) -> bool {
    let inexact = |l: naga::Literal| {
        let bare = literal_to_wgsl_bare(l, precision);
        match (bare.parse::<f64>(), bare.parse::<f32>()) {
            (Ok(d), Ok(f)) => d != f64::from(f),
            _ => true,
        }
    };
    is_arithmetic_op(op)
        && matches!(left, naga::Literal::F32(_))
        && matches!(right, naga::Literal::F32(_))
        && (inexact(left) || inexact(right))
}

/// Both operands are float literals with integer-shaped bare spellings, so the pair re-parses as
/// AbstractInt: `-1*0` is the integer 0, not the `-0.0` the operands held. A float-shaped partner
/// (`1.5`) pins AbstractFloat.
fn float_pair_reinfers_int(
    left: naga::Literal,
    right: naga::Literal,
    precision: &FloatPrecision,
) -> bool {
    let int_shaped = |l: naga::Literal| {
        matches!(l, naga::Literal::F32(_) | naga::Literal::AbstractFloat(_)) && {
            let bare = literal_to_wgsl_bare(l, precision);
            !bare.is_empty() && bare.bytes().all(|b| b.is_ascii_digit() || b == b'-')
        }
    };
    int_shaped(left) && int_shaped(right)
}

/// Whether a concrete literal pair's bare form evaluates to another value, so its left operand
/// prints typed; a half or wide pair has no pair rule, so its left keeps the suffix and the right
/// converts to it.
pub(super) fn literal_pair_types_left(
    op: naga::BinaryOperator,
    left: naga::Literal,
    right: naga::Literal,
    precision: &FloatPrecision,
) -> bool {
    let abstract_lit = |l| {
        matches!(
            l,
            naga::Literal::AbstractInt(_) | naga::Literal::AbstractFloat(_)
        )
    };
    !abstract_lit(left)
        && !abstract_lit(right)
        && (literal_needs_typed_form_outside_constructor(left)
            || literal_needs_typed_form_outside_constructor(right)
            || int_pair_widens(op, left, right)
            || float_pair_reinfers_int(left, right, precision)
            || float_pair_inexact(op, left, right, precision))
}

/// Whether a literal operand of a conversion to `target` keeps its suffix: always for a 16- or
/// 64-bit literal or a 16-bit target (`f16(.1)` double-rounds), else where the bare token
/// converts differently: a `u32` above `i32::MAX` into i32 or a negative `i32` into u32 (range
/// errors where the typed form wraps), a negative `f32` into u32 (`u32(-3)` errors, `u32(-3f)`
/// saturates), an `f32` at or above 2^24 into an integer (bare, it is an abstract float:
/// `i32(3e9)` is `i32::MAX` where `i32(3e9f)` saturates to the largest f32 below it, and a large
/// f32's shortest digits are exact only as an f32).
pub(super) fn as_operand_keeps_suffix(literal: naga::Literal, target: naga::Scalar) -> bool {
    use naga::ScalarKind as K;
    let kind = target.kind;
    let differs = match literal {
        naga::Literal::U32(v) => kind == K::Sint && v > i32::MAX as u32,
        naga::Literal::I32(v) => kind == K::Uint && v < 0,
        naga::Literal::F32(v) => {
            matches!(kind, K::Sint | K::Uint)
                && ((kind == K::Uint && v < 0.0) || v.abs() >= 16777216.0)
        }
        naga::Literal::Bool(_) => false,
        _ => true,
    };
    differs || target.width == 2
}

/// Whether a `Compose`/`Splat` operand of `cast` (a conversion or a `bitcast`) spells its
/// constructor type: with literal lanes only (any other lane pins the element type) an elided
/// `vecN(..)` is abstract, and a lane then reads as a bare operand of the cast would ([`site`]):
/// `vec4u(vec4(37,-7,-7,-7))`.
pub(super) fn compose_lane_keeps_suffix(
    view: &dyn Positions,
    h: naga::Handle<naga::Expression>,
    cast: &naga::Expression,
) -> bool {
    match &view.arena()[h] {
        naga::Expression::Literal(lit) => site(view, cast, 0, *lit) == LiteralSite::Typed,
        naga::Expression::Splat { value, .. } => compose_lane_keeps_suffix(view, *value, cast),
        naga::Expression::Compose { components, .. } => {
            let all_literal = components.iter().all(|&c| {
                matches!(
                    view.arena()[c],
                    naga::Expression::Literal(_)
                        | naga::Expression::Splat { .. }
                        | naga::Expression::Compose { .. }
                )
            });
            all_literal
                && components
                    .iter()
                    .any(|&c| compose_lane_keeps_suffix(view, c, cast))
        }
        _ => false,
    }
}

/// The lane a literal `Access` index picks from a vector or a pointer to one, in range: the text
/// spells it as a member (`.x` beats `[0]`), never the literal.
pub(super) fn literal_vector_lane(
    base: &naga::TypeInner,
    types: &naga::UniqueArena<naga::Type>,
    index: naga::Literal,
) -> Option<u32> {
    let size = match *base {
        naga::TypeInner::Vector { size, .. }
        | naga::TypeInner::ValuePointer {
            size: Some(size), ..
        } => size,
        naga::TypeInner::Pointer { base, .. } => match types[base].inner {
            naga::TypeInner::Vector { size, .. } => size,
            _ => return None,
        },
        _ => return None,
    };
    let lane = match index {
        naga::Literal::U32(v) => v,
        naga::Literal::I32(v) => u32::try_from(v).ok()?,
        _ => return None,
    };
    (lane < size as u32).then_some(lane)
}

/// The gather operand a subgroup gather mode carries.
pub(super) fn gather_index(mode: &naga::GatherMode) -> Option<naga::Handle<naga::Expression>> {
    match *mode {
        naga::GatherMode::Broadcast(h)
        | naga::GatherMode::Shuffle(h)
        | naga::GatherMode::ShuffleDown(h)
        | naga::GatherMode::ShuffleUp(h)
        | naga::GatherMode::ShuffleXor(h)
        | naga::GatherMode::QuadBroadcast(h) => Some(h),
        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => None,
    }
}

// MARK: Sites

/// What a literal's position fixes about its type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum LiteralSite {
    /// A constructor lane: the constructor names the type or a lane pins it.
    Lane,
    /// The position converts an abstract token to the literal's type (a typed sibling, a declared,
    /// parameter, return, store or atomic type); a half or wide literal keeps its suffix unless its
    /// bare token is an integer ([`bare_int_converts_exactly`]).
    Default,
    /// Nothing outside the token fixes its type: bare only where the bare default is the type.
    Open,
    /// The token spells its type whatever its shape.
    Typed,
    /// A position naga's lowerer gives no expected type: the token spells as the scalar where
    /// [`hint_retypes`] can, else as `Default`.
    Hinted(naga::Scalar),
    /// No token prints: a vector lane index spelled as a member, a zero the declaration's
    /// type implies.
    Elided,
}

impl LiteralSite {
    /// Whether a use here prints the extracted name where one exists. A name is concrete where
    /// its declaration is typed (a half or wide literal), abstract otherwise, as a bare token is.
    pub(super) fn takes_name(self, lit: naga::Literal, precision: &FloatPrecision) -> bool {
        match self {
            Self::Lane | Self::Default => true,
            Self::Open => {
                literal_needs_typed_form_outside_constructor(lit) || bare_default_is(lit, precision)
            }
            Self::Typed | Self::Elided => false,
            Self::Hinted(scalar) => hint_retypes(lit, scalar).is_none(),
        }
    }

    /// Whether an unextracted literal prints bare here; implies [`Self::takes_name`].
    pub(super) fn bare(self, lit: naga::Literal, precision: &FloatPrecision) -> bool {
        match self {
            Self::Lane => true,
            Self::Default => {
                !literal_needs_typed_form_outside_constructor(lit)
                    || bare_int_converts_exactly(lit, precision)
            }
            Self::Open => bare_default_is(lit, precision),
            Self::Typed | Self::Elided => false,
            Self::Hinted(scalar) => {
                hint_retypes(lit, scalar).is_none() && Self::Default.bare(lit, precision)
            }
        }
    }
}

/// What a classification reads of the arena it walks. The emitter answers with its render
/// state; the census, which runs before any name is bound, assumes nothing bound and no text
/// abstract.
pub(super) trait Positions {
    fn module(&self) -> &naga::Module;
    fn arena(&self) -> &naga::Arena<naga::Expression>;
    fn precision(&self) -> &FloatPrecision;
    fn inner(&self, h: naga::Handle<naga::Expression>) -> &naga::TypeInner;
    /// `h` prints a bound name, so no literal.
    fn bound(&self, h: naga::Handle<naga::Expression>) -> bool;
    /// `h`'s text may type abstract: no suffix, typed constructor or concrete operand in it.
    fn may_print_abstract(&self, h: naga::Handle<naga::Expression>) -> bool;
}

/// The concrete literal an unbound `h` spells: a `Literal`, or an unnamed `Constant` of one.
pub(super) fn inline_literal(
    view: &dyn Positions,
    h: naga::Handle<naga::Expression>,
) -> Option<naga::Literal> {
    if view.bound(h) {
        return None;
    }
    let lit = spelled_literal(view.module(), &view.arena()[h])?;
    (!matches!(
        lit,
        naga::Literal::AbstractInt(_) | naga::Literal::AbstractFloat(_)
    ))
    .then_some(lit)
}

/// Whether a builtin prints its first argument typed: with every argument a bare literal the call
/// is an abstract const-expression, concretized to i32 or f32 whatever the input's type. That
/// retypes a float call (`mix(1,2,1)` is AbstractInt, which naga's evaluator cannot even
/// concretise, failing the self-check) and an integer one whose argument picks the overload
/// (`reverseBits(1)` is an i32 where the input's took a u32); `unpack4xU8` and the like take a
/// u32 whatever the token. Only a scalar is at stake, a vector printing through a constructor;
/// an extracted literal's `const` is abstract too, and only an always-typed literal pins alone.
pub(super) fn math_pins_first_literal(
    view: &dyn Positions,
    fun: naga::MathFunction,
    args: [Option<naga::Handle<naga::Expression>>; 4],
) -> bool {
    use naga::MathFunction as M;
    let Some(first) = args[0] else {
        return false;
    };
    let retypes = match *view.inner(first) {
        naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Float => true,
        naga::TypeInner::Scalar(s) => {
            s != naga::Scalar::I32
                && matches!(
                    fun,
                    M::Abs
                        | M::Min
                        | M::Max
                        | M::Clamp
                        | M::Sign
                        | M::CountTrailingZeros
                        | M::CountLeadingZeros
                        | M::CountOneBits
                        | M::ReverseBits
                        | M::FirstTrailingBit
                        | M::FirstLeadingBit
                )
        }
        _ => false,
    };
    retypes
        && args.into_iter().flatten().all(|h| {
            inline_literal(view, h)
                .is_some_and(|lit| LiteralSite::Default.bare(lit, view.precision()))
        })
}

/// The site of the literal in `slot` of `parent`: a variant's operands in field order (a
/// `Binary`'s left is 0, a `Math`'s `arg1` is 1, a `Select`'s condition 0 / accept 1 / reject 2,
/// an `Access`'s base 0 / index 1, a constructor's lanes by index). [`for_each_literal_slot`]
/// enumerates the slots this treats specially; every other position is `Default`.
pub(super) fn site(
    view: &dyn Positions,
    parent: &naga::Expression,
    slot: usize,
    lit: naga::Literal,
) -> LiteralSite {
    use naga::Expression as E;
    use naga::MathFunction as M;
    match *parent {
        E::Compose { .. } | E::Splat { .. } => LiteralSite::Lane,
        E::Binary { op, left, right } => binary_site(view, op, slot, left, right, false, false),
        // A `select` arm shares its type with the other; a derivative takes floats only: a
        // bare `1` would infer i32.
        E::Select { .. } if slot > 0 => LiteralSite::Open,
        E::Derivative { .. } => LiteralSite::Open,
        E::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => {
            // `extractBits`/`insertBits` type by their value operands alone (`offset`/`count`
            // pin nothing), `ldexp` by its mantissa (the exponent is i32 whatever it is), where
            // a bare token makes the call f32; any other builtin shares one type, so a runtime
            // sibling pins.
            let pins_alone = matches!(fun, M::ExtractBits | M::InsertBits);
            if slot == 0 && math_pins_first_literal(view, fun, [Some(arg), arg1, arg2, arg3]) {
                LiteralSite::Typed
            } else if (pins_alone && (slot == 0 || (slot == 1 && fun == M::InsertBits)))
                || (fun == M::Ldexp
                    && slot == 0
                    && literal_needs_typed_form_outside_constructor(lit))
            {
                LiteralSite::Open
            } else {
                LiteralSite::Default
            }
        }
        E::As { target, .. } => {
            if as_operand_keeps_suffix(lit, target) {
                LiteralSite::Typed
            } else {
                LiteralSite::Default
            }
        }
        // A bare operand would reinterpret the bits of its abstract value's concretization.
        E::Bitcast { .. } => LiteralSite::Typed,
        E::Access { base, .. } if slot == 1 => {
            if literal_vector_lane(view.inner(base), &view.module().types, lit).is_some() {
                LiteralSite::Elided
            } else {
                LiteralSite::Default
            }
        }
        _ => LiteralSite::Default,
    }
}

/// [`site`] for a `Binary` operand with what the emitter renders there: `eff_l` / `eff_r` (a
/// splat operand elided to its scalar) and whether a side is a zero vector's bare `0`. A literal
/// pair pins nothing: spelled as integers it evaluates as AbstractInt, exact where i32 wraps
/// (another value, or an overflow error) and no float at all for `-1*0`, so the left operand
/// prints typed; any other two operands that may print abstract evaluate abstractly too, exactly,
/// over the spelled decimals (`vec2(3,7)*vec2(1103515245,1)` does not wrap). A shift types as its
/// left operand, so a bare literal there stays abstract: tint makes it i32 (`0xffffffff>>x`
/// rejected, `100u>>x` retyped) where naga takes the consumer's type.
pub(super) fn binary_site(
    view: &dyn Positions,
    op: naga::BinaryOperator,
    slot: usize,
    eff_l: naga::Handle<naga::Expression>,
    eff_r: naga::Handle<naga::Expression>,
    zero_l: bool,
    zero_r: bool,
) -> LiteralSite {
    if slot != 0 {
        // A half or wide literal beside an abstract text pins the pair's type itself; bare, it
        // would leave the pair abstract and the left would print concrete instead.
        return if is_arithmetic_op(op)
            && inline_literal(view, eff_l).is_none()
            && (zero_l || view.may_print_abstract(eff_l))
            && inline_literal(view, eff_r).is_some_and(literal_needs_typed_form_outside_constructor)
        {
            LiteralSite::Typed
        } else {
            LiteralSite::Default
        };
    }
    let shift = matches!(
        op,
        naga::BinaryOperator::ShiftLeft | naga::BinaryOperator::ShiftRight
    );
    if let (Some(l), Some(r)) = (inline_literal(view, eff_l), inline_literal(view, eff_r)) {
        return if literal_pair_types_left(op, l, r, view.precision()) {
            LiteralSite::Typed
        } else if shift {
            LiteralSite::Open
        } else {
            LiteralSite::Default
        };
    }
    if is_arithmetic_op(op)
        && (zero_l || view.may_print_abstract(eff_l))
        && (zero_r || view.may_print_abstract(eff_r))
    {
        LiteralSite::Typed
    } else if shift {
        LiteralSite::Open
    } else {
        LiteralSite::Default
    }
}

/// The scalar a statement position types its literal as where naga's lowerer gives no expected
/// type (`rayQueryGenerateIntersection`'s `hit_t`, a subgroup operand), where a bare `1` would
/// concretize to i32: [`stmt_site`]'s `Hinted`, and what the emitter hints the expression with.
pub(super) fn stmt_hint(
    view: &dyn Positions,
    stmt: &naga::Statement,
    slot: usize,
) -> Option<naga::Scalar> {
    use naga::Statement as S;
    let scalar_of = |h| match *view.inner(h) {
        naga::TypeInner::Scalar(s) => Some(s),
        naga::TypeInner::Vector { scalar, .. } => Some(scalar),
        _ => None,
    };
    match *stmt {
        S::SubgroupCollectiveOperation { result, .. } if slot == 0 => scalar_of(result),
        S::SubgroupGather { result, .. } => match slot {
            0 => scalar_of(result),
            _ => Some(naga::Scalar::U32),
        },
        S::RayQuery {
            fun: naga::RayQueryFunction::GenerateIntersection { .. },
            ..
        } => Some(naga::Scalar::F32),
        _ => None,
    }
}

/// The site of the literal in `slot` of `stmt` ([`for_each_stmt_literal_slot`]'s numbering);
/// `first_store` says a `Store` declares its deferred local (`var X = <lit>;`), which types like
/// a switch selector: by the bare default. The emitter's statement sites name their site
/// directly, having the fields, not the statement.
pub(super) fn stmt_site(
    view: &dyn Positions,
    stmt: &naga::Statement,
    slot: usize,
    first_store: bool,
) -> LiteralSite {
    use naga::Statement as S;
    match *stmt {
        // The first store declares the local, so a zero value is its zero-init.
        S::Store { value, .. } if first_store => {
            if crate::passes::load_dedup::is_zero_init(view.arena(), value) {
                LiteralSite::Elided
            } else {
                LiteralSite::Open
            }
        }
        // Case labels carry their suffix (`case 0u`): `switch 0{case 0u:..}` fails naga.
        S::Switch { .. } => LiteralSite::Open,
        // naga's lowerer converts no abstract token here ("Image atomic value is invalid").
        S::ImageAtomic { .. } => LiteralSite::Typed,
        _ => match stmt_hint(view, stmt, slot) {
            Some(scalar) => LiteralSite::Hinted(scalar),
            None => LiteralSite::Default,
        },
    }
}

/// The children of `parent` a [`site`] other than `Default` can apply to, with their slots.
pub(super) fn for_each_literal_slot(
    parent: &naga::Expression,
    visit: &mut dyn FnMut(usize, naga::Handle<naga::Expression>),
) {
    use naga::Expression as E;
    match *parent {
        E::Compose { ref components, .. } => {
            for (i, &c) in components.iter().enumerate() {
                visit(i, c);
            }
        }
        E::Splat { value, .. } => visit(0, value),
        E::Binary { left, right, .. } => {
            visit(0, left);
            visit(1, right);
        }
        E::Select {
            condition,
            accept,
            reject,
        } => {
            visit(0, condition);
            visit(1, accept);
            visit(2, reject);
        }
        E::Derivative { expr, .. } => visit(0, expr),
        E::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            for (i, a) in [Some(arg), arg1, arg2, arg3].into_iter().enumerate() {
                if let Some(a) = a {
                    visit(i, a);
                }
            }
        }
        E::As { expr, .. } | E::Bitcast { expr, .. } => visit(0, expr),
        E::Access { base, index } => {
            visit(0, base);
            visit(1, index);
        }
        _ => {}
    }
}

/// The operands of `stmt` a [`stmt_site`] other than `Default` can apply to, with their slots.
pub(super) fn for_each_stmt_literal_slot(
    stmt: &naga::Statement,
    visit: &mut dyn FnMut(usize, naga::Handle<naga::Expression>),
) {
    use naga::Statement as S;
    match *stmt {
        S::Store { value, .. } => visit(1, value),
        S::Switch { selector, .. } => visit(0, selector),
        S::ImageAtomic { value, .. } => visit(0, value),
        S::SubgroupCollectiveOperation { argument, .. } => visit(0, argument),
        S::SubgroupGather {
            ref mode, argument, ..
        } => {
            visit(0, argument);
            if let Some(index) = gather_index(mode) {
                visit(1, index);
            }
        }
        S::RayQuery {
            fun: naga::RayQueryFunction::GenerateIntersection { hit_t },
            ..
        } => visit(0, hit_t),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::Literal as L;

    #[test]
    fn typed_form_is_needed_exactly_for_half_and_wide_literals() {
        assert!(literal_needs_typed_form_outside_constructor(L::F16(
            half::f16::from_f32(0.5)
        )));
        assert!(literal_needs_typed_form_outside_constructor(L::F64(0.5)));
        assert!(literal_needs_typed_form_outside_constructor(L::I64(7)));
        assert!(literal_needs_typed_form_outside_constructor(L::U64(7)));
        assert!(!literal_needs_typed_form_outside_constructor(L::I32(7)));
        assert!(!literal_needs_typed_form_outside_constructor(L::U32(7)));
        assert!(!literal_needs_typed_form_outside_constructor(L::F32(0.5)));
        assert!(!literal_needs_typed_form_outside_constructor(L::Bool(true)));
        assert!(!literal_needs_typed_form_outside_constructor(
            L::AbstractInt(7)
        ));
        assert!(!literal_needs_typed_form_outside_constructor(
            L::AbstractFloat(0.5)
        ));
    }

    #[test]
    fn bare_form_pins_i32_and_float_shaped_f32_only() {
        let precision = FloatPrecision::default();
        let pins = |lit, scalar| literal_bare_form_pins_scalar(lit, scalar, &precision);
        assert!(pins(L::I32(1), naga::Scalar::I32));
        assert!(!pins(L::U32(1), naga::Scalar::U32));
        assert!(pins(L::F32(0.5), naga::Scalar::F32));
        assert!(!pins(L::F32(1.0), naga::Scalar::F32));
        assert!(!pins(L::F32(-2.0), naga::Scalar::F32));
        assert!(pins(L::F32(1e10), naga::Scalar::F32));
        assert!(!pins(L::I32(1), naga::Scalar::F32));
    }

    #[test]
    fn an_open_site_spells_by_the_bare_default() {
        let precision = FloatPrecision::default();
        let open = LiteralSite::Open;
        assert!(open.bare(L::I32(5), &precision) && open.takes_name(L::I32(5), &precision));
        assert!(!open.bare(L::U32(5), &precision) && !open.takes_name(L::U32(5), &precision));
        assert!(open.bare(L::F32(0.5), &precision));
        assert!(!open.bare(L::F32(1.0), &precision));
        assert!(!open.bare(L::F32(-0.0), &precision));
        // A wide literal's name is concrete, its bare token is not.
        assert!(open.takes_name(L::I64(5), &precision) && !open.bare(L::I64(5), &precision));
        assert!(!LiteralSite::Typed.takes_name(L::I32(5), &precision));
        assert!(LiteralSite::Default.takes_name(L::I64(5), &precision));
        assert!(LiteralSite::Lane.bare(L::I64(5), &precision));
    }

    #[test]
    fn a_converting_site_drops_the_suffix_of_an_integer_shaped_half_or_wide_literal() {
        let precision = FloatPrecision::default();
        let bare = |lit| LiteralSite::Default.bare(lit, &precision);
        let h = |v: f32| L::F16(half::f16::from_f32(v));
        assert!(bare(h(1.0)) && bare(h(-1.0)) && bare(h(2048.0)) && bare(h(0.0)));
        assert!(!bare(h(1.5)) && !bare(h(-0.0)) && !bare(h(10000.0)));
        assert!(bare(L::F64(2.0)) && !bare(L::F64(0.5)) && !bare(L::F64(1e20)));
        assert!(bare(L::I64(-3)) && !bare(L::I64(i64::MIN)));
        assert!(bare(L::U64(7)) && !bare(L::U64(u64::MAX)));
        // Its name stays concrete, and an open position keeps the suffix.
        assert!(LiteralSite::Default.takes_name(h(1.0), &precision));
        assert!(!LiteralSite::Open.bare(h(1.0), &precision));
        // A half pair types its left, converting the right.
        assert!(literal_pair_types_left(
            naga::BinaryOperator::Add,
            h(1.0),
            h(2.0),
            &precision
        ));
    }

    #[test]
    fn a_hint_retypes_integers_in_range_and_keeps_a_float_typed() {
        let precision = FloatPrecision::default();
        let u = LiteralSite::Hinted(naga::Scalar::U32);
        assert!(!u.takes_name(L::I32(5), &precision));
        assert_eq!(hint_retypes(L::I32(5), naga::Scalar::U32), Some(L::U32(5)));
        assert_eq!(hint_retypes(L::I32(-5), naga::Scalar::U32), None);
        assert!(u.takes_name(L::I32(-5), &precision));
        assert_eq!(
            hint_retypes(L::F32(1.0), naga::Scalar::F32),
            Some(L::F32(1.0))
        );
        assert_eq!(hint_retypes(L::F32(1.0), naga::Scalar::U32), None);
    }
}
