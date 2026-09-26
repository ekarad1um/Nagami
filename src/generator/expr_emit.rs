//! Expression emitters. `emit_expr_uncached_into` renders every [`naga::Expression`] variant and
//! hosts the size rewrites (splat elision, swizzle collapse, extracted-literal substitution,
//! parenthesis minimisation). Each emitter appends to the sink it is handed, so a render allocates
//! no string per node; the `String` forms serve text that is priced or kept apart from the output.

use crate::error::Error;
use crate::passes::expr_util::{Zero, literal_bit_eq, zero_of};

use super::core::{FunctionCtx, Generator};
use super::literal_site::{
    LiteralSite, Positions, compose_lane_keeps_suffix, hint_retypes, inline_literal,
    literal_bare_form_changes_type, literal_bare_form_pins_scalar, literal_pair_types_left,
    literal_vector_lane, unnamed_constant_literal,
};
use super::syntax::{
    expression_kind, literal_extract_key, literal_to_wgsl, literal_to_wgsl_bare, math_name,
    scalar_zero, type_inner_kind, type_inner_name, type_resolution_name,
};

/// [`Positions`] over a render: the names bound so far and the emitter's abstract-text rule.
pub(super) struct Rendered<'g, 'a, 'm, 'c> {
    generator: &'g Generator<'a>,
    ctx: &'c FunctionCtx<'a, 'm>,
}

impl Positions for Rendered<'_, '_, '_, '_> {
    fn module(&self) -> &naga::Module {
        self.generator.module
    }
    fn arena(&self) -> &naga::Arena<naga::Expression> {
        self.ctx.exprs
    }
    fn precision(&self) -> &crate::config::FloatPrecision {
        &self.generator.options.float_precision
    }
    fn inner(&self, h: naga::Handle<naga::Expression>) -> &naga::TypeInner {
        self.ctx.ty(h).inner_with(&self.generator.module.types)
    }
    fn bound(&self, h: naga::Handle<naga::Expression>) -> bool {
        self.ctx.expr_names.contains_key(h)
    }
    fn may_print_abstract(&self, h: naga::Handle<naga::Expression>) -> bool {
        self.generator.may_print_abstract(h, self.ctx)
    }
}

/// A builtin WGSL declares over concrete types only (bit counts and fields, packing,
/// `quantizeToF16`): its result never types abstract.
fn concrete_only_builtin(fun: naga::MathFunction) -> bool {
    use naga::MathFunction as M;
    matches!(
        fun,
        M::CountTrailingZeros
            | M::CountLeadingZeros
            | M::CountOneBits
            | M::ReverseBits
            | M::ExtractBits
            | M::InsertBits
            | M::FirstTrailingBit
            | M::FirstLeadingBit
            | M::Pack4x8snorm
            | M::Pack4x8unorm
            | M::Pack2x16snorm
            | M::Pack2x16unorm
            | M::Pack2x16float
            | M::Pack4xI8
            | M::Pack4xU8
            | M::Pack4xI8Clamp
            | M::Pack4xU8Clamp
            | M::Unpack4x8snorm
            | M::Unpack4x8unorm
            | M::Unpack2x16snorm
            | M::Unpack2x16unorm
            | M::Unpack2x16float
            | M::Unpack4xI8
            | M::Unpack4xU8
            | M::Dot4I8Packed
            | M::Dot4U8Packed
            | M::QuantizeToF16
    )
}

/// The zero literal of `scalar`, for the widths WGSL spells.
fn scalar_zero_literal(scalar: naga::Scalar) -> Option<naga::Literal> {
    use naga::Literal as L;
    use naga::ScalarKind as K;
    Some(match (scalar.kind, scalar.width) {
        (K::Bool, _) => L::Bool(false),
        (K::Sint, 4) => L::I32(0),
        (K::Sint, 8) => L::I64(0),
        (K::Uint, 4) => L::U32(0),
        (K::Uint, 8) => L::U64(0),
        (K::Float, 2) => L::F16(half::f16::ZERO),
        (K::Float, 4) => L::F32(0.0),
        (K::Float, 8) => L::F64(0.0),
        _ => return None,
    })
}

/// The only literals the const vector narrowing fold takes.
pub(super) fn literal_is_width8(l: naga::Literal) -> bool {
    matches!(
        l,
        naga::Literal::F64(_) | naga::Literal::U64(_) | naga::Literal::I64(_)
    )
}

impl<'a> Generator<'a> {
    /// Whether `handle` renders a top-level bare `<`: an uncached `Less`, or an uncached `&&`/`||`
    /// whose right spine ends in one (`x&&a<b`). WGSL's template-list scanner pairs it with a
    /// later argument's top-level `>` (`f(a<b,c>d)` scans as the template `a<b,c>` applied to `d`)
    /// and strict parsers reject the file, so every argument but the last, whose `)` discards the
    /// candidate, is wrapped. `<=`/`<<` open no candidate; no other root renders a top-level `<`.
    fn renders_as_bare_less(
        &self,
        handle: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        if ctx.expr_names.contains_key(handle) {
            return false;
        }
        match &ctx.exprs[handle] {
            naga::Expression::Binary {
                op: naga::BinaryOperator::Less,
                ..
            } => true,
            naga::Expression::Binary {
                op: naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::LogicalOr,
                right,
                ..
            } => self.renders_as_bare_less(*right, ctx),
            _ => false,
        }
    }

    pub(super) fn emit_call(
        &self,
        function: naga::Handle<naga::Function>,
        arguments: &[naga::Handle<naga::Expression>],
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        let mut out = String::new();
        self.emit_call_into(function, arguments, ctx, &mut out)?;
        Ok(out)
    }

    /// `name(args)`, with `&` on a pointer parameter's argument unless that is a forwarded pointer
    /// parameter: a variable or access chain is a reference, not a pointer value.
    pub(super) fn emit_call_into(
        &self,
        function: naga::Handle<naga::Function>,
        arguments: &[naga::Handle<naga::Expression>],
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        let sep = self.comma_sep();
        let callee = &self.module.functions[function];
        out.push_str(&self.function_names[function.index()]);
        out.push('(');
        for (i, arg) in arguments.iter().enumerate() {
            if i > 0 {
                out.push_str(sep);
            }
            let needs_ref = if let Some(param) = callee.arguments.get(i) {
                matches!(
                    self.module.types[param.ty].inner,
                    naga::TypeInner::Pointer { .. }
                ) && !matches!(
                    ctx.exprs[*arg],
                    naga::Expression::FunctionArgument(idx)
                    if matches!(
                        self.module.types[ctx.func.arguments[idx as usize].ty].inner,
                        naga::TypeInner::Pointer { .. }
                    )
                )
            } else {
                false
            };
            if needs_ref {
                out.push('&');
            }
            let wrap = i + 1 < arguments.len() && self.renders_as_bare_less(*arg, ctx);
            if wrap {
                out.push('(');
            }
            self.emit_expr_into(*arg, ctx, out)?;
            if wrap {
                out.push(')');
            }
        }
        out.push(')');
        Ok(())
    }

    /// Shortest negation of `cond`: a comparison flips its operator except an ordered float one
    /// (`!(x<y)` and `x>=y` differ under NaN), `!!x` is `x`, anything else `!expr`.
    pub(super) fn emit_negated_condition_into(
        &self,
        cond: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        use naga::Expression as E;

        if let Some(name) = ctx.expr_names.get(cond) {
            out.push('!');
            out.push_str(name);
            return Ok(());
        }

        match &ctx.exprs[cond] {
            E::Binary { op, left, right } => {
                if let Some(flipped) = flip_comparison(*op) {
                    let is_ordered = matches!(
                        op,
                        naga::BinaryOperator::Less
                            | naga::BinaryOperator::LessEqual
                            | naga::BinaryOperator::Greater
                            | naga::BinaryOperator::GreaterEqual
                    );
                    let is_float = is_ordered
                        && ctx.ty(*left).inner_with(&self.module.types).scalar_kind()
                            == Some(naga::ScalarKind::Float);
                    if !is_float {
                        let left = *left;
                        let right = *right;
                        let op_str = binary_op_str(flipped);
                        let sp = self.bin_op_sep();
                        let arena = &ctx.exprs;
                        let lc = ctx.expr_names.contains_key(left);
                        let rc = ctx.expr_names.contains_key(right);
                        let wrap_l = child_needs_parens(left, arena, flipped, false, lc);
                        let wrap_r = child_needs_parens(right, arena, flipped, true, rc);
                        ctx.wrapped_operands(
                            left,
                            child_needs_parens(left, arena, flipped, false, false),
                            right,
                            child_needs_parens(right, arena, flipped, true, false),
                        );
                        return self.push_binary(
                            out,
                            ctx,
                            Operand::Value(left),
                            Operand::Value(right),
                            op_str,
                            sp,
                            wrap_l,
                            wrap_r,
                            false,
                        );
                    }
                }
            }
            E::Unary {
                op: naga::UnaryOperator::LogicalNot,
                expr,
            } => {
                return self.emit_expr_into(*expr, ctx, out);
            }
            _ => {}
        }

        // Of what a condition can be, only a `Binary` binds looser than `!`.
        out.push('!');
        let wrap = matches!(ctx.exprs[cond], E::Binary { .. });
        if wrap {
            out.push('(');
        }
        self.emit_expr_into(cond, ctx, out)?;
        if wrap {
            out.push(')');
        }
        Ok(())
    }

    /// The variable's name, counted as a rendering: a place bypasses `emit_expr_into`.
    fn push_variable_name(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) {
        ctx.rendered(expr);
        match &ctx.exprs[expr] {
            naga::Expression::GlobalVariable(h) => out.push_str(&self.global_names[h.index()]),
            naga::Expression::LocalVariable(h) => out.push_str(&ctx.local_names[h]),
            _ => unreachable!("a variable"),
        }
    }

    /// `expr` as a place; a root other than a variable or access chain renders `*expr`.
    pub(super) fn emit_lvalue_into(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        use naga::Expression as E;
        match &ctx.exprs[expr] {
            E::GlobalVariable(_) | E::LocalVariable(_) => self.push_variable_name(expr, ctx, out),
            E::Access { base, index } => {
                self.emit_lvalue_or_value_into(*base, ctx, out)?;
                self.push_access_into(*base, *index, ctx, out)?;
            }
            E::AccessIndex { base, index } => {
                self.emit_lvalue_or_value_into(*base, ctx, out)?;
                self.push_access_index(out, *base, *index, ctx);
            }
            _ => {
                out.push('*');
                self.emit_expr_into(expr, ctx, out)?;
            }
        }
        Ok(())
    }

    /// An access chain's base: place form for a variable or chain, value form otherwise.
    fn emit_lvalue_or_value_into(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        use naga::Expression as E;
        match &ctx.exprs[expr] {
            E::GlobalVariable(_) | E::LocalVariable(_) => self.push_variable_name(expr, ctx, out),
            E::Access { .. } | E::AccessIndex { .. } => self.emit_lvalue_into(expr, ctx, out)?,
            // A pointer parameter is a value, not a reference: the chain roots at `(*p)`.
            _ if self.pointer_is_ptr_value(expr, ctx) => {
                out.push_str("(*");
                self.emit_expr_into(expr, ctx, out)?;
                out.push(')');
            }
            _ => self.emit_expr_into(expr, ctx, out)?,
        }
        Ok(())
    }

    pub(super) fn emit_expr(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        let mut out = String::new();
        self.emit_expr_into(expr, ctx, &mut out)?;
        Ok(out)
    }

    /// `expr`'s value text; a bound expression renders as its name.
    pub(super) fn emit_expr_into(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        if let Some(name) = ctx.expr_names.get(expr) {
            out.push_str(name);
            ctx.rendered(expr);
            return Ok(());
        }
        self.emit_expr_uncached_into(expr, ctx, out)
    }

    /// A ray-query builtin's `query`: a `ray_query` local takes `&`; the only other producer, a
    /// pointer parameter, is one already (no composite holds a `ray_query`, so no access chain).
    fn emit_ray_query_arg_into(
        &self,
        query: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        if matches!(ctx.exprs[query], naga::Expression::LocalVariable(_)) {
            out.push('&');
        }
        self.emit_expr_into(query, ctx, out)
    }

    pub(super) fn emit_constructor_arg(
        &self,
        arg: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        let mut out = String::new();
        self.emit_constructor_arg_into(arg, ctx, &mut out)?;
        Ok(out)
    }

    /// A `Compose`/`Splat` component: a literal renders bare (the constructor pins its type), a
    /// top-level `<` takes the template-list wrap.
    pub(super) fn emit_constructor_arg_into(
        &self,
        arg: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        if !ctx.expr_names.contains_key(arg) {
            if let naga::Expression::Literal(lit) = ctx.exprs[arg] {
                self.push_literal_at(lit, LiteralSite::Lane, out);
                return Ok(());
            }
            // Template-list guard; the `<=` wrap is redundant but harmless.
            if self.renders_as_bare_less(arg, ctx)
                || matches!(
                    &ctx.exprs[arg],
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::LessEqual,
                        ..
                    }
                )
            {
                out.push('(');
                self.emit_expr_uncached_into(arg, ctx, out)?;
                ctx.wrapped(arg);
                out.push(')');
                return Ok(());
            }
            // An identity-swizzle `Compose` collapses to its base, bare: nothing is appended to an
            // argument, so an operator base needs no postfix parens (`mat3x3(l*m,..)`).
            if let Some(base) = self.compose_identity_collapse_base(arg, ctx) {
                if self.pointer_is_ptr_value(base, ctx) {
                    out.push_str("(*");
                    self.emit_expr_into(base, ctx, out)?;
                    out.push(')');
                    return Ok(());
                }
                // Template-list guard.
                let wrap = !ctx.expr_names.contains_key(base)
                    && matches!(
                        ctx.exprs[base],
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less | naga::BinaryOperator::LessEqual,
                            ..
                        }
                    );
                if wrap {
                    out.push('(');
                }
                self.emit_expr_into(base, ctx, out)?;
                if wrap {
                    ctx.wrapped(base);
                    out.push(')');
                }
                return Ok(());
            }
        }
        self.emit_expr_into(arg, ctx, out)
    }

    /// The scalar an uncached `Splat` or splat `Compose` elides to under a scalar-vector arithmetic
    /// overload; the caller keeps the other operand a vector or the result type changes.
    pub(super) fn try_splat_scalar(
        &self,
        handle: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<naga::Handle<naga::Expression>> {
        if ctx.expr_names.contains_key(handle) {
            return None;
        }
        let arena = &ctx.exprs;
        match &arena[handle] {
            naga::Expression::Splat { value, .. } => Some(*value),
            naga::Expression::Compose { ty, components } => {
                // One scalar per lane: `vec4(v2,v2)` passes `compose_is_splat` too.
                let is_splat =
                    matches!(
                        self.module.types[*ty].inner,
                        naga::TypeInner::Vector { size, .. }
                            if components.len() == size as usize
                                && components.len() > 1
                    ) && compose_is_splat(components, arena, &|c| ctx.expr_names.contains_key(c));
                if is_splat { Some(components[0]) } else { None }
            }
            _ => None,
        }
    }

    /// [`Self::try_splat_scalar`] plus an uncached zero vector, which elides to the bare `0`
    /// (`e+0`), the splat of the same zero.
    fn splat_elision(
        &self,
        handle: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<Elided> {
        if let Some(scalar) = self.try_splat_scalar(handle, ctx) {
            return Some(Elided::Scalar(scalar));
        }
        let zero_vector = !ctx.expr_names.contains_key(handle)
            && matches!(ctx.exprs[handle], naga::Expression::ZeroValue(ty)
                if matches!(self.module.types[ty].inner, naga::TypeInner::Vector { .. }));
        zero_vector.then_some(Elided::Zero)
    }

    /// Base of a postfix `.member`/`[index]`/`.xyzw`: a `Binary` or `Unary` base is parenthesised
    /// (`a-b.x` parses as `a-(b.x)`), and so is a `Select`, whose call syntax would not need it
    /// (the `paren_uses` census counts the same wrap).
    fn emit_postfix_base_into(
        &self,
        base: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        // A pointer parameter does not auto-deref like a reference: naga accepts `p.x`, tint/Dawn
        // reject it. Checked before the cached path, since the parameter renders by name.
        if self.pointer_is_ptr_value(base, ctx) {
            out.push_str("(*");
            self.emit_expr_into(base, ctx, out)?;
            out.push(')');
            return Ok(());
        }
        let needs_parens = matches!(
            ctx.exprs[base],
            naga::Expression::Binary { .. }
                | naga::Expression::Unary { .. }
                | naga::Expression::Select { .. }
        );
        if needs_parens {
            ctx.wrapped(base);
        }
        if ctx.expr_names.contains_key(base) {
            return self.emit_expr_into(base, ctx, out);
        }
        if needs_parens {
            out.push('(');
            self.emit_expr_into(base, ctx, out)?;
            out.push(')');
            return Ok(());
        }
        let start = out.len();
        self.emit_expr_into(base, ctx, out)?;
        // An inlined `Load` through a pointer parameter renders `*p`, and `*p.f` parses `*(p.f)`.
        if out.as_bytes().get(start) == Some(&b'*') {
            out.insert(start, '(');
            out.push(')');
        }
        Ok(())
    }

    // MARK: Expression dispatch

    pub(super) fn emit_expr_uncached(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        let mut out = String::new();
        self.emit_expr_uncached_into(expr, ctx, &mut out)?;
        Ok(out)
    }

    /// `expr` rendered past any binding. An arm that reacts to an operand's text (a leading `-` or
    /// `*`) inspects what it appended and inserts before it; one weighing two spellings renders the
    /// challenger apart and swaps it in when shorter.
    pub(super) fn emit_expr_uncached_into(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        use naga::Expression as E;

        ctx.rendered(expr);
        let node = &ctx.exprs[expr];
        match node {
            E::Literal(lit) => self.push_literal_at(*lit, LiteralSite::Default, out),
            E::Constant(h) => {
                let c = &self.module.constants[*h];
                if c.name.is_some() {
                    out.push_str(&self.constant_names[h.index()]);
                } else if let Some(lit) = unnamed_constant_literal(self.module, *h) {
                    // Not typed as a declaration's root.
                    self.push_literal_at(lit, LiteralSite::Default, out);
                } else {
                    // Under its own context, a constructor it spells escapes the alias plan's
                    // count: an under-count, which can only forgo an alias.
                    out.push_str(&self.emit_global_expr_in(
                        c.init,
                        false,
                        &mut self.module_ctx(),
                    )?);
                }
            }
            E::Override(h) => out.push_str(&self.override_names[h.index()]),
            E::ZeroValue(ty) => self.zero_value_into(*ty, ctx, out)?,
            E::Compose { ty, components } => 'compose: {
                // All-zero vector/matrix -> `vec2f()` only when inlined: naga re-parses it as a
                // `ZeroValue`, which no `Emit` binds, so a bound one would re-inline at every use
                // on each round trip, where `vec2f(0)` stays bindable. Strict `+0` only.
                if ctx.ref_counts[expr.index()] <= 1
                    && matches!(
                        self.module.types[*ty].inner,
                        naga::TypeInner::Vector { .. } | naga::TypeInner::Matrix { .. }
                    )
                    && components.iter().all(|&c| {
                        compose_is_all_zero(c, ctx.exprs, &|c| ctx.expr_names.contains_key(c))
                    })
                {
                    self.zero_value_into(*ty, ctx, out)?;
                    break 'compose;
                }

                if matches!(self.module.types[*ty].inner, naga::TypeInner::Vector { .. })
                    && self.try_compose_as_full_swizzle(components, ctx, out)?
                {
                    break 'compose;
                }

                // A constant naga would mis-read nested (`flat_composes`) spells scalar lanes: no
                // nested vector, swizzle run or sub-vector splat.
                let evaluated =
                    matches!(self.module.types[*ty].inner, naga::TypeInner::Vector { .. })
                        && ctx.flat_composes[expr.index()] != 0;
                if evaluated && self.emit_flat_const_compose(expr, *ty, components, ctx, out)? {
                    break 'compose;
                }

                let start = out.len();
                // The spellings below are tried in turn and the shorter kept;
                // the counts of a dropped one go with it.
                let mut kept = (ctx.mark(), 0);
                // A pinned root must spell its type; both elisions infer it.
                let pinned = ctx.pinned_root == Some(expr);
                let (ctor_name, mut unaliased) = if pinned {
                    (self.type_ref(*ty)?, self.type_spelled_len(*ty))
                } else {
                    self.vector_ctor_name(*ty, components, ctx)?
                };
                // `array(..)` when shorter; the alias plan hears what the site spells without one.
                let (array_pins, plain_pins) = if !pinned && ctx.elide_array_ctor {
                    self.array_ctor_pins(*ty, components, ctx)
                } else {
                    (false, false)
                };
                if array_pins && "array".len() < ctor_name.len() {
                    out.push_str("array");
                } else {
                    out.push_str(&ctor_name);
                }
                if array_pins {
                    unaliased = unaliased.min("array".len());
                }
                // The plain rule's `array(` spells no element type: no nested use.
                if plain_pins {
                    ctx.note_type(*ty, unaliased, unaliased == self.type_spelled_len(*ty));
                } else {
                    self.note_type_use(*ty, unaliased, ctx);
                }
                out.push('(');
                let is_splat = matches!(
                    self.module.types[*ty].inner,
                    naga::TypeInner::Vector { size, .. }
                        if components.len() == size as usize
                            && components.len() > 1
                ) && compose_is_splat(components, ctx.exprs, &|c| {
                    ctx.expr_names.contains_key(c)
                });
                if is_splat {
                    self.emit_constructor_arg_into(components[0], ctx, out)?;
                } else if !evaluated
                    && matches!(self.module.types[*ty].inner, naga::TypeInner::Vector { .. })
                    && self.emit_compose_grouped(out, components, ctx)?
                {
                    // Grouped swizzle runs already written.
                } else {
                    let sep = self.comma_sep();
                    for (i, c) in components.iter().enumerate() {
                        if i > 0 {
                            out.push_str(sep);
                        }
                        self.emit_constructor_arg_into(*c, ctx, out)?;
                    }
                }
                out.push(')');
                kept.1 = ctx.mark();
                // A matrix of scalar columns may also print flat (`mat2x2f(a,b,c,d)`).
                if let Some(flat) =
                    matrix_flatten_scalars(*ty, components, &self.module.types, ctx.exprs, &|c| {
                        ctx.expr_names.contains_key(c)
                    })
                {
                    let mark = ctx.mark();
                    let (mut sf, unaliased) = self.vector_ctor_name(*ty, components, ctx)?;
                    self.note_type_use(*ty, unaliased, ctx);
                    self.push_flat_lanes(&flat, naga::ScalarKind::Float, ctx, &mut sf)?;
                    if sf.len() < out.len() - start {
                        ctx.discard_range(kept.0, kept.1);
                        out.truncate(start);
                        out.push_str(&sf);
                        kept = (mark, ctx.mark());
                    } else {
                        ctx.discard_since(mark);
                    }
                }
                if !evaluated {
                    let mark = ctx.mark();
                    match self.try_subsplat_compose(*ty, components, pinned, ctx)? {
                        Some(sub) if sub.len() < out.len() - start => {
                            ctx.discard_range(kept.0, kept.1);
                            out.truncate(start);
                            out.push_str(&sub);
                        }
                        _ => ctx.discard_since(mark),
                    }
                }
            }
            E::Access { base, index } => {
                self.emit_postfix_base_into(*base, ctx, out)?;
                self.push_access_into(*base, *index, ctx, out)?;
            }
            E::AccessIndex { base, index } => {
                self.emit_postfix_base_into(*base, ctx, out)?;
                self.push_access_index(out, *base, *index, ctx);
            }
            E::Splat { size: _, value } => 'splat: {
                // `vec3f()` only when inlined: bound, it re-parses as an unbindable `ZeroValue`.
                if ctx.ref_counts[expr.index()] <= 1
                    && compose_is_all_zero(*value, ctx.exprs, &|c| ctx.expr_names.contains_key(c))
                {
                    out.push_str(&self.expr_type_name(expr, ctx)?);
                    out.push_str("()");
                    break 'splat;
                }
                // `vec4(x)` re-parses as this `Splat`, its lane pinning the scalar; a pinned root
                // (a `const` initializer, a conversion operand) spells its type.
                let target_ty = if ctx.pinned_root == Some(expr) {
                    self.expr_type_name(expr, ctx)?
                } else {
                    self.splat_ctor_name(expr, *value, ctx)?
                };
                out.push_str(&target_ty);
                out.push('(');
                self.emit_constructor_arg_into(*value, ctx, out)?;
                out.push(')');
            }
            E::Swizzle {
                size,
                vector,
                pattern,
            } => 'swizzle: {
                let n = *size as u8 as usize;
                // An identity swizzle over an `n`-lane base prints the base alone, unless the
                // postfix path would wrap it: the parent parenthesised for a postfix `Swizzle`, and
                // eliding a `Select` would drift to a parenthesised re-parse.
                let is_identity = pattern[..n].iter().enumerate().all(|(i, c)| {
                    let idx = match c {
                        naga::SwizzleComponent::X => 0,
                        naga::SwizzleComponent::Y => 1,
                        naga::SwizzleComponent::Z => 2,
                        naga::SwizzleComponent::W => 3,
                    };
                    idx == i
                });
                let base_is_full = match ctx.ty(*vector).inner_with(&self.module.types) {
                    naga::TypeInner::Vector { size: bs, .. } => *bs as u8 as usize == n,
                    _ => false,
                };
                let base_paren_free = !matches!(
                    ctx.exprs[*vector],
                    naga::Expression::Binary { .. }
                        | naga::Expression::Unary { .. }
                        | naga::Expression::Select { .. }
                );
                if is_identity && base_is_full && base_paren_free {
                    self.emit_expr_into(*vector, ctx, out)?;
                    break 'swizzle;
                }

                self.emit_postfix_base_into(*vector, ctx, out)?;
                out.push('.');
                for c in &pattern[..n] {
                    out.push(match c {
                        naga::SwizzleComponent::X => 'x',
                        naga::SwizzleComponent::Y => 'y',
                        naga::SwizzleComponent::Z => 'z',
                        naga::SwizzleComponent::W => 'w',
                    });
                }
            }
            E::FunctionArgument(i) => out.push_str(&ctx.argument_names[*i as usize]),
            E::GlobalVariable(h) => out.push_str(&self.global_names[h.index()]),
            E::LocalVariable(h) => out.push_str(&ctx.local_names[h]),
            E::Load { pointer } => {
                // naga lowers `atomicLoad(&p)` and a plain read of `atomic<T>` alike; tint/Dawn
                // reject the plain read.
                if self.atomic_scalar_for_expr(*pointer, ctx).is_some() {
                    out.push_str("atomicLoad(");
                    self.emit_pointer_operand_into(*pointer, ctx, out)?;
                    out.push(')');
                } else {
                    self.emit_lvalue_into(*pointer, ctx, out)?;
                }
            }
            E::ImageSample {
                image,
                sampler,
                gather,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                clamp_to_edge,
            } => {
                let sep = self.comma_sep();

                if let Some(component) = gather {
                    let suffix = if depth_ref.is_some() { "Compare" } else { "" };
                    out.push_str("textureGather");
                    out.push_str(suffix);
                    out.push('(');
                    // Only a non-depth gather takes the leading component index.
                    if depth_ref.is_none() {
                        let is_depth = matches!(
                            ctx.ty(*image).inner_with(&self.module.types),
                            naga::TypeInner::Image {
                                class: naga::ImageClass::Depth { .. },
                                ..
                            }
                        );
                        if !is_depth {
                            out.push_str(&(*component as u8).to_string());
                            out.push_str(sep);
                        }
                    }
                    self.emit_expr_into(*image, ctx, out)?;
                    out.push_str(sep);
                    self.emit_expr_into(*sampler, ctx, out)?;
                    out.push_str(sep);
                    self.emit_expr_into(*coordinate, ctx, out)?;
                    if let Some(ai) = array_index {
                        out.push_str(sep);
                        self.emit_expr_into(*ai, ctx, out)?;
                    }
                    if let Some(dr) = depth_ref {
                        out.push_str(sep);
                        self.emit_expr_into(*dr, ctx, out)?;
                    }
                    if let Some(off) = offset {
                        out.push_str(sep);
                        self.emit_expr_into(*off, ctx, out)?;
                    }
                    out.push(')');
                } else {
                    let fn_name = match (depth_ref.is_some(), level, clamp_to_edge) {
                        (false, naga::SampleLevel::Zero, true) => "textureSampleBaseClampToEdge",
                        (false, naga::SampleLevel::Auto, _) => "textureSample",
                        (false, naga::SampleLevel::Zero, _) => "textureSampleLevel",
                        (false, naga::SampleLevel::Exact(_), _) => "textureSampleLevel",
                        (false, naga::SampleLevel::Bias(_), _) => "textureSampleBias",
                        (false, naga::SampleLevel::Gradient { .. }, _) => "textureSampleGrad",
                        (true, naga::SampleLevel::Auto, _) => "textureSampleCompare",
                        // Any other depth level is naga's `InvalidDepthSampleLevel`.
                        (true, naga::SampleLevel::Zero, _) => "textureSampleCompareLevel",
                        _ => {
                            return Err(Error::Emit(format!(
                                "unsupported sampling mode in function '{}'",
                                ctx.display_name,
                            )));
                        }
                    };
                    out.push_str(fn_name);
                    out.push('(');
                    self.emit_expr_into(*image, ctx, out)?;
                    out.push_str(sep);
                    self.emit_expr_into(*sampler, ctx, out)?;
                    out.push_str(sep);
                    self.emit_expr_into(*coordinate, ctx, out)?;
                    if let Some(ai) = array_index {
                        out.push_str(sep);
                        self.emit_expr_into(*ai, ctx, out)?;
                    }
                    if let Some(dr) = depth_ref {
                        out.push_str(sep);
                        self.emit_expr_into(*dr, ctx, out)?;
                    }
                    match level {
                        naga::SampleLevel::Auto => {}
                        naga::SampleLevel::Zero => {
                            // Only `textureSampleLevel` takes the explicit `0`.
                            if !clamp_to_edge && depth_ref.is_none() {
                                out.push_str(sep);
                                out.push('0');
                            }
                        }
                        naga::SampleLevel::Exact(h) => {
                            out.push_str(sep);
                            self.emit_expr_into(*h, ctx, out)?;
                        }
                        naga::SampleLevel::Bias(h) => {
                            out.push_str(sep);
                            self.emit_expr_into(*h, ctx, out)?;
                        }
                        naga::SampleLevel::Gradient { x, y } => {
                            out.push_str(sep);
                            self.emit_expr_into(*x, ctx, out)?;
                            out.push_str(sep);
                            self.emit_expr_into(*y, ctx, out)?;
                        }
                    }
                    if let Some(off) = offset {
                        out.push_str(sep);
                        self.emit_expr_into(*off, ctx, out)?;
                    }
                    out.push(')');
                }
            }
            E::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                let sep = self.comma_sep();
                out.push_str("textureLoad(");
                self.emit_expr_into(*image, ctx, out)?;
                out.push_str(sep);
                self.emit_expr_into(*coordinate, ctx, out)?;
                if let Some(ai) = array_index {
                    out.push_str(sep);
                    self.emit_expr_into(*ai, ctx, out)?;
                }
                if let Some(sample) = sample {
                    out.push_str(sep);
                    self.emit_expr_into(*sample, ctx, out)?;
                } else if let Some(level) = level {
                    out.push_str(sep);
                    self.emit_expr_into(*level, ctx, out)?;
                }
                out.push(')');
            }
            E::ImageQuery { image, query } => {
                let sep = self.comma_sep();
                match query {
                    naga::ImageQuery::Size { level } => {
                        out.push_str("textureDimensions(");
                        self.emit_expr_into(*image, ctx, out)?;
                        if let Some(level) = level {
                            out.push_str(sep);
                            self.emit_expr_into(*level, ctx, out)?;
                        }
                    }
                    naga::ImageQuery::NumLevels => {
                        out.push_str("textureNumLevels(");
                        self.emit_expr_into(*image, ctx, out)?;
                    }
                    naga::ImageQuery::NumLayers => {
                        out.push_str("textureNumLayers(");
                        self.emit_expr_into(*image, ctx, out)?;
                    }
                    naga::ImageQuery::NumSamples => {
                        out.push_str("textureNumSamples(");
                        self.emit_expr_into(*image, ctx, out)?;
                    }
                }
                out.push(')');
            }
            E::Unary { op, expr } => {
                // No comparison flip here, unlike a condition: the paren and template-list guards
                // classify a child by its arena variant, so a `Unary` printing a bare comparison
                // would slip them all (`a<b==c`, tint-rejected).
                let op_str = match op {
                    naga::UnaryOperator::Negate => "-",
                    naga::UnaryOperator::LogicalNot => "!",
                    naga::UnaryOperator::BitwiseNot => "~",
                };
                let cached = ctx.expr_names.contains_key(expr);
                let wrap = unary_child_needs_parens(*expr, ctx.exprs, cached);
                if unary_child_needs_parens(*expr, ctx.exprs, false) {
                    ctx.wrapped(*expr);
                }
                out.push_str(op_str);
                if wrap {
                    out.push('(');
                }
                let start = out.len();
                self.emit_expr_into(*expr, ctx, out)?;
                // A float zero prints `0`, and `-0` re-parses as the abstract-int zero, which has
                // no sign. Abstract floats count: module-scope const-expressions are unconcretised.
                if matches!(op, naga::UnaryOperator::Negate)
                    && &out[start..] == "0"
                    && matches!(
                        ctx.ty(*expr).inner_with(&self.module.types).scalar_kind(),
                        Some(naga::ScalarKind::Float | naga::ScalarKind::AbstractFloat)
                    )
                {
                    out.push('.');
                }
                if wrap {
                    out.push(')');
                } else if matches!(op, naga::UnaryOperator::Negate)
                    && out.as_bytes().get(start) == Some(&b'-')
                {
                    // WGSL reserves `--`: a space is cheaper than parens.
                    out.insert(start, ' ');
                }
            }
            E::Binary { op, left, right } => {
                let op_str = binary_op_str(*op);
                let sp = self.bin_op_sep();
                let arena = &ctx.exprs;
                let lc = ctx.expr_names.contains_key(left);
                let rc = ctx.expr_names.contains_key(right);

                // Splat elision on one side at most: the other must stay a vector.
                let is_arith = is_arithmetic_op(*op);
                let left_scalar = if is_arith {
                    self.splat_elision(*left, ctx)
                } else {
                    None
                };
                let right_scalar = if is_arith {
                    self.splat_elision(*right, ctx)
                } else {
                    None
                };
                let left_is_vec = matches!(
                    ctx.ty(*left).inner_with(&self.module.types),
                    naga::TypeInner::Vector { .. }
                );
                let right_is_vec = matches!(
                    ctx.ty(*right).inner_with(&self.module.types),
                    naga::TypeInner::Vector { .. }
                );
                let (elide_l, elide_r) = match (left_scalar.is_some(), right_scalar.is_some()) {
                    // Both splats: the left one stays as the vector operand.
                    (true, true) => (false, true),
                    (true, false) => (right_is_vec, false),
                    (false, true) => (false, left_is_vec),
                    (false, false) => (false, false),
                };

                // What the text renders: the splat's scalar, or a zero vector's bare `0`.
                let (eff_l, eff_lc, zero_l) = match (elide_l, left_scalar) {
                    (true, Some(Elided::Scalar(h))) => (h, ctx.expr_names.contains_key(h), false),
                    (true, Some(Elided::Zero)) => (*left, false, true),
                    _ => (*left, lc, false),
                };
                let (eff_r, eff_rc, zero_r) = match (elide_r, right_scalar) {
                    (true, Some(Elided::Scalar(h))) => (h, ctx.expr_names.contains_key(h), false),
                    (true, Some(Elided::Zero)) => (*right, false, true),
                    _ => (*right, rc, false),
                };

                let wrap_l = child_needs_parens(eff_l, arena, *op, false, eff_lc);
                let wrap_r = child_needs_parens(eff_r, arena, *op, true, eff_rc);
                ctx.wrapped_operands(
                    eff_l,
                    child_needs_parens(eff_l, arena, *op, false, false),
                    eff_r,
                    child_needs_parens(eff_r, arena, *op, true, false),
                );

                // A literal operand spells as its site says; any other left operand beside an
                // abstract text prints concrete, since two abstract texts evaluate abstractly:
                // exactly, over the spelled decimals (`vec2(3,7)*vec2(1103515245,1)` does not
                // wrap).
                let view = self.positions(ctx);
                let lit_l = inline_literal(&view, eff_l);
                let lit_r = inline_literal(&view, eff_r);
                let site_l =
                    super::literal_site::binary_site(&view, *op, 0, eff_l, eff_r, zero_l, zero_r);
                let site_r =
                    super::literal_site::binary_site(&view, *op, 1, eff_l, eff_r, zero_l, zero_r);
                // A literal right is abstract where its site prints it bare.
                let right_abstract = match lit_r {
                    Some(lit) => site_r.bare(lit, &self.options.float_precision),
                    None => zero_r || view.may_print_abstract(eff_r),
                };
                let concrete_left = lit_l.is_none()
                    && is_arithmetic_op(*op)
                    && (zero_l || view.may_print_abstract(eff_l))
                    && right_abstract;
                let left = match lit_l {
                    Some(lit) => Operand::Literal(lit, site_l),
                    None if concrete_left => Operand::Concrete(eff_l),
                    None if zero_l => Operand::Zero,
                    None => Operand::Value(eff_l),
                };
                let right = match lit_r {
                    Some(lit) => Operand::Literal(lit, site_r),
                    None if zero_r => Operand::Zero,
                    None => Operand::Value(eff_r),
                };
                // `a--b` would lex as a decrement in no-space mode.
                let guard_minus = elide_r
                    && !wrap_r
                    && sp.is_empty()
                    && matches!(op, naga::BinaryOperator::Subtract);
                self.push_binary(
                    out,
                    ctx,
                    left,
                    right,
                    op_str,
                    sp,
                    wrap_l,
                    wrap_r,
                    guard_minus,
                )?;
            }
            E::Select {
                condition,
                accept,
                reject,
            } => {
                let sep = self.comma_sep();
                out.push_str("select(");
                // Template-list guard on the arms; the closing `)` covers the condition.
                self.push_select_arm(node, 2, *reject, ctx, out)?;
                out.push_str(sep);
                self.push_select_arm(node, 1, *accept, ctx, out)?;
                out.push_str(sep);
                self.emit_expr_into(*condition, ctx, out)?;
                out.push(')');
            }
            E::Derivative { axis, ctrl, expr } => {
                let name = match (axis, ctrl) {
                    (naga::DerivativeAxis::X, naga::DerivativeControl::None) => "dpdx",
                    (naga::DerivativeAxis::X, naga::DerivativeControl::Coarse) => "dpdxCoarse",
                    (naga::DerivativeAxis::X, naga::DerivativeControl::Fine) => "dpdxFine",
                    (naga::DerivativeAxis::Y, naga::DerivativeControl::None) => "dpdy",
                    (naga::DerivativeAxis::Y, naga::DerivativeControl::Coarse) => "dpdyCoarse",
                    (naga::DerivativeAxis::Y, naga::DerivativeControl::Fine) => "dpdyFine",
                    (naga::DerivativeAxis::Width, naga::DerivativeControl::None) => "fwidth",
                    (naga::DerivativeAxis::Width, naga::DerivativeControl::Coarse) => {
                        "fwidthCoarse"
                    }
                    (naga::DerivativeAxis::Width, naga::DerivativeControl::Fine) => "fwidthFine",
                };
                out.push_str(name);
                out.push('(');
                self.emit_child_into(node, 0, *expr, ctx, out)?;
                out.push(')');
            }
            E::Relational { fun, argument } => {
                let name = match fun {
                    naga::RelationalFunction::All => "all",
                    naga::RelationalFunction::Any => "any",
                    // No WGSL spelling; naga's WGSL frontend never produces them.
                    naga::RelationalFunction::IsNan | naga::RelationalFunction::IsInf => {
                        return Err(Error::Emit(format!(
                            "relational function {fun:?} has no WGSL spelling"
                        )));
                    }
                };
                out.push_str(name);
                out.push('(');
                self.emit_expr_into(*argument, ctx, out)?;
                out.push(')');
            }
            E::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                let sep = self.comma_sep();
                out.push_str(math_name(*fun));
                out.push('(');
                for (slot, a) in [Some(*arg), *arg1, *arg2, *arg3].into_iter().enumerate() {
                    let Some(a) = a else { break };
                    if slot > 0 {
                        out.push_str(sep);
                    }
                    self.emit_child_into(node, slot, a, ctx, out)?;
                }
                out.push(')');
            }
            E::As {
                expr,
                kind,
                convert,
            } => {
                let src_inner = ctx.ty(*expr).inner_with(&self.module.types);
                if let naga::TypeInner::Matrix {
                    columns,
                    rows,
                    scalar: src_scalar,
                } = src_inner
                {
                    if convert.is_none() {
                        return Err(Error::Emit(format!(
                            "matrix bitcast in function '{}' has no WGSL spelling",
                            ctx.display_name,
                        )));
                    }
                    let target_width = convert.unwrap_or(src_scalar.width);
                    let target_inner = naga::TypeInner::Matrix {
                        columns: *columns,
                        rows: *rows,
                        scalar: naga::Scalar {
                            kind: *kind,
                            width: target_width,
                        },
                    };
                    out.push_str(&self.type_name_for_inner(&target_inner, ctx)?);
                    out.push('(');
                    self.emit_expr_into(*expr, ctx, out)?;
                    out.push(')');
                    return Ok(());
                }
                let (vec_size, src_width) = match src_inner {
                    naga::TypeInner::Scalar(s) => (None, s.width),
                    naga::TypeInner::Vector { size, scalar } => (Some(*size), scalar.width),
                    _ => {
                        return Err(Error::Emit(format!(
                            "unsupported cast from {} in function '{}'",
                            type_inner_kind(src_inner),
                            ctx.display_name,
                        )));
                    }
                };
                let target_width = convert.unwrap_or(src_width);
                let target_inner = match vec_size {
                    Some(size) => naga::TypeInner::Vector {
                        size,
                        scalar: naga::Scalar {
                            kind: *kind,
                            width: target_width,
                        },
                    },
                    None => naga::TypeInner::Scalar(naga::Scalar {
                        kind: *kind,
                        width: target_width,
                    }),
                };
                // WGSL #bit-reinterp-builtin-functions: no `bool` or abstract `bitcast`.
                if convert.is_none()
                    && matches!(
                        kind,
                        naga::ScalarKind::Bool
                            | naga::ScalarKind::AbstractInt
                            | naga::ScalarKind::AbstractFloat
                    )
                {
                    return Err(Error::Emit(format!(
                        "bitcast of {:?} in function '{}' has no WGSL spelling",
                        kind, ctx.display_name,
                    )));
                }
                if convert.is_some()
                    && vec_size.is_some()
                    && src_width == 8
                    && matches!(
                        src_inner,
                        naga::TypeInner::Vector { scalar, .. }
                            if matches!(
                                scalar.kind,
                                naga::ScalarKind::Float
                                    | naga::ScalarKind::Sint
                                    | naga::ScalarKind::Uint
                            )
                    )
                    && !ctx.expr_names.contains_key(expr)
                    && let Some(folded) = self.try_emit_const_width8_vector_narrow(
                        *expr,
                        naga::Scalar {
                            kind: *kind,
                            width: target_width,
                        },
                        &target_inner,
                        ctx,
                    )?
                {
                    out.push_str(&folded);
                    return Ok(());
                }
                let target = self.type_name_for_inner(&target_inner, ctx)?;
                if convert.is_some() {
                    out.push_str(&target);
                } else {
                    out.push_str("bitcast<");
                    out.push_str(&target);
                    out.push('>');
                }
                out.push('(');
                if let Some(lit) = self.inline_scalar_literal(*expr, ctx) {
                    let site = super::literal_site::site(&self.positions(ctx), node, 0, lit);
                    self.push_literal_at(lit, site, out);
                } else if !ctx.expr_names.contains_key(expr)
                    && matches!(ctx.exprs[*expr], E::Compose { .. } | E::Splat { .. })
                    && compose_lane_keeps_suffix(ctx.exprs, *expr, *kind, *convert)
                {
                    // The constructor's own type keeps every lane typed.
                    let outer = ctx.pinned_root.replace(*expr);
                    let text = self.emit_expr_into(*expr, ctx, out);
                    ctx.pinned_root = outer;
                    text?;
                } else {
                    self.emit_expr_into(*expr, ctx, out)?;
                }
                out.push(')');
            }
            E::CallResult(_)
            | E::AtomicResult { .. }
            | E::WorkGroupUniformLoadResult { .. }
            | E::SubgroupBallotResult
            | E::SubgroupOperationResult { .. }
            | E::RayQueryProceedResult => match ctx.expr_names.get(expr) {
                Some(name) => out.push_str(name),
                None => out.push_str(&format!("_e{}", expr.index())),
            },
            // Unlike `RayQueryProceedResult`, no statement binds these: `compute_must_bind`
            // orders them against query writes as it does loads.
            E::RayQueryGetIntersection { query, committed } => {
                out.push_str(if *committed {
                    "rayQueryGetCommittedIntersection("
                } else {
                    "rayQueryGetCandidateIntersection("
                });
                self.emit_ray_query_arg_into(*query, ctx, out)?;
                out.push(')');
            }
            E::RayQueryVertexPositions { query, committed } => {
                out.push_str(if *committed {
                    "getCommittedHitVertexPositions("
                } else {
                    "getCandidateHitVertexPositions("
                });
                self.emit_ray_query_arg_into(*query, ctx, out)?;
                out.push(')');
            }
            E::ArrayLength(e) => {
                out.push_str("arrayLength(");
                self.emit_pointer_operand_into(*e, ctx, out)?;
                out.push(')');
            }
            _ => {
                return Err(Error::Emit(format!(
                    "unsupported expression {} in function '{}'",
                    expression_kind(&ctx.exprs[expr]),
                    ctx.display_name,
                )));
            }
        }
        Ok(())
    }

    /// A literal at `site`: its extracted name, its bare token or its typed token.
    pub(super) fn push_literal_at(&self, lit: naga::Literal, site: LiteralSite, out: &mut String) {
        debug_assert!(
            site != LiteralSite::Elided,
            "an elided token prints no literal"
        );
        let precision = &self.options.float_precision;
        if site.takes_name(lit, precision) {
            let key = literal_extract_key(lit, precision);
            if let Some(name) = self.extracted_literals.get(&key) {
                out.push_str(name);
                return;
            }
            if site.bare(lit, precision) {
                out.push_str(&key.expr_text);
                return;
            }
        }
        let lit = match site {
            LiteralSite::Hinted(scalar) => hint_retypes(lit, scalar).unwrap_or(lit),
            _ => lit,
        };
        out.push_str(&literal_to_wgsl(lit, precision));
    }

    /// The child of `parent` in `slot`: a literal at its site, anything else rendered where it
    /// stands.
    fn emit_child_into(
        &self,
        parent: &naga::Expression,
        slot: usize,
        child: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        let view = self.positions(ctx);
        if let Some(lit) = inline_literal(&view, child) {
            let site = super::literal_site::site(&view, parent, slot, lit);
            self.push_literal_at(lit, site, out);
            return Ok(());
        }
        self.emit_expr_into(child, ctx, out)
    }

    /// The render's [`Positions`].
    pub(super) fn positions<'c, 'm>(
        &self,
        ctx: &'c FunctionCtx<'a, 'm>,
    ) -> Rendered<'_, 'a, 'm, 'c> {
        Rendered {
            generator: self,
            ctx,
        }
    }

    /// A `select` arm, sharing one concrete type with the other: an uncached literal prints
    /// typed (a bound one keeps its name, the runtime value a hazard binding exists for).
    fn push_select_arm(
        &self,
        select: &naga::Expression,
        slot: usize,
        arm: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        let wrap = self.renders_as_bare_less(arm, ctx);
        if wrap {
            out.push('(');
        }
        self.emit_child_into(select, slot, arm, ctx, out)?;
        if wrap {
            out.push(')');
        }
        Ok(())
    }

    /// `left op right` with the requested wraps; the no-space guards read the right operand's
    /// first byte once appended and insert before it. `guard_minus` wraps a right operand opening
    /// with `-` under a no-space `-` (an elided splat scalar), which the plain guard would space.
    #[allow(clippy::too_many_arguments)]
    fn push_binary(
        &self,
        out: &mut String,
        ctx: &mut FunctionCtx<'a, '_>,
        left: Operand,
        right: Operand,
        op_str: &str,
        sp: &str,
        wrap_l: bool,
        wrap_r: bool,
        guard_minus: bool,
    ) -> Result<(), Error> {
        if wrap_l {
            out.push('(');
        }
        self.push_operand(left, ctx, out)?;
        if wrap_l {
            out.push(')');
        }
        out.push_str(sp);
        out.push_str(op_str);
        if !sp.is_empty() {
            out.push_str(sp);
        }
        let start = out.len();
        if wrap_r {
            out.push('(');
        }
        self.push_operand(right, ctx, out)?;
        if wrap_r {
            out.push(')');
            return Ok(());
        }
        let first = out.as_bytes().get(start).copied();
        if guard_minus && first == Some(b'-') {
            out.insert(start, '(');
            out.push(')');
        } else if sp.is_empty()
            && let (Some(&oc), Some(rc)) = (op_str.as_bytes().last(), first)
            && ((oc == rc && (oc == b'-' || oc == b'/')) || (oc == b'/' && rc == b'*'))
        {
            // No-space mode: `-` then `-b` would lex as the reserved `--`, `/` then `*p` as a
            // comment opener (`//` cannot arise from valid IR).
            out.insert(start, ' ');
        }
        Ok(())
    }

    fn push_operand(
        &self,
        operand: Operand,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        match operand {
            Operand::Value(h) => self.emit_expr_into(h, ctx, out),
            Operand::Literal(lit, site) => {
                self.push_literal_at(lit, site, out);
                Ok(())
            }
            Operand::Hinted(h, hint) => self.emit_expr_with_scalar_hint_into(h, hint, ctx, out),
            Operand::Concrete(h) => self.emit_concrete_into(h, ctx, out),
            Operand::Zero => {
                out.push('0');
                Ok(())
            }
        }
    }

    /// [`Operand::Concrete`]. A constructor that collapses to a swizzle names no type, so it
    /// converts.
    fn emit_concrete_into(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        use naga::Expression as E;
        let pins = match &ctx.exprs[h] {
            E::ZeroValue(_) | E::Splat { .. } => true,
            E::Compose { components, .. } => !components
                .iter()
                .all(|&c| self.swizzle_component(c, ctx).is_some()),
            _ => false,
        };
        if pins {
            let outer = ctx.pinned_root.replace(h);
            let text = self.emit_expr_into(h, ctx, out);
            ctx.pinned_root = outer;
            return text;
        }
        out.push_str(&self.expr_type_name(h, ctx)?);
        out.push('(');
        self.emit_expr_into(h, ctx, out)?;
        out.push(')');
        Ok(())
    }

    /// Whether `h`'s text may type as an abstract value: unbound, and built from literals that
    /// may print bare (an extracted literal's `const` is abstract too) by bare constructors, lane
    /// picks and the operators that keep a value abstract. An arithmetic operator types its left
    /// operand wherever both may be abstract, so its text is concrete, but for a literal pair
    /// the pair rule leaves bare.
    fn may_print_abstract(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        use crate::analysis::ExprClass;
        use naga::BinaryOperator as B;
        use naga::Expression as E;
        let class = ctx.classes[h];
        if ctx.expr_names.contains_key(h)
            || !class.any(ExprClass::CONST_CONE)
            || class.any(ExprClass::OVERRIDE_IN_CONE)
        {
            return false;
        }
        let may = |e| self.may_print_abstract(e, ctx);
        match ctx.exprs[h] {
            E::Literal(lit) => {
                !matches!(lit, naga::Literal::Bool(_))
                    && LiteralSite::Default.bare(lit, &self.options.float_precision)
            }
            E::Constant(c) => self.module.constants[c].name.is_none(),
            E::ZeroValue(ty) => matches!(self.module.types[ty].inner, naga::TypeInner::Scalar(_)),
            // A constructor naming its type is concrete (`vec3f(1,2,3)`, an alias, a matrix).
            E::Compose { ty, ref components } => {
                matches!(self.module.types[ty].inner, naga::TypeInner::Vector { .. })
                    && self
                        .vector_ctor_name(ty, components, ctx)
                        .is_ok_and(|(name, _)| name.len() == "vecN".len())
                    && components.iter().all(|&c| may(c))
            }
            E::Splat { value, .. } => {
                matches!(
                    ctx.ty(h).inner_with(&self.module.types),
                    naga::TypeInner::Vector { scalar, .. }
                        if self.lanes_pin_scalar(&[value], *scalar, ctx)
                ) && may(value)
            }
            E::Swizzle { vector: base, .. }
            | E::AccessIndex { base, .. }
            | E::Access { base, .. } => may(base),
            E::Unary { op, expr } => op != naga::UnaryOperator::LogicalNot && may(expr),
            E::Binary { op, left, right } => match op {
                B::And | B::ExclusiveOr | B::InclusiveOr => may(left) && may(right),
                B::ShiftLeft | B::ShiftRight => may(left),
                // Two literals print bare unless the pair rule types the left; any other
                // arithmetic pair has its left typed (`concrete_left`), a comparison is a bool.
                _ if is_arithmetic_op(op) => match (
                    self.inline_scalar_literal(left, ctx),
                    self.inline_scalar_literal(right, ctx),
                ) {
                    (Some(l), Some(r)) => {
                        !literal_pair_types_left(op, l, r, &self.options.float_precision)
                            && may(left)
                            && may(right)
                    }
                    _ => false,
                },
                _ => false,
            },
            E::Select { accept, reject, .. } => may(accept) && may(reject),
            E::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                let args = [Some(arg), arg1, arg2, arg3];
                !concrete_only_builtin(fun)
                    && !super::literal_site::math_pins_first_literal(
                        &self.positions(ctx),
                        fun,
                        args,
                    )
                    && args.into_iter().flatten().all(may)
            }
            _ => false,
        }
    }

    /// [`inline_literal`] under this render.
    pub(super) fn inline_scalar_literal(
        &self,
        h: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<naga::Literal> {
        inline_literal(&self.positions(ctx), h)
    }

    /// `(annotation, initializer)` of a hazard binding, whose initializer pins nothing (`let a=5;`
    /// is i32): an unextracted literal prints typed, anything else takes `: T` but an abstract
    /// value (its default is its type), a zero value and a text naming its type (a conversion, a
    /// typed constructor, an override-expression: [`Self::may_print_abstract`]).
    pub(super) fn const_hazard_binding_value(
        &self,
        operand: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(Option<String>, String), Error> {
        if let Some(lit) = self.inline_scalar_literal(operand, ctx)
            && !self
                .extracted_literals
                .contains_key(&literal_extract_key(lit, &self.options.float_precision))
        {
            let mut text = String::new();
            self.push_literal_at(lit, LiteralSite::Open, &mut text);
            return Ok((None, text));
        }
        let inner = ctx.ty(operand).inner_with(&self.module.types);
        let abstract_typed = matches!(
            inner.scalar(),
            Some(naga::Scalar {
                kind: naga::ScalarKind::AbstractInt | naga::ScalarKind::AbstractFloat,
                ..
            })
        );
        let annotation = if abstract_typed
            || matches!(ctx.exprs[operand], naga::Expression::ZeroValue(_))
            || !self.may_print_abstract(operand, ctx)
        {
            None
        } else {
            Some(self.type_name_for_inner(inner, ctx)?)
        };
        Ok((annotation, self.emit_expr(operand, ctx)?))
    }

    // MARK: Global expression emission

    /// A module-scope initializer, under a [`Generator::module_ctx`] the caller shares across its
    /// declarations (building one clones every constant name). A root literal keeps its suffix
    /// unless the bare form infers the same type: nothing pins an initializer (`256` would make a
    /// `u32` constant abstract). `self_typed` types any root literal or constructor: the `const`
    /// emitter drops `: T` on exactly those shapes, and naga folds away an abstract `vec2(42,43)`.
    pub(super) fn emit_global_expr_in(
        &self,
        expr: naga::Handle<naga::Expression>,
        self_typed: bool,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        // A shared initializer already declared under a name emits the name.
        if !ctx.expr_names.contains_key(expr)
            && let naga::Expression::Literal(lit) = self.module.global_expressions[expr]
            && (self_typed || literal_bare_form_changes_type(lit))
        {
            return Ok(literal_to_wgsl(lit, &self.options.float_precision));
        }
        ctx.pinned_root = self_typed.then_some(expr);
        let text = self.emit_expr(expr, ctx);
        ctx.pinned_root = None;
        text
    }

    /// A narrowing cast of a const width-8 vector folded to a converted constructor
    /// (`vec2<f32>(vec2<f64>(.5lf,1.5lf))` -> `vec2f(.5,1.5)`): naga's frontend rejects the
    /// verbatim form on re-parse and naga's writer prints the same, so no rung saves it
    /// (`const_fold` folds the scalar case). `None` unless every lane is a width-8 literal
    /// converting to a finite one: an f64 -> f32 overflow stays a hard error, not a silent `inf`.
    fn try_emit_const_width8_vector_narrow(
        &self,
        operand: naga::Handle<naga::Expression>,
        target: naga::Scalar,
        target_inner: &naga::TypeInner,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<Option<String>, Error> {
        let lits: Vec<naga::Literal> = match &ctx.exprs[operand] {
            naga::Expression::Compose { components, .. } => {
                let mut out = Vec::with_capacity(components.len());
                for &c in components.iter() {
                    match ctx.exprs[c] {
                        naga::Expression::Literal(l) if literal_is_width8(l) => out.push(l),
                        _ => return Ok(None),
                    }
                }
                out
            }
            naga::Expression::Splat { size, value } => match ctx.exprs[*value] {
                naga::Expression::Literal(l) if literal_is_width8(l) => vec![l; *size as usize],
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        let mut converted = Vec::with_capacity(lits.len());
        for l in lits {
            match crate::passes::expr_util::cast_width8_to(l, target) {
                Some(lit) => converted.push(lit),
                None => return Ok(None),
            }
        }
        let mut s = self.type_name_for_inner(target_inner, ctx)?;
        s.push('(');
        // Splat form when every lane is bit-equal (`-0` is not `0`).
        let all_same =
            converted.len() > 1 && converted.iter().all(|l| literal_bit_eq(l, &converted[0]));
        if all_same {
            s.push_str(&literal_to_wgsl_bare(
                converted[0],
                &self.options.float_precision,
            ));
        } else {
            let sep = self.comma_sep();
            for (i, lit) in converted.iter().enumerate() {
                if i > 0 {
                    s.push_str(sep);
                }
                s.push_str(&literal_to_wgsl_bare(*lit, &self.options.float_precision));
            }
        }
        s.push(')');
        Ok(Some(s))
    }

    // MARK: Type helpers

    /// `ty` spelled at `len` for the alias plan, with the handles its structural spelling nests.
    fn note_type_use(
        &self,
        ty: naga::Handle<naga::Type>,
        len: usize,
        ctx: &mut FunctionCtx<'a, '_>,
    ) {
        ctx.note_type(ty, len, len == self.type_spelled_len(ty));
        for (h, l) in self.nested_type_uses(ty) {
            ctx.note_type(h, l, true);
        }
    }

    /// The handles `inner`'s structural spelling nests, an array's, pointer's or binding array's
    /// base down to a named type, each with the bytes it spells without an alias: an alias pays
    /// inside `array<..>` or `ptr<..>` as at any site, and the plan hears of those uses only from
    /// the spelling site (the spelling itself is a function of the alias table).
    fn nested_in(&self, inner: &naga::TypeInner, out: &mut Vec<(naga::Handle<naga::Type>, usize)>) {
        let (naga::TypeInner::Array { base, .. }
        | naga::TypeInner::Pointer { base, .. }
        | naga::TypeInner::BindingArray { base, .. }) = *inner
        else {
            return;
        };
        out.push((base, self.type_spelled_len(base)));
        if !self.type_names.contains_key(base) {
            self.nested_in(&self.module.types[base].inner, out);
        }
    }

    /// [`Self::nested_in`] of a handle; nothing under an alias, which spells no structure.
    pub(super) fn nested_type_uses(
        &self,
        ty: naga::Handle<naga::Type>,
    ) -> Vec<(naga::Handle<naga::Type>, usize)> {
        let mut out = Vec::new();
        if !self.type_names.contains_key(ty) {
            self.nested_in(&self.module.types[ty].inner, &mut out);
        }
        out
    }

    /// WGSL name of `inner`, through the alias table.
    pub(super) fn type_name_for_inner(
        &self,
        inner: &naga::TypeInner,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        // The group's first handle carries its alias, if any.
        if let Some(&h) = self.inner_to_first.get(inner) {
            self.note_type_use(h, self.type_spelled_len(h), ctx);
        } else {
            let mut nested = Vec::new();
            self.nested_in(inner, &mut nested);
            for (h, l) in nested {
                ctx.note_type(h, l, true);
            }
        }
        let res = naga::proc::TypeResolution::Value(inner.clone());
        type_resolution_name(
            &res,
            self.module,
            &self.type_names,
            &self.override_names,
            &self.shadowed_type_aliases,
        )
    }

    pub(super) fn expr_type_name(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        match ctx.ty(expr) {
            naga::proc::TypeResolution::Handle(h) => self.spell_type(*h, ctx),
            naga::proc::TypeResolution::Value(inner) => self.type_name_for_inner(inner, ctx),
        }
    }

    /// Bytes `ty` spells without an alias of its own.
    pub(super) fn type_spelled_len(&self, ty: naga::Handle<naga::Type>) -> usize {
        self.type_spelled_len[ty.index()] as usize
    }

    /// [`Self::type_ref`] in a function's text, noted for the alias plan of the shipped render.
    pub(super) fn spell_type(
        &self,
        ty: naga::Handle<naga::Type>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        self.note_type_use(ty, self.type_spelled_len(ty), ctx);
        self.type_ref(ty)
    }

    pub(super) fn spell_type_into(
        &self,
        ty: naga::Handle<naga::Type>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        self.note_type_use(ty, self.type_spelled_len(ty), ctx);
        self.push_type_ref(ty, out)
    }

    /// [`Self::type_ref`] in a declaration, noted likewise.
    pub(super) fn declare_type(&mut self, ty: naga::Handle<naga::Type>) -> Result<String, Error> {
        self.type_uses
            .note(ty, self.type_spelled_len[ty.index()], true);
        for (h, l) in self.nested_type_uses(ty) {
            self.type_uses
                .note(h, u32::try_from(l).unwrap_or(u32::MAX), true);
        }
        self.type_ref(ty)
    }

    /// WGSL name of a type handle, alias first.
    pub(super) fn type_ref(&self, ty: naga::Handle<naga::Type>) -> Result<String, Error> {
        if let Some(name) = self.type_names.get(ty) {
            return Ok(name.clone());
        }
        type_inner_name(
            &self.module.types[ty].inner,
            self.module,
            &self.type_names,
            &self.override_names,
            &self.shadowed_type_aliases,
        )
    }

    pub(super) fn push_type_ref(
        &self,
        ty: naga::Handle<naga::Type>,
        out: &mut String,
    ) -> Result<(), Error> {
        if let Some(name) = self.type_names.get(ty) {
            out.push_str(name);
            return Ok(());
        }
        out.push_str(&type_inner_name(
            &self.module.types[ty].inner,
            self.module,
            &self.type_names,
            &self.override_names,
            &self.shadowed_type_aliases,
        )?);
        Ok(())
    }

    /// The zero a converting position takes (the trailing return of a body that never falls
    /// through): a scalar's literal as the site spells it, anything else `T()`.
    pub(super) fn zero_value(
        &self,
        ty: naga::Handle<naga::Type>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        let mut out = String::new();
        if let naga::TypeInner::Scalar(s) = self.module.types[ty].inner
            && let Some(lit) = scalar_zero_literal(s)
        {
            self.push_literal_at(lit, LiteralSite::Default, &mut out);
            return Ok(out);
        }
        self.zero_value_into(ty, ctx, &mut out)?;
        Ok(out)
    }

    /// Shortest zero of `ty`: a scalar literal (`0i`, `false`) or `T()`.
    pub(super) fn zero_value_into(
        &self,
        ty: naga::Handle<naga::Type>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        match &self.module.types[ty].inner {
            naga::TypeInner::Scalar(s) => out.push_str(scalar_zero(s.kind, s.width)),
            _ => {
                self.spell_type_into(ty, ctx, out)?;
                out.push_str("()");
            }
        }
        Ok(())
    }

    /// The shorter zero-init tail after `var <name>`: `:<type>` (WGSL zero-initialises a local) or
    /// `=<zero literal>`, compared since an alias (`:j`) can undercut `=0u`; no `;`. The
    /// declaration takes its initializer's default type, an open site: `var n=0;` is an i32.
    pub(super) fn emit_zero_init_tail(
        &mut self,
        ty: naga::Handle<naga::Type>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<(), Error> {
        let type_str = self.type_ref(ty)?;
        let mut unaliased = self.type_spelled_len(ty);
        if let naga::TypeInner::Scalar(s) = self.module.types[ty].inner {
            let zlit = match scalar_zero_literal(s) {
                Some(lit) => {
                    let mut text = String::new();
                    self.push_literal_at(lit, LiteralSite::Open, &mut text);
                    text
                }
                None => scalar_zero(s.kind, s.width).to_owned(),
            };
            // Unaliased, the site would spell the literal: what an alias competes with.
            unaliased = unaliased.min(zlit.len());
            if zlit.len() < type_str.len() {
                self.note_type_use(ty, unaliased, ctx);
                self.push_assign();
                self.out.push_str(&zlit);
                return Ok(());
            }
        }
        self.note_type_use(ty, unaliased, ctx);
        self.push_colon();
        self.out.push_str(&type_str);
        Ok(())
    }

    /// A vector `Compose`'s constructor and the length the site spells without an alias (for the
    /// alias plan): bare `vecN` when shorter and a lane pins the element type, else the type's name
    /// (`vec2u(4,1)` keeps its `u`).
    fn vector_ctor_name(
        &self,
        ty: naga::Handle<naga::Type>,
        components: &[naga::Handle<naga::Expression>],
        ctx: &FunctionCtx<'a, '_>,
    ) -> Result<(String, usize), Error> {
        let pins = match self.module.types[ty].inner {
            naga::TypeInner::Vector { scalar, .. } => {
                self.lanes_pin_scalar(components, scalar, ctx)
            }
            _ => false,
        };
        self.vector_ctor_name_pinned(ty, pins)
    }

    /// [`Self::vector_ctor_name`] where the caller knows whether a lane pins the scalar.
    fn vector_ctor_name_pinned(
        &self,
        ty: naga::Handle<naga::Type>,
        pins: bool,
    ) -> Result<(String, usize), Error> {
        let type_str = self.type_ref(ty)?;
        let mut unaliased = self.type_spelled_len(ty);
        if let naga::TypeInner::Vector { size, .. } = self.module.types[ty].inner {
            let bare = format!("vec{}", super::syntax::vector_size_num(size));
            if pins {
                unaliased = unaliased.min(bare.len());
            }
            if pins && bare.len() < type_str.len() {
                return Ok((bare, unaliased));
            }
        }
        Ok((type_str, unaliased))
    }

    /// Whether a lane of a bare `vecN(..)` re-infers `scalar`: a literal by its bare form, any
    /// other lane by printing typed. An unnamed literal `Constant` passes yet prints bare; naga's
    /// frontend names every constant it keeps and no pass makes one, so a pass that does must
    /// revisit this.
    fn lanes_pin_scalar(
        &self,
        components: &[naga::Handle<naga::Expression>],
        scalar: naga::Scalar,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        components.iter().any(|&c| match &ctx.exprs[c] {
            naga::Expression::Literal(lit) => {
                literal_bare_form_pins_scalar(*lit, scalar, &self.options.float_precision)
            }
            _ => type_inner_scalar(ctx.ty(c).inner_with(&self.module.types)) == Some(scalar),
        })
    }

    /// [`Self::vector_ctor_name`] for a `Splat` of `value`: through the vector's type handle where
    /// the arena has one (the alias plan's), else by its shape alone.
    fn splat_ctor_name(
        &self,
        expr: naga::Handle<naga::Expression>,
        value: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<String, Error> {
        let inner = ctx.ty(expr).inner_with(&self.module.types);
        let handle = match ctx.ty(expr) {
            naga::proc::TypeResolution::Handle(h) => Some(*h),
            naga::proc::TypeResolution::Value(_) => self.inner_to_first.get(inner).copied(),
        };
        if let Some(h) = handle {
            let (name, unaliased) = self.vector_ctor_name(h, &[value], ctx)?;
            self.note_type_use(h, unaliased, ctx);
            return Ok(name);
        }
        if let naga::TypeInner::Vector { size, scalar } = *inner
            && self.lanes_pin_scalar(&[value], scalar, ctx)
        {
            return Ok(format!("vec{}", super::syntax::vector_size_num(size)));
        }
        self.type_name_for_inner(inner, ctx)
    }

    /// Whether `array(..)` re-infers an array `Compose`'s type: naga takes the element type from
    /// the first component, so it must print concretely typed as exactly `base` (a bare literal
    /// re-infers: `array<u32,2>(1,2)` -> `array<i32,2>`). An aliased non-struct `base` needs a
    /// first component the text spells `D(a,b,..)` or `D()`: naga keeps an alias a named type, but
    /// a splat or swizzle re-parses to the anonymous `vec4f`, so `array(D(1),D())` is an
    /// `array<vec4f,2>`, not the `array<D,2>` a `var` or parameter declares. Returns the verdict
    /// and the plain rule's, what the site does with no alias for the element type.
    fn array_ctor_pins(
        &self,
        ty: naga::Handle<naga::Type>,
        components: &[naga::Handle<naga::Expression>],
        ctx: &FunctionCtx<'a, '_>,
    ) -> (bool, bool) {
        let naga::TypeInner::Array { base, .. } = self.module.types[ty].inner else {
            return (false, false);
        };
        let arena = ctx.exprs;
        let plain = components.first().is_some_and(|&c| match &arena[c] {
            naga::Expression::Compose { ty: cty, .. } => *cty == base,
            naga::Expression::ZeroValue(zty) => *zty == base,
            naga::Expression::Constant(h) => self.module.constants[*h].ty == base,
            naga::Expression::Override(h) => self.module.overrides[*h].ty == base,
            _ => false,
        });
        if self.type_names.contains_key(base)
            && !matches!(
                self.module.types[base].inner,
                naga::TypeInner::Struct { .. }
            )
        {
            let pins = components.first().is_some_and(|&c| match &arena[c] {
                naga::Expression::ZeroValue(zty) => *zty == base,
                naga::Expression::Compose {
                    ty: cty,
                    components: lanes,
                } => *cty == base && !self.compose_spells_a_value(lanes, ctx),
                _ => false,
            });
            return (pins, plain);
        }
        (plain, plain)
    }

    /// Whether the text spells a vector `Compose` as a splat (`D(1)`) or a swizzle (`v.xyz`): a
    /// value of the vector type, not a constructor naming it.
    fn compose_spells_a_value(
        &self,
        lanes: &[naga::Handle<naga::Expression>],
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        let splat = lanes.len() > 1
            && compose_is_splat(lanes, ctx.exprs, &|c| ctx.expr_names.contains_key(c));
        let mut common = None;
        let swizzle = (2..=4).contains(&lanes.len())
            && lanes
                .iter()
                .all(|&lane| match self.swizzle_component(lane, ctx) {
                    Some((base, _)) => *common.get_or_insert(base) == base,
                    None => false,
                });
        splat || swizzle
    }

    /// A vector constructor naga's evaluator would mis-read nested (`FunctionCtx::flat_composes`),
    /// spelled lane by lane; `false`, with nothing written, when no component expands.
    fn emit_flat_const_compose(
        &self,
        expr: naga::Handle<naga::Expression>,
        ty: naga::Handle<naga::Type>,
        components: &[naga::Handle<naga::Expression>],
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<bool, Error> {
        let naga::TypeInner::Vector { scalar, .. } = self.module.types[ty].inner else {
            return Ok(false);
        };
        if scalar.is_abstract() {
            return Ok(false);
        }
        let raw = ctx.flat_composes[expr.index()] & super::core::FLAT_RAW != 0;
        let mut lanes = Vec::with_capacity(4);
        let mut expanded = false;
        for &c in components {
            expanded |= self.push_const_lanes(c, raw, ctx, &mut lanes);
        }
        if !expanded {
            return Ok(false);
        }
        // A bare zero pins nothing; an evaluated literal pins as its bare form does.
        let (name, unaliased) = if ctx.pinned_root == Some(expr) {
            (self.type_ref(ty)?, self.type_spelled_len(ty))
        } else {
            let pins = lanes.iter().any(|lane| match *lane {
                FlatLane::Expr(h) | FlatLane::Lane(h, _) => {
                    self.lanes_pin_scalar(&[h], scalar, ctx)
                }
                FlatLane::Zero => false,
                FlatLane::Literal(lit) => {
                    literal_bare_form_pins_scalar(lit, scalar, &self.options.float_precision)
                }
            });
            self.vector_ctor_name_pinned(ty, pins)?
        };
        self.note_type_use(ty, unaliased, ctx);
        out.push_str(&name);
        self.push_flat_lanes(&lanes, scalar.kind, ctx, out)?;
        Ok(true)
    }

    /// A flat constructor's parenthesised arguments; a zero lane is the bare zero of `kind`.
    fn push_flat_lanes(
        &self,
        lanes: &[FlatLane],
        kind: naga::ScalarKind,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        out.push('(');
        let sep = self.comma_sep();
        for (i, lane) in lanes.iter().enumerate() {
            if i > 0 {
                out.push_str(sep);
            }
            match *lane {
                FlatLane::Expr(h) => self.emit_constructor_arg_into(h, ctx, out)?,
                FlatLane::Zero if kind == naga::ScalarKind::Bool => out.push_str("false"),
                FlatLane::Zero => out.push('0'),
                FlatLane::Literal(lit) => self.push_literal_at(lit, LiteralSite::Lane, out),
                FlatLane::Lane(h, i) => {
                    self.emit_postfix_base_into(h, ctx, out)?;
                    out.push('.');
                    out.push(char::from(b"xyzw"[usize::from(i)]));
                }
            }
        }
        out.push(')');
        Ok(())
    }

    /// The lanes component `c` gives a constant vector constructor: a zero per lane of a zero
    /// vector, a `Splat`'s operand per lane, a `Compose`'s components' lanes, else the lanes
    /// `const_fold`'s evaluator computes. A vector left over stays whole where naga reads it nested
    /// right (`raw` false: an index or swizzle flattens what it computes; or behind a binding that
    /// cuts the evaluation) and spells its members where naga reads raw components. `true` when
    /// `c` expanded.
    fn push_const_lanes(
        &self,
        c: naga::Handle<naga::Expression>,
        raw: bool,
        ctx: &mut FunctionCtx<'a, '_>,
        lanes: &mut Vec<FlatLane>,
    ) -> bool {
        use naga::Expression as E;
        let naga::TypeInner::Vector { size, .. } = *ctx.ty(c).inner_with(&self.module.types) else {
            lanes.push(FlatLane::Expr(c));
            return false;
        };
        let size = size as usize;
        let bound = ctx.expr_names.contains_key(c);
        if bound && self.binding_cuts(ctx) {
            lanes.push(FlatLane::Expr(c));
            return false;
        }
        match &ctx.exprs[c] {
            E::ZeroValue(_) => lanes.extend(std::iter::repeat_n(FlatLane::Zero, size)),
            E::Constant(h)
                if matches!(
                    self.module.global_expressions[self.module.constants[*h].init],
                    E::ZeroValue(_)
                ) =>
            {
                lanes.extend(std::iter::repeat_n(FlatLane::Zero, size));
            }
            // A module-scope `const`, which naga's evaluation sees through.
            _ if bound => {
                if !raw {
                    lanes.push(FlatLane::Expr(c));
                    return false;
                }
                lanes.extend((0..size).map(|i| FlatLane::Lane(c, i as u8)));
            }
            E::Splat { value, .. } => {
                lanes.extend(std::iter::repeat_n(FlatLane::Expr(*value), size));
            }
            E::Compose { components, .. } => {
                for &sub in components {
                    self.push_const_lanes(sub, raw, ctx, lanes);
                }
            }
            _ => match crate::passes::const_fold::const_vector_lanes(
                self.module,
                self.const_tables(),
                ctx.exprs,
                &mut ctx.lane_memo,
                c,
            )
            .filter(|lits| lits.len() == size && lits.iter().all(|&l| literal_is_finite(l)))
            {
                Some(lits) => lanes.extend(lits.into_iter().map(FlatLane::Literal)),
                None if !raw || self.binding_cuts(ctx) && self.cone_holds_binding(c, ctx) => {
                    lanes.push(FlatLane::Expr(c));
                    return false;
                }
                None => self.push_member_lanes(c, size, ctx, lanes),
            },
        }
        true
    }

    /// Lanes of a vector the evaluator could not compute (an override, an unmodelled builtin): a
    /// swizzle picks from its base's lanes, any other vector prints per member (`normalize(v).x`).
    fn push_member_lanes(
        &self,
        c: naga::Handle<naga::Expression>,
        size: usize,
        ctx: &mut FunctionCtx<'a, '_>,
        lanes: &mut Vec<FlatLane>,
    ) {
        if let naga::Expression::Swizzle {
            vector, pattern, ..
        } = ctx.exprs[c]
        {
            let mut base = Vec::with_capacity(4);
            let base_size = match ctx.ty(vector).inner_with(&self.module.types) {
                naga::TypeInner::Vector { size, .. } => *size as usize,
                _ => 0,
            };
            let picked =
                self.push_const_lanes(vector, true, ctx, &mut base) && base.len() == base_size;
            lanes.extend(pattern[..size].iter().map(|&p| match picked {
                true => base[p as usize],
                false => FlatLane::Lane(vector, p as u8),
            }));
            return;
        }
        lanes.extend((0..size).map(|i| FlatLane::Lane(c, i as u8)));
    }

    /// Whether a bound name stops naga evaluating what reads it: in a function body, where a `let`
    /// of a constant cone is a `var` wherever `let`s do not cut ([`Self::let_is_transparent`]). A
    /// module-scope name is a `const`, which never cuts.
    pub(super) fn binding_cuts(&self, ctx: &FunctionCtx<'a, '_>) -> bool {
        matches!(ctx.types, super::core::ExprTypes::Function(_))
    }

    /// Whether naga's pipeline-time evaluation (`process_overrides`) sees through a `let`: in a
    /// module that declares an override it re-evaluates every function expression, a `let`'s
    /// readers included, so a constant cone binds as a `var` to stay runtime.
    pub(super) fn let_is_transparent(&self) -> bool {
        !self.module.overrides.is_empty()
    }

    /// Whether the text of `c` reads a bound name: rendering stops at the first one down each path.
    fn cone_holds_binding(
        &self,
        c: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> bool {
        let mut stack = vec![c];
        let mut seen = crate::handle_set::HandleSet::default();
        while let Some(h) = stack.pop() {
            let mut bound = false;
            crate::ir::visit::visit_expression_children(&ctx.exprs[h], |child| {
                if ctx.expr_names.contains_key(child) {
                    bound = true;
                } else if seen.insert(child) {
                    stack.push(child);
                }
            });
            if bound {
                return true;
            }
        }
        false
    }

    /// Runs of equal scalar lanes as sub-vector splats (`vec4f(0,0,0,2)` -> `vec4f(vec3f(),2)`);
    /// `None` without a run of `2..N` lanes. The caller keeps it only when strictly shorter.
    fn try_subsplat_compose(
        &self,
        ty: naga::Handle<naga::Type>,
        components: &[naga::Handle<naga::Expression>],
        pinned: bool,
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<Option<String>, Error> {
        let naga::TypeInner::Vector { size, scalar } = self.module.types[ty].inner else {
            return Ok(None);
        };
        let n = size as usize;
        let bound = |c: naga::Handle<naga::Expression>| ctx.expr_names.contains_key(c);
        let Some(runs) = subsplat_runs(
            components,
            ctx.exprs,
            n,
            |c| {
                matches!(
                    ctx.ty(c).inner_with(&self.module.types),
                    naga::TypeInner::Scalar(_)
                )
            },
            &bound,
        ) else {
            return Ok(None);
        };
        let zero: Vec<bool> = runs
            .iter()
            .map(|&(s, _)| compose_is_all_zero(components[s], ctx.exprs, &bound))
            .collect();
        let mut parts: Vec<String> = Vec::with_capacity(n);
        for (ri, &(s, k)) in runs.iter().enumerate() {
            if k >= 2 && k < n {
                let sub_size = match k {
                    2 => naga::VectorSize::Bi,
                    3 => naga::VectorSize::Tri,
                    _ => naga::VectorSize::Quad,
                };
                let sub_name = self.type_name_for_inner(
                    &naga::TypeInner::Vector {
                        size: sub_size,
                        scalar,
                    },
                    ctx,
                )?;
                if zero[ri] {
                    parts.push(format!("{sub_name}()"));
                } else {
                    parts.push(format!(
                        "{sub_name}({})",
                        self.emit_constructor_arg(components[s], ctx)?
                    ));
                }
            } else {
                for &c in &components[s..s + k] {
                    parts.push(self.emit_constructor_arg(c, ctx)?);
                }
            }
        }
        let (name, unaliased) = if pinned {
            (self.type_ref(ty)?, self.type_spelled_len(ty))
        } else {
            self.vector_ctor_name(ty, components, ctx)?
        };
        self.note_type_use(ty, unaliased, ctx);
        let sep = self.comma_sep();
        Ok(Some(format!("{name}({})", parts.join(sep))))
    }

    /// Member name at `index` of the struct `resolution` names (directly or
    /// through a pointer): mangled, else source, else positional.
    fn field_name_of(&self, resolution: &naga::proc::TypeResolution, index: u32) -> Option<String> {
        use naga::proc::TypeResolution;
        let (ty_handle, members) = match resolution {
            TypeResolution::Handle(h) => match &self.module.types[*h].inner {
                naga::TypeInner::Struct { members, .. } => (Some(*h), members),
                naga::TypeInner::Pointer { base: bty, .. } => {
                    match &self.module.types[*bty].inner {
                        naga::TypeInner::Struct { members, .. } => (Some(*bty), members),
                        _ => return None,
                    }
                }
                _ => return None,
            },
            TypeResolution::Value(naga::TypeInner::Pointer { base: bty, .. }) => {
                match &self.module.types[*bty].inner {
                    naga::TypeInner::Struct { members, .. } => (Some(*bty), members),
                    _ => return None,
                }
            }
            TypeResolution::Value(_) => return None,
        };
        if let Some(h) = ty_handle
            && let Some(mangled) = self
                .member_names
                .get(h)
                .and_then(|names| names.get(index as usize))
        {
            return Some(mangled.clone());
        }
        members
            .get(index as usize)
            .map(|m| m.name.clone().unwrap_or_else(|| format!("m{}", index)))
    }

    /// `x`..`w` for `index` into a vector or a pointer to one (`.x` beats `[0]`).
    fn component_letter_of(
        &self,
        resolution: &naga::proc::TypeResolution,
        index: u32,
    ) -> Option<char> {
        const COMPONENTS: [char; 4] = ['x', 'y', 'z', 'w'];
        if index > 3 {
            return None;
        }
        let inner = resolution.inner_with(&self.module.types);
        let is_vec = matches!(
            inner,
            naga::TypeInner::Vector { .. } | naga::TypeInner::ValuePointer { size: Some(_), .. }
        ) || matches!(inner, naga::TypeInner::Pointer { base: bty, .. } if matches!(
            self.module.types[*bty].inner,
            naga::TypeInner::Vector { .. }
        ));
        is_vec.then(|| COMPONENTS[index as usize])
    }

    /// An `Access` suffix, shared by place and value: a literal lane of a vector as its member
    /// ([`literal_vector_lane`]), which also leaves naga's pipeline-time evaluation no index
    /// literal to split the `Emit` range it mis-remaps; else `[index]`.
    fn push_access_into(
        &self,
        base: naga::Handle<naga::Expression>,
        index: naga::Handle<naga::Expression>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        let types = &self.module.types;
        if let Some(lane) = self
            .inline_scalar_literal(index, ctx)
            .and_then(|lit| literal_vector_lane(ctx.ty(base).inner_with(types), types, lit))
        {
            out.push('.');
            out.push(Self::SWIZZLE_LETTERS[lane as usize]);
            return Ok(());
        }
        out.push('[');
        self.emit_expr_into(index, ctx, out)?;
        out.push(']');
        Ok(())
    }

    /// An `AccessIndex` suffix (`.field`, `.x` or `[i]`), shared by place and value so a store and
    /// its load spell the same access.
    fn push_access_index(
        &self,
        out: &mut String,
        base: naga::Handle<naga::Expression>,
        index: u32,
        ctx: &FunctionCtx<'a, '_>,
    ) {
        if let Some(field_name) = self.struct_field_name(base, index, ctx) {
            out.push('.');
            out.push_str(&field_name);
        } else if let Some(c) = self.vector_component_name(base, index, ctx) {
            out.push('.');
            out.push(c);
        } else {
            out.push('[');
            out.push_str(&index.to_string());
            out.push(']');
        }
    }

    pub(super) fn struct_field_name(
        &self,
        base: naga::Handle<naga::Expression>,
        index: u32,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<String> {
        self.field_name_of(ctx.ty(base), index)
    }

    fn vector_component_name(
        &self,
        base: naga::Handle<naga::Expression>,
        index: u32,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<char> {
        self.component_letter_of(ctx.ty(base), index)
    }

    const SWIZZLE_LETTERS: [char; 4] = ['x', 'y', 'z', 'w'];

    /// [`swizzle_component`] under the emitter's binding rule (a bound lane prints its name), its
    /// base mapped to its value's first spelling so lanes of twins group as one vector's.
    fn swizzle_component(
        &self,
        handle: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<(naga::Handle<naga::Expression>, u32)> {
        if ctx.expr_names.contains_key(handle) {
            return None;
        }
        let types = &self.module.types;
        let (base, idx) =
            swizzle_component(handle, ctx.exprs, types, &|b| ctx.ty(b).inner_with(types))?;
        Some((ctx.twins.first_of(base).unwrap_or(base), idx))
    }

    /// The base an uncached identity-swizzle `Compose` (`vecN(b.x,..)`) collapses to as an
    /// argument, where nothing is appended and no postfix wrap applies; must agree with the
    /// identity branch of [`Self::try_compose_as_full_swizzle`].
    fn compose_identity_collapse_base(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<naga::Handle<naga::Expression>> {
        if ctx.expr_names.contains_key(expr) {
            return None;
        }
        let naga::Expression::Compose { ty, components } = &ctx.exprs[expr] else {
            return None;
        };
        if !matches!(self.module.types[*ty].inner, naga::TypeInner::Vector { .. }) {
            return None;
        }
        if components.len() < 2 || components.len() > 4 {
            return None;
        }
        let mut common_base: Option<naga::Handle<naga::Expression>> = None;
        let mut pattern: Vec<u32> = Vec::with_capacity(components.len());
        for &comp in components.iter() {
            let (base, idx) = self.swizzle_component(comp, ctx)?;
            match common_base {
                None => common_base = Some(base),
                Some(b) if b == base => {}
                _ => return None,
            }
            pattern.push(idx);
        }
        let base = common_base.unwrap();
        let src_n = self.vector_size_of(base, ctx)?;
        if pattern.len() == src_n && pattern.iter().enumerate().all(|(i, &idx)| idx == i as u32) {
            Some(base)
        } else {
            None
        }
    }

    /// A vector `Compose` as a swizzle (`vec3f(v.x,v.y,v.z)` -> `v.xyz`, an identity over a
    /// same-size vector -> `v`); `false`, with nothing appended, for any other shape.
    fn try_compose_as_full_swizzle(
        &self,
        components: &[naga::Handle<naga::Expression>],
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<bool, Error> {
        if components.len() < 2 || components.len() > 4 {
            return Ok(false);
        }

        let mut common_base: Option<naga::Handle<naga::Expression>> = None;
        let mut pattern: Vec<u32> = Vec::with_capacity(components.len());

        for &comp in components {
            if let Some((base, idx)) = self.swizzle_component(comp, ctx) {
                match common_base {
                    None => common_base = Some(base),
                    Some(b) if b == base => {}
                    _ => return Ok(false),
                }
                pattern.push(idx);
            } else {
                return Ok(false);
            }
        }

        let base = common_base.unwrap();

        let source_size = self.vector_size_of(base, ctx);
        if let Some(src_n) = source_size
            && pattern.len() == src_n
            && pattern.iter().enumerate().all(|(i, &idx)| idx == i as u32)
        {
            // The base replaces the whole `Compose`, which its parent did not parenthesise, so an
            // operator base keeps the postfix parens.
            self.emit_postfix_base_into(base, ctx, out)?;
            return Ok(true);
        }

        self.emit_postfix_base_into(base, ctx, out)?;
        out.push('.');
        for &idx in &pattern {
            out.push(Self::SWIZZLE_LETTERS[idx as usize]);
        }
        Ok(true)
    }

    /// The components with each run of same-base lanes as one swizzle (`v.x,v.y` -> `v.xy`);
    /// `false`, with nothing written, when no run forms.
    fn emit_compose_grouped(
        &self,
        s: &mut String,
        components: &[naga::Handle<naga::Expression>],
        ctx: &mut FunctionCtx<'a, '_>,
    ) -> Result<bool, Error> {
        let mut groups: Vec<ComposeGroup> = Vec::new();
        let mut i = 0;
        while i < components.len() {
            if let Some((base, idx)) = self.swizzle_component(components[i], ctx) {
                let mut indices = vec![idx];
                let mut j = i + 1;
                while j < components.len() {
                    if let Some((b2, idx2)) = self.swizzle_component(components[j], ctx)
                        && b2 == base
                    {
                        indices.push(idx2);
                        j += 1;
                        continue;
                    }
                    break;
                }
                if indices.len() >= 2 {
                    groups.push(ComposeGroup::Swizzle { base, indices });
                    i = j;
                    continue;
                }
            }
            groups.push(ComposeGroup::Single(components[i]));
            i += 1;
        }

        if !groups
            .iter()
            .any(|g| matches!(g, ComposeGroup::Swizzle { .. }))
        {
            return Ok(false);
        }

        let sep = self.comma_sep();
        let mut first = true;
        for group in &groups {
            if !first {
                s.push_str(sep);
            }
            first = false;
            match group {
                ComposeGroup::Swizzle { base, indices } => {
                    self.emit_postfix_base_into(*base, ctx, s)?;
                    s.push('.');
                    for &idx in indices {
                        s.push(Self::SWIZZLE_LETTERS[idx as usize]);
                    }
                }
                ComposeGroup::Single(handle) => {
                    self.emit_constructor_arg_into(*handle, ctx, s)?;
                }
            }
        }

        Ok(true)
    }

    /// Lane count of `expr`'s vector or pointer-to-vector type.
    fn vector_size_of(
        &self,
        expr: naga::Handle<naga::Expression>,
        ctx: &FunctionCtx<'a, '_>,
    ) -> Option<usize> {
        let inner = ctx.ty(expr).inner_with(&self.module.types);
        match inner {
            naga::TypeInner::Vector { size, .. } => Some(*size as usize),
            naga::TypeInner::Pointer { base: bty, .. } => {
                if let naga::TypeInner::Vector { size, .. } = self.module.types[*bty].inner {
                    Some(size as usize)
                } else {
                    None
                }
            }
            naga::TypeInner::ValuePointer {
                size: Some(size), ..
            } => Some(*size as usize),
            _ => None,
        }
    }

    // MARK: Scalar hinting

    /// `expr` with its bare literals (through `+`/`-`) typed as `hint`, for a position naga's
    /// lowerer gives no expected type (`rayQueryGenerateIntersection`'s `hit_t`, a subgroup
    /// operand), where a bare `1` would concretize to i32.
    pub(super) fn emit_expr_with_scalar_hint_into(
        &self,
        expr: naga::Handle<naga::Expression>,
        hint: Option<naga::Scalar>,
        ctx: &mut FunctionCtx<'a, '_>,
        out: &mut String,
    ) -> Result<(), Error> {
        if !ctx.expr_names.contains_key(expr)
            && let Some(scalar) = hint
        {
            match ctx.exprs[expr] {
                naga::Expression::Binary { op, left, right }
                    if matches!(
                        op,
                        naga::BinaryOperator::Add | naga::BinaryOperator::Subtract
                    ) =>
                {
                    let arena = &ctx.exprs;
                    let lc = ctx.expr_names.contains_key(left);
                    let rc = ctx.expr_names.contains_key(right);
                    let wrap_l = child_needs_parens(left, arena, op, false, lc);
                    let wrap_r = child_needs_parens(right, arena, op, true, rc);
                    ctx.wrapped_operands(
                        left,
                        child_needs_parens(left, arena, op, false, false),
                        right,
                        child_needs_parens(right, arena, op, true, false),
                    );
                    let op_str = binary_op_str(op);
                    let sp = self.bin_op_sep();
                    return self.push_binary(
                        out,
                        ctx,
                        Operand::Hinted(left, Some(scalar)),
                        Operand::Hinted(right, Some(scalar)),
                        op_str,
                        sp,
                        wrap_l,
                        wrap_r,
                        false,
                    );
                }
                naga::Expression::Literal(_) | naga::Expression::Constant(_) => {
                    if let Some(lit) = self.inline_scalar_literal(expr, ctx) {
                        self.push_literal_at(lit, LiteralSite::Hinted(scalar), out);
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        self.emit_expr_into(expr, ctx, out)
    }
}

/// Swizzle-grouped Compose components.
enum ComposeGroup {
    /// >=2 consecutive components indexing the same vector base.
    Swizzle {
        base: naga::Handle<naga::Expression>,
        indices: Vec<u32>,
    },
    Single(naga::Handle<naga::Expression>),
}

// WGSL operator precedence (<https://www.w3.org/TR/WGSL/#operator-precedence>),
// higher binds tighter.

const PREC_SHIFT: u8 = 8;
const PREC_ADDITIVE: u8 = 9;
const PREC_MULTIPLICATIVE: u8 = 10;
const PREC_UNARY: u8 = 11;

// MARK: Binary-operator rendering

/// Higher binds tighter; ties and the non-associative grammar levels are the caller's job.
fn binary_precedence(op: naga::BinaryOperator) -> u8 {
    use naga::BinaryOperator as B;
    match op {
        B::LogicalOr => 1,
        B::LogicalAnd => 2,
        B::InclusiveOr => 3,
        B::ExclusiveOr => 4,
        B::And => 5,
        B::Equal | B::NotEqual => 6,
        B::Less | B::LessEqual | B::Greater | B::GreaterEqual => 7,
        B::ShiftLeft | B::ShiftRight => PREC_SHIFT,
        B::Add | B::Subtract => PREC_ADDITIVE,
        B::Multiply | B::Divide | B::Modulo => PREC_MULTIPLICATIVE,
    }
}

fn binary_op_str(op: naga::BinaryOperator) -> &'static str {
    use naga::BinaryOperator as B;
    match op {
        B::Add => "+",
        B::Subtract => "-",
        B::Multiply => "*",
        B::Divide => "/",
        B::Modulo => "%",
        B::Equal => "==",
        B::NotEqual => "!=",
        B::Less => "<",
        B::LessEqual => "<=",
        B::Greater => ">",
        B::GreaterEqual => ">=",
        B::And => "&",
        B::ExclusiveOr => "^",
        B::InclusiveOr => "|",
        B::LogicalAnd => "&&",
        B::LogicalOr => "||",
        B::ShiftLeft => "<<",
        B::ShiftRight => ">>",
    }
}

/// Whether a child of `parent_op` needs parens: precedence, associativity, and the WGSL grammar
/// levels that take no bare binary operand (bitwise, shift, comparison, mixed `&&`/`||`).
pub(super) fn child_needs_parens(
    child: naga::Handle<naga::Expression>,
    arena: &naga::Arena<naga::Expression>,
    parent_op: naga::BinaryOperator,
    is_right: bool,
    is_cached: bool,
) -> bool {
    if is_cached {
        return false;
    }
    let child_op = match &arena[child] {
        naga::Expression::Binary { op, .. } => Some(*op),
        _ => None,
    };
    let child_prec = match &arena[child] {
        naga::Expression::Binary { op, .. } => binary_precedence(*op),
        naga::Expression::Unary { .. } => PREC_UNARY,
        _ => return false,
    };
    let parent_prec = binary_precedence(parent_op);

    // Bitwise operands are `unary_expression`s: any binary child (`a^b-1u`) passes naga's
    // self-check and fails Tint/Dawn. Left recursion keeps a same-operator left child bare
    // (`a&b&c`).
    if matches!(
        parent_op,
        naga::BinaryOperator::And
            | naga::BinaryOperator::ExclusiveOr
            | naga::BinaryOperator::InclusiveOr
    ) {
        return match child_op {
            Some(op) => is_right || op != parent_op,
            // Unary / atom children already satisfy `unary_expression`.
            None => false,
        };
    }

    // WGSL shift operators require `unary_expression` on both sides.
    if matches!(
        parent_op,
        naga::BinaryOperator::ShiftLeft | naga::BinaryOperator::ShiftRight
    ) {
        return child_prec < PREC_UNARY;
    }

    // The comparisons share one non-associative level over `shift_expression`s, so a comparison
    // child is wrapped though naga round-trips `a<b==c<d` (Tint: "mixing '<' and '==' requires
    // parenthesis"); hence `< PREC_SHIFT`, as `==`/`!=` rank apart from the other four here.
    if matches!(
        parent_op,
        naga::BinaryOperator::Less
            | naga::BinaryOperator::LessEqual
            | naga::BinaryOperator::Greater
            | naga::BinaryOperator::GreaterEqual
            | naga::BinaryOperator::Equal
            | naga::BinaryOperator::NotEqual
    ) {
        // `a<b>>c` scans as the template `a<b>` then `>c` (naga rejects it too), so a `>>` right
        // child of `<` is wrapped; deeper it is parenthesised already, and a `>` child would be
        // an untypeable bool.
        if parent_op == naga::BinaryOperator::Less
            && is_right
            && child_op == Some(naga::BinaryOperator::ShiftRight)
        {
            return true;
        }
        return child_prec < PREC_SHIFT;
    }

    // `&&`/`||` operands are `relational_expression`s: a logical or bitwise child is wrapped (naga
    // round-trips it bare; Tint: "mixing '|' and '&&' requires parenthesis").
    if matches!(
        parent_op,
        naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::LogicalOr
    ) {
        return match child_op {
            // A same-operator right child stays wrapped: re-grouping the chain would perturb
            // idempotence.
            Some(naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::LogicalOr) => {
                child_op != Some(parent_op) || is_right
            }
            // Reachable: `bool | bool` is legal and the short-circuit re-sugar builds `(a|b)&&c`.
            Some(
                naga::BinaryOperator::InclusiveOr
                | naga::BinaryOperator::ExclusiveOr
                | naga::BinaryOperator::And,
            ) => true,
            _ => false,
        };
    }

    // Left-associative: a left child needs parens below the parent, a right
    // child at or below it (preserving the tree shape).
    if is_right {
        child_prec <= parent_prec
    } else {
        child_prec < parent_prec
    }
}

/// Every binary operator binds looser than a unary one.
pub(super) fn unary_child_needs_parens(
    child: naga::Handle<naga::Expression>,
    arena: &naga::Arena<naga::Expression>,
    is_cached: bool,
) -> bool {
    !is_cached && matches!(arena[child], naga::Expression::Binary { .. })
}

/// An operand of [`Generator::push_binary`], rendered where it stands.
enum Operand {
    Value(naga::Handle<naga::Expression>),
    /// A literal at its site.
    Literal(naga::Literal, LiteralSite),
    /// The value spelled with its own type: a literal typed, a constructor pinned, anything else
    /// converted.
    Concrete(naga::Handle<naga::Expression>),
    /// The value with every bare literal in it spelled to the hint.
    Hinted(naga::Handle<naga::Expression>, Option<naga::Scalar>),
    /// The bare `0` a zero vector elides to under a mixed operator.
    Zero,
}

/// What a splat operand of an arithmetic binary elides to.
#[derive(Clone, Copy)]
enum Elided {
    Scalar(naga::Handle<naga::Expression>),
    Zero,
}

// MARK: Splat detection

/// `(base, component)` of a swizzle-groupable `Compose` lane: an `AccessIndex` on a vector value,
/// or a `Load` of one through a pointer to a vector. One shape for the emitter and the reference
/// census, each resolving types (`ty_of`) and applying its own binding rule.
pub(super) fn swizzle_component<'a>(
    handle: naga::Handle<naga::Expression>,
    arena: &naga::Arena<naga::Expression>,
    types: &'a naga::UniqueArena<naga::Type>,
    ty_of: &dyn Fn(naga::Handle<naga::Expression>) -> &'a naga::TypeInner,
) -> Option<(naga::Handle<naga::Expression>, u32)> {
    if let naga::Expression::AccessIndex { base, index } = arena[handle]
        && index <= 3
        && matches!(ty_of(base), naga::TypeInner::Vector { .. })
    {
        return Some((base, index));
    }
    if let naga::Expression::Load { pointer } = arena[handle]
        && let naga::Expression::AccessIndex { base, index } = arena[pointer]
        && index <= 3
    {
        let inner = ty_of(base);
        let is_ptr_to_vec =
            matches!(
                inner,
                naga::TypeInner::Pointer { base: bty, .. }
                    if matches!(types[*bty].inner, naga::TypeInner::Vector { .. })
            ) || matches!(inner, naga::TypeInner::ValuePointer { size: Some(_), .. });
        if is_ptr_to_vec {
            return Some((base, index));
        }
    }
    None
}

/// Whether every lane of a vector `Compose` is provably one value (one handle, or
/// [`exprs_splat_eq`]), printing as the splat `vec3f(x)`. A lane `bound` to a name equals only
/// itself: spelling another lane's literal for it would hand tint the const-expression a hazard
/// `let` keeps at runtime (`normalize(vec3f())` fails shader creation). Censuses pass `|_| false`.
pub(super) fn compose_is_splat(
    components: &[naga::Handle<naga::Expression>],
    arena: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
) -> bool {
    debug_assert!(components.len() > 1);
    let first = components[0];
    if components[1..].iter().all(|&c| c == first) {
        return true;
    }
    components[1..]
        .iter()
        .all(|&c| lanes_render_equal(first, c, arena, bound))
}

/// [`exprs_splat_eq`] on handles; a bound lane equals only its own handle.
fn lanes_render_equal(
    a: naga::Handle<naga::Expression>,
    b: naga::Handle<naga::Expression>,
    arena: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
) -> bool {
    if bound(a) || bound(b) {
        a == b
    } else {
        exprs_splat_eq(&arena[a], &arena[b])
    }
}

/// A lane of a flat matrix (`mat2x2f(a,b,c,d)`) or constant vector constructor: a constructor
/// argument, a zero column's or sub-vector's zero, an evaluated literal, or lane `i` of a vector
/// (`v.x`).
#[derive(Clone, Copy)]
pub(super) enum FlatLane {
    Expr(naga::Handle<naga::Expression>),
    Zero,
    Literal(naga::Literal),
    Lane(naga::Handle<naga::Expression>, u8),
}

/// A literal with a spelling: every integer and bool, a finite float.
fn literal_is_finite(l: naga::Literal) -> bool {
    use naga::Literal as L;
    match l {
        L::F16(v) => v.is_finite(),
        L::F32(v) => v.is_finite(),
        L::F64(v) | L::AbstractFloat(v) => v.is_finite(),
        _ => true,
    }
}

/// Column-major lanes for the flat form `mat2x2f(a,b,c,d)` when every column is an unbound
/// (`bound`, as in [`compose_is_splat`]) `vecR` `Compose` of `R` components, necessarily scalars,
/// or that vector's zero value; `None` keeps the column form. The flat form regroups the leaves
/// the column form prints (a zero column gives a `0` per row), so both lower to the same IR.
pub(super) fn matrix_flatten_scalars(
    ty: naga::Handle<naga::Type>,
    components: &[naga::Handle<naga::Expression>],
    types: &naga::UniqueArena<naga::Type>,
    arena: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
) -> Option<Vec<FlatLane>> {
    let naga::TypeInner::Matrix { columns, rows, .. } = types[ty].inner else {
        return None;
    };
    if components.len() != columns as usize {
        return None;
    }
    let rows = rows as usize;
    let mut flat = Vec::with_capacity(columns as usize * rows);
    for &col in components {
        if bound(col) {
            return None;
        }
        match &arena[col] {
            naga::Expression::Compose {
                ty: col_ty,
                components: sub,
            } => {
                let naga::TypeInner::Vector { size, .. } = types[*col_ty].inner else {
                    return None;
                };
                if size as usize != rows || sub.len() != rows {
                    return None;
                }
                flat.extend(sub.iter().map(|&h| FlatLane::Expr(h)));
            }
            naga::Expression::ZeroValue(col_ty) => {
                let naga::TypeInner::Vector { size, .. } = types[*col_ty].inner else {
                    return None;
                };
                if size as usize != rows {
                    return None;
                }
                flat.extend(std::iter::repeat_n(FlatLane::Zero, rows));
            }
            _ => return None,
        }
    }
    Some(flat)
}

/// Bit-exact `+0` or integer `0`: folding `-0.0` into `T()` would flip its sign, and `Bool` is
/// excluded so the fold never removes a `false` a constructor needs.
fn literal_is_strict_numeric_zero(l: naga::Literal) -> bool {
    matches!(zero_of(&l), Some(Zero::Positive | Zero::Integer))
}

/// Provably all `+0` (strict-zero literals, zero values, splats and composes of them) with no lane
/// `bound` (as in [`compose_is_splat`]): the `vec2f(0,0)` -> `vec2f()` fold.
pub(super) fn compose_is_all_zero(
    h: naga::Handle<naga::Expression>,
    arena: &naga::Arena<naga::Expression>,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
) -> bool {
    use naga::Expression as E;
    if bound(h) {
        return false;
    }
    match &arena[h] {
        E::Literal(l) => literal_is_strict_numeric_zero(*l),
        E::ZeroValue(_) => true,
        E::Splat { value, .. } => compose_is_all_zero(*value, arena, bound),
        E::Compose { components, .. } => components
            .iter()
            .all(|&c| compose_is_all_zero(c, arena, bound)),
        _ => false,
    }
}

/// The `(start, len)` runs of equal lanes of an `n`-lane vector `Compose` whose lanes are all
/// scalars and some run 2 to `n - 1` long, else `None`: one rule for the emitter and the alias
/// planner.
pub(super) fn subsplat_runs(
    components: &[naga::Handle<naga::Expression>],
    arena: &naga::Arena<naga::Expression>,
    n: usize,
    is_scalar: impl Fn(naga::Handle<naga::Expression>) -> bool,
    bound: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
) -> Option<Vec<(usize, usize)>> {
    if components.len() != n || !components.iter().all(|&c| is_scalar(c)) {
        return None;
    }
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && lanes_render_equal(components[i], components[j], arena, bound) {
            j += 1;
        }
        runs.push((i, j - i));
        i = j;
    }
    runs.iter().any(|&(_, k)| k >= 2 && k < n).then_some(runs)
}

/// Conservative value equality for splat and run collapse: bit-identical literals (`-0.0` is not
/// `+0.0`), one `Constant` or `Override`, or zero values of one type; any other pair is unequal,
/// so no impure or order-sensitive lane is shared.
fn exprs_splat_eq(a: &naga::Expression, b: &naga::Expression) -> bool {
    use naga::Expression as E;
    match (a, b) {
        (E::Literal(la), E::Literal(lb)) => literal_bit_eq(la, lb),
        (E::Constant(ha), E::Constant(hb)) => ha == hb,
        (E::Override(ha), E::Override(hb)) => ha == hb,
        (E::ZeroValue(ta), E::ZeroValue(tb)) => ta == tb,
        _ => false,
    }
}

fn type_inner_scalar(inner: &naga::TypeInner) -> Option<naga::Scalar> {
    match inner {
        naga::TypeInner::Scalar(s) => Some(*s),
        naga::TypeInner::Vector { scalar, .. } => Some(*scalar),
        _ => None,
    }
}

/// The negated comparison; an ordered one is NaN-unsafe on floats, which the caller checks.
fn flip_comparison(op: naga::BinaryOperator) -> Option<naga::BinaryOperator> {
    use naga::BinaryOperator as B;
    match op {
        B::Less => Some(B::GreaterEqual),
        B::LessEqual => Some(B::Greater),
        B::Greater => Some(B::LessEqual),
        B::GreaterEqual => Some(B::Less),
        B::Equal => Some(B::NotEqual),
        B::NotEqual => Some(B::Equal),
        _ => None,
    }
}

/// The operators with scalar-vector overloads, where a splat operand may elide to its scalar.
pub(super) fn is_arithmetic_op(op: naga::BinaryOperator) -> bool {
    use naga::BinaryOperator as B;
    matches!(
        op,
        B::Add | B::Subtract | B::Multiply | B::Divide | B::Modulo
    )
}
