//! Const-expression hazards (`const_hazard`) and unpinned literal positions: naga accepts the
//! naive emission tint rejects, so the assertions read the text.

use super::helpers::*;

fn minify(src: &str) -> String {
    let out = crate::run(src, &Config::default()).expect("run failed");
    assert!(
        out.report.bailout.is_none(),
        "unexpected bailout: {}",
        out.source
    );
    assert_valid_wgsl(&out.source);
    out.source
}

const HEAD: &str = "@group(0)@binding(0) var<storage,read_write> out: array<u32>;\
    @group(0)@binding(1) var<storage,read> inp: array<u32>;\
    @compute @workgroup_size(1) fn main() {";

fn body(stmts: &str) -> String {
    format!("{HEAD}{stmts}}}")
}

/// The name bound to `value`, found by its initializer; a hazard binding is a `var` where the
/// module declares an override.
fn bound_name(out: &str, value: &str) -> String {
    let needle = format!("={value};");
    let end = out
        .find(&needle)
        .unwrap_or_else(|| panic!("no `let ..={value};` in {out}"));
    let start = ["let ", "var "]
        .iter()
        .filter_map(|keyword| out[..end].rfind(keyword))
        .max()
        .expect("binding is a let or a var")
        + 4;
    out[start..end].split(':').next().unwrap().to_string()
}

#[test]
fn bitcast_of_inf_bits_binds_the_literal() {
    // tint rejects the const `bitcast<f32>(2139095040u)`: "value inf cannot be represented".
    let out = minify(&body(
        "let bits = 0x7f800000u; out[0] = bitcast<u32>(bitcast<f32>(bits) * f32(inp[1]));",
    ));
    let n = bound_name(&out, "2139095040u");
    assert!(
        out.contains(&format!("bitcast<f32>({n})")),
        "inf bits must be let-bound before the bitcast: {out}"
    );
}

#[test]
fn vector_bitcast_checks_every_lane() {
    let out = minify(&body(
        "let bits = vec2u(0x7f800000u, 1u); \
         out[0] = bitcast<u32>(bitcast<vec2f>(bits).x * f32(inp[1]));",
    ));
    let n = bound_name(&out, "vec2u(2139095040,1)");
    assert!(
        out.contains(&format!("let {n}=vec2u(")) && out.contains(&format!("bitcast<vec2f>({n})")),
        "a typed constructor operand binds with no annotation: {out}"
    );
}

#[test]
fn binding_is_scoped_to_its_block() {
    // One literal handle serves both arms and the tail.
    let out = minify(&body(
        "let a = 0x7f800000u; \
         if (inp[1] > 3u) { out[0] = bitcast<u32>(bitcast<f32>(a)); } \
         else { out[1] = bitcast<u32>(bitcast<f32>(a) * 2.0); } \
         out[2] = a;",
    ));
    assert!(
        out.ends_with("A[2]=2139095040;}"),
        "tail use after the arms must inline the literal again: {out}"
    );
}

#[test]
fn float_overflow_and_domain_errors_bind() {
    for (stmt, value, consumer) in [
        (
            "let big = 1e38; out[0] = bitcast<u32>(big * 10.0 + f32(inp[1]));",
            "1e38",
            "bitcast<u32>({n}*10+",
        ),
        (
            "let s = -1.0; out[0] = bitcast<u32>(sqrt(s)) + inp[1];",
            "-1f",
            "sqrt({n})",
        ),
        (
            "let l = 0.0; out[0] = bitcast<u32>(log(l)) + inp[1];",
            "0f",
            "log({n})",
        ),
        ("let z = 0.0; out[0] = u32(1.0 / z);", "1f", "u32({n}/0)"),
        (
            "let q = 1e10; out[0] = bitcast<u32>(quantizeToF16(q)) + inp[1];",
            "1e10",
            "quantizeToF16({n})",
        ),
        (
            "let b = 0x7c007c00u; out[0] = bitcast<u32>(unpack2x16float(b).x) + inp[1];",
            "2080406528u",
            "unpack2x16float({n})",
        ),
    ] {
        let out = minify(&body(stmt));
        let n = bound_name(&out, value);
        let needle = consumer.replace("{n}", &n);
        assert!(
            out.contains(&needle),
            "{stmt}\n  expected {needle}\n  got {out}"
        );
    }
}

#[test]
fn benign_all_constant_expressions_stay_inline() {
    let out = minify(&body(
        "let v = vec2f(3.0); out[0] = u32(select(0.0, 1.0, all(v > vec2f(5.0))) + f32(inp[1]));",
    ));
    assert!(
        !out.contains("let "),
        "no binding for a benign comparison: {out}"
    );
}

#[test]
fn builtin_argument_rules_bind_the_checked_operand() {
    for (stmt, value, consumer) in [
        (
            "let o = 40u; out[0] = extractBits(inp[1], o, 1u);",
            "40u",
            ",{n},1)",
        ),
        (
            "let o = 30u; out[0] = extractBits(inp[1], o, 10u);",
            "30u",
            ",{n},10)",
        ),
        (
            "let o = 30u; out[0] = insertBits(inp[1], 1u, o, 10u);",
            "30u",
            ",1u,{n},10)",
        ),
        (
            "let lo = 5u; out[0] = clamp(inp[1], lo, 1u);",
            "5u",
            ",{n},1)",
        ),
        (
            "let e0 = 1.0; out[0] = u32(smoothstep(e0, 1.0, f32(inp[1])));",
            "1f",
            "smoothstep({n},1,",
        ),
        (
            "let ex = 200i; out[0] = bitcast<u32>(ldexp(f32(inp[1]), ex));",
            "200",
            ",{n}))",
        ),
        // All-constant call: the checked operand (not the first) binds.
        (
            "let ex = 200i; out[0] = bitcast<u32>(ldexp(1.0, ex)) + inp[1];",
            "200",
            "ldexp(1,{n})",
        ),
    ] {
        let out = minify(&body(stmt));
        let n = bound_name(&out, value);
        let needle = consumer.replace("{n}", &n);
        assert!(
            out.contains(&needle),
            "{stmt}\n  expected {needle}\n  got {out}"
        );
    }
}

/// naga checks a constant pair against the operand's own bit width: a 16-bit operand binds what
/// a 32-bit one keeps inline.
#[test]
fn a_bit_range_binds_by_the_operand_width() {
    let int16 = |stmts: &str| minify(&format!("enable wgpu_int16;{}", body(stmts)));
    let out = int16("let o = 4u; out[0] = u32(extractBits(i16(5), o, 16u)) + inp[1];");
    let n = bound_name(&out, "4u");
    assert!(
        out.contains(&format!("extractBits(i16(5),{n},16)")),
        "{out}"
    );
    let out = int16("let o = 8u; out[0] = u32(insertBits(u16(7), u16(3), o, 12u)) + inp[1];");
    let n = bound_name(&out, "8u");
    assert!(out.contains(&format!(",{n},12)")), "{out}");
    let out = minify(&body(
        "let c = 20u; out[0] = extractBits(5u, 0u, c) + inp[1];",
    ));
    assert!(out.contains("extractBits(5u,0,20)"), "{out}");
}

#[test]
fn f16_conversion_out_of_range_binds() {
    let out = minify(
        "enable f16; @group(0)@binding(0) var<storage,read_write> out: array<u32>;\
         @compute @workgroup_size(1) fn main() { let w = 65536.0; \
         out[0] = bitcast<u32>(f32(f16(w) + f16(out[1]))); }",
    );
    let n = bound_name(&out, "65536f");
    assert!(
        out.contains(&format!("f16({n})")),
        "65536 exceeds f16 range: the operand must bind: {out}"
    );
}

#[test]
fn f16_conversion_of_an_opaque_integer_binds() {
    let out = minify(
        "enable f16; @group(0)@binding(0) var<storage,read_write> out: array<f16>;\
         @compute @workgroup_size(1) fn main() { var v = unpack4xI8(0x7f7f7f7fu).x; \
         out[0] = f16(v); }",
    );
    assert!(
        out.contains("let ") && !out.contains("f16(unpack4xI8"),
        "an opaque integer must bind before its conversion to f16: {out}"
    );
    let out = minify(&body(
        "var v = unpack4xI8(0x7f7f7f7fu).x; out[0] = u32(f32(v));",
    ));
    assert!(
        !out.contains("let ") && out.contains("f32(unpack4xI8("),
        "f32 spans every integer type, so nothing binds: {out}"
    );
}

#[test]
fn integer_reinterpretation_of_a_literal_folds_to_its_value() {
    let out = minify(&body("let w = 3000000000u; out[0] = u32(i32(w)) + inp[1];"));
    assert!(out.contains("=3000000000+"), "{out}");
    let out = minify(&body("let w = -1i; out[0] = u32(w) + inp[1];"));
    assert!(out.contains("=4294967295+"), "{out}");
}

#[test]
fn shift_left_operand_literal_keeps_its_suffix() {
    let out = minify(&body("let a = 4294967295u; out[0] = a >> (inp[1] & 31u);"));
    assert!(out.contains("4294967295u>>"), "{out}");
    let out = minify(&body("let a = 100u; out[0] = a >> (inp[1] & 31u);"));
    assert!(out.contains("100u>>"), "{out}");
}

#[test]
fn extract_bits_value_literal_keeps_its_suffix() {
    let out = minify(&body(
        "let e = 5u; out[0] = extractBits(e, inp[1] & 7u, 3u);",
    ));
    assert!(out.contains("extractBits(5u,"), "{out}");
    let out = minify(&body(
        "let e = 5u; out[0] = insertBits(inp[2], e, inp[1] & 7u, 3u);",
    ));
    assert!(out.contains(",5u,"), "{out}");
}

#[test]
fn hazard_bound_output_is_idempotent() {
    let first = minify(&body(
        "let bits = 0x7fc00000u; let f = bitcast<f32>(bits); out[0] = u32(f != f);",
    ));
    let second = minify(&first);
    assert_eq!(first, second);
}

#[test]
fn for_header_hazard_binds_before_the_loop() {
    let out = minify(&body(
        "let bits = 0x7f800000u;          for (var i = 0u; bitcast<f32>(bits) > f32(i) && i < 4u; i++) { out[i] = i + inp[1]; }",
    ));
    let n = bound_name(&out, "2139095040u");
    let bind = out.find(&format!("let {n}=")).unwrap();
    let head = out.find("for(").unwrap();
    assert!(
        bind < head && out.contains(&format!("bitcast<f32>({n})>")),
        "{out}"
    );
}

#[test]
fn for_shaped_loop_body_releases_its_bindings() {
    let out = minify(&body(
        "let a = 0x7f800000u; var i = 0u; \
         loop { if (i >= 2u) { break; } \
         out[i] = bitcast<u32>(bitcast<f32>(a) * f32(i)); \
         continuing { i++; } } \
         out[3] = bitcast<u32>(bitcast<f32>(a));",
    ));
    assert_eq!(
        out.matches("=2139095040u;").count(),
        2,
        "one binding inside the loop and a fresh one for the tail: {out}"
    );
}

#[test]
fn ldexp_limit_follows_the_float_width() {
    let out = minify(
        "enable f16; @group(0)@binding(0) var<storage,read_write> out: array<u32>; \
         @compute @workgroup_size(1) fn main() { let e = 20i; \
         out[0] = u32(ldexp(f16(out[1]), e)) + out[1]; }",
    );
    let n = bound_name(&out, "20");
    assert!(
        out.contains(&format!(",{n}))")),
        "f16 ldexp allows 16 at most: {out}"
    );
    let out = minify(&body("let e = 20i; out[0] = u32(ldexp(f32(inp[1]), e));"));
    assert!(
        out.contains("ldexp(f32(a[1]),20)"),
        "f32 ldexp allows 128: {out}"
    );
}

/// Inlining `f(-100i)` makes both shift operands constant, the amount behind `unpack4xU8`, which
/// neither evaluator models; `load_dedup` forwards nothing into a shift amount, so a `var` cannot.
#[test]
fn unmodeled_constant_shift_amount_binds_the_shifted_literal() {
    let out: String = compact_with_passes(
        "@group(0)@binding(0) var<storage,read_write> out: array<u32>;\
         fn f(v: i32) -> u32 { return u32(v << (unpack4xU8(u32(v)).x & 31u)); }\
         @compute @workgroup_size(1) fn main() { out[0] = f(-100i); }",
        Profile::Max,
    )
    .split_whitespace()
    .collect();
    assert!(out.contains("let"), "{out}");
    assert!(!out.contains("-100i<<"), "{out}");
}

#[test]
fn interior_fold_under_a_divisor_keeps_the_slot_runtime() {
    for stmts in [
        "var s: u32; out[0] = 5u / (s + 1u - 1u);",
        "var s: u32; out[0] = 5u % (s + 1u - 1u);",
        "var s: u32; out[0] = 5u >> (s + 40u - 4u);",
        "var s: u32; out[0] = 5u / ((s + 2u) * 3u - 6u);",
        "var v: vec2u; out[0] = (vec2u(5u) / (v + vec2u(1u) - vec2u(1u))).x;",
    ] {
        // `minify` rejects a bailout; the surviving local shows the slot stayed runtime.
        let out = minify(&body(stmts));
        assert!(out.contains("var "), "{out}");
    }
}

#[test]
fn interior_forward_under_a_divisor_keeps_the_slot_runtime() {
    for stmts in [
        "var s: u32 = 0u; out[0] = 5u / (s + 1u - 1u);",
        "var s: u32 = 1u; out[0] = 5u / (s - 1u);",
        "var s: u32 = 40u; out[0] = 5u >> (s - 4u);",
    ] {
        minify(&body(stmts));
    }
}

#[test]
fn forward_of_a_compound_into_a_divisor_keeps_the_slot_runtime() {
    for stmts in [
        "var a: u32 = 1u; var d: u32; d = a - 1u; out[0] = inp[0] / d; out[1] = d;",
        "var a: u32 = 1u; var d: u32; d = a - 1u; out[0] = inp[0] % d; out[1] = d;",
        "var a: u32 = 40u; var d: u32; d = a - 4u; out[0] = inp[0] >> d; out[1] = d;",
        "var a: u32 = 40u; var d: u32; d = a - 4u; out[0] = inp[0] << d; out[1] = d;",
        "var d: u32; d = u32(length(vec2f(0.0, 0.0))); out[0] = inp[0] / d; out[1] = d;",
        // A lane of a forwarded `Compose` is a value position too.
        "var a: u32 = 1u; var d: vec2u; d = vec2u(a - 1u, 3u); \
         out[0] = (vec2u(inp[0]) / d).x; out[1] = d.y;",
    ] {
        let out = minify(&body(stmts));
        assert!(out.contains("var "), "{out}");
    }
}

/// naga's validator judges each lane of a divisor constructor, const or not as a whole: a forward
/// must not fold a lane to zero (`vec2u(x, min(3u, a))`) nor bring a zero lane in (`var d =
/// vec2u(x, 0u)`), where the input shipped unoptimized or a pass run rolled back.
#[test]
fn a_divisor_constructor_lane_keeps_a_forward_out() {
    for stmts in [
        "var a: u32 = 0u; out[0] = (vec2u(inp[0]) % vec2u(inp[1], min(3u, a))).x;",
        "var d = vec2u(inp[1], 0u); out[0] = (vec2u(inp[0]) / d).x;",
    ] {
        let out = crate::run(&body(stmts), &Config::default()).expect("run failed");
        assert!(
            out.report.bailout.is_none()
                && out.report.pass_reports.iter().all(|p| p.validation_ok)
                && out.source.contains("var "),
            "{}",
            out.source
        );
    }
    for stmts in [
        "var k: u32 = 5u; out[0] = (vec2u(inp[0]) / vec2u(inp[1], k)).x;",
        "var a: u32 = 1u; out[0] = (vec2u(inp[0]) % vec2u(inp[1], min(3u, a))).x;",
    ] {
        let out = minify(&body(stmts));
        assert!(!out.contains("var "), "a safe lane still forwards: {out}");
    }
}

/// A constructor a forward brings into the slot is judged lane by lane, nested lanes included:
/// `v` read past a branch is load_dedup's to forward, and its inner `vec2i` once carried the
/// forwarded zero into naga's recursive check, rolling the pass back.
#[test]
fn a_forwarded_constructor_keeps_its_nested_zero_lane_out() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec4i>;\
        fn f(d: vec4i, c: bool) -> vec4i { var z = 0; var v = vec4i(vec2i(d.x, z), d.yz);\
        if (c) { return d % v; } return d; }\
        @compute @workgroup_size(1) fn main() { o[0] = f(o[1], o[2].x > 0); }";
    let out = crate::run(src, &Config::default()).expect("run failed");
    assert!(
        out.report.pass_reports.iter().all(|p| p.validation_ok)
            && out.source.matches("var ").count() == 1,
        "{}",
        out.source
    );
}

/// A slot reading a runtime value is no const-expression, whatever `select` picks: the input
/// check judged `inp[1] << select(zu, 40u, true)` const and shipped the input unoptimized.
#[test]
fn a_select_with_a_runtime_arm_is_no_static_error_slot() {
    for stmts in [
        "var zu: u32; out[0] = inp[1] << select(zu, 40u, true);",
        "var z: u32; out[0] = inp[1] / select(z, 0u, true);",
        "var a = array(1u, 2u, 3u); out[0] = a[select(inp[3], 5u, true)];",
    ] {
        minify(&body(stmts));
    }
}

#[test]
fn a_safe_literal_still_forwards_into_a_divisor() {
    let out = minify(&body("var k: u32 = 5u; out[0] = inp[0] / k;"));
    assert!(out.contains("/5"), "{out}");
    assert!(!out.contains("var "), "{out}");
}

#[test]
fn a_runtime_divisor_keeps_the_forwards_under_it() {
    let out = minify(&body("var i: u32 = 1u; out[0] = inp[0] / (inp[i] + 1u);"));
    assert!(out.contains("inp[1]") || out.contains("[1]"), "{out}");
    assert!(!out.contains("var "), "{out}");
}

#[test]
fn unary_over_nested_vector_constructors_binds_the_inner_one() {
    let src = "@group(0)@binding(0) var<storage,read_write> out: array<u32>;\n\
               @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {\n\
                 let v = vec4i(i32(i));\n\
                 out[0] = u32((-vec4f(v) * 2.0).x);\n\
               }";
    let bound: String = compact_with_passes(src, Profile::Max)
        .split_whitespace()
        .collect();
    assert!(!bound.contains("vec4f(vec4i("), "{bound}");
}

#[test]
fn unary_over_three_conversions_binds_below_the_outer_one() {
    let src = "@group(0)@binding(0) var<storage,read_write> out: array<u32>;\n\
               @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {\n\
                 let a = u32(i);\n\
                 out[0] = ~u32(i32(u32(a))) & 3u;\n\
               }";
    let bound: String = compact_with_passes(src, Profile::Max)
        .split_whitespace()
        .collect();
    assert!(!bound.contains("u32(i32("), "{bound}");
}

#[test]
fn a_for_header_declines_rather_than_render_the_metal_cast_shape() {
    let src = "@group(0)@binding(0) var<storage,read_write> out: array<u32>;\n\
               @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {\n\
                 var b = i32(i);\n\
                 var n = 0u;\n\
                 loop {\n\
                   let t = i32(b);\n\
                   if ((~u32(t) & 7u) <= n) { break; }\n\
                   n += 1u; b += 1;\n\
                 }\n\
                 out[0] = n;\n\
               }";
    let out: String = compact_with_passes(src, Profile::Max)
        .split_whitespace()
        .collect();
    assert!(out.contains("loop{") && !out.contains("~u32(i32("), "{out}");
}

#[test]
fn unary_over_nested_conversion_of_an_identifier_binds_the_inner_cast() {
    let src = |arg: &str| {
        format!(
            "@group(0)@binding(0) var<storage,read_write> out: array<u32>;\n\
             @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {{\n\
               out[0] = ~u32(i32({arg})) & 3u;\n\
             }}"
        )
    };
    let bound: String = compact_with_passes(&src("i"), Profile::Max)
        .split_whitespace()
        .collect();
    assert!(
        bound.contains("let") && !bound.contains("~u32(i32("),
        "{bound}"
    );
    let inline: String = compact_with_passes(&src("out[1]"), Profile::Max)
        .split_whitespace()
        .collect();
    assert!(inline.contains("~u32(i32("), "{inline}");
}

/// naga cannot evaluate `bitcast`, so the `let` survives lowering, and its inlined text is what
/// tint rejects.
#[test]
fn a_const_divisor_under_a_runtime_dividend_binds_the_divisor() {
    for (stmt, value, op) in [
        (
            "let z = bitcast<u32>(0.0); out[0] = inp[1] / z;",
            "bitcast<u32>(0f)",
            "/",
        ),
        (
            "let z = bitcast<u32>(0.0); out[0] = inp[1] % z;",
            "bitcast<u32>(0f)",
            "%",
        ),
        (
            "let s = bitcast<u32>(1e-40); out[1] = inp[2] << s;",
            "bitcast<u32>(1e-40f)",
            "<<",
        ),
    ] {
        let out = minify(&body(stmt));
        let n = bound_name(&out, value);
        assert!(
            out.contains(&format!("{op}{n};")),
            "{stmt}\n  the right operand must bind: {out}"
        );
    }
}

/// `const_fold`'s evaluator computes what `const_lanes` cannot: the forwarded value reaches a
/// bitcast as NaN bits (`bitcast<f32>(i32(3e38f))`) or an f16 conversion past 65504.
#[test]
fn a_forwarded_value_the_evaluator_computes_binds_before_its_consumer() {
    let cases = [
        (
            "@group(0)@binding(0) var<storage,read_write> o: array<f32>;\
             @compute @workgroup_size(1) fn main() { var v = 3e38; o[0] = bitcast<f32>(i32(v)); }",
            "i32(3e38f)",
            "bitcast<f32>",
        ),
        (
            "@group(0)@binding(0) var<storage,read_write> o: array<f32>;\
             @compute @workgroup_size(1) fn main() { var v = 3e38; o[0] = bitcast<f32>(u32(v)); }",
            "u32(3e38f)",
            "bitcast<f32>",
        ),
        (
            "enable f16; @group(0)@binding(0) var<storage,read_write> o: array<vec2h>;\
             @compute @workgroup_size(1) fn main() { var v: vec2i; v = vec2i(60000, 1);\
             v += vec2i(10000, 1); o[0] = vec2h(v); }",
            "vec2i(60000,1)+vec2(10000,1)",
            "vec2h",
        ),
        (
            "enable f16; @group(0)@binding(0) var<storage,read_write> o: array<vec2h>;\
             @compute @workgroup_size(1) fn main() { var v: vec2f; v = vec2f(60000.0, 1.0);\
             v += vec2f(10000.0, 1.0); o[0] = vec2h(v); }",
            "vec2f(6e4,1)+vec2(1e4,1)",
            "vec2h",
        ),
    ];
    for (src, value, consumer) in cases {
        let out = minify(src);
        let n = bound_name(&out, value);
        assert!(out.contains(&format!("{consumer}({n})")), "{out}");
    }
}

/// Under an override naga's validator judges each constant lane of a partly runtime divisor or
/// shift amount after pipeline-time evaluation: an inlined argument `min(ki,0)` divides by zero,
/// so it binds as a `var`.
#[test]
fn an_override_lane_of_a_partly_runtime_divisor_binds() {
    let cases = [
        (
            "override ki: i32 = 7; @group(0)@binding(0) var<storage,read_write> o: array<vec2i>;\
             fn f(d: vec2i, k: i32) -> vec2i { return d % vec2i(d.x, k); }\
             @compute @workgroup_size(1) fn main() { let d = o[1]; o[0] = f(d, min(ki, 0)); }",
            "min(ki,0)",
        ),
        (
            "override ku: u32 = 40u; @group(0)@binding(0) var<storage,read_write> o: array<vec2u>;\
             fn f(d: vec2u, s: u32) -> vec2u { return d << vec2u(d.x, s); }\
             @compute @workgroup_size(1) fn main() { let d = o[1]; o[0] = f(d, min(ku, 50u)); }",
            "min(ku,50)",
        ),
    ];
    for (src, value) in cases {
        let out = minify(src);
        let n = bound_name(&out, value);
        assert!(
            out.contains(&format!("var {n}")) && out.contains(&format!(".x,{n})")),
            "{out}"
        );
    }
}

#[test]
fn an_opaque_argument_rule_operand_binds() {
    let out = minify(&body(
        "let lo = unpack4xU8(84215045u).x; out[0] = clamp(inp[1], lo, 1u);",
    ));
    let n = bound_name(&out, "unpack4xU8(84215045).x");
    assert!(out.contains(&format!(",{n},1)")), "{out}");
}

#[test]
fn an_opaque_constant_index_binds() {
    let out = minify(&body(
        "let a = array<u32,4>(1u, 2u, 3u, 4u); let x = unpack4xU8(0x08000000u).w; \
         out[0] = a[x] + a[inp[0]] + a[2];",
    ));
    let n = bound_name(&out, "unpack4xU8(134217728).w");
    assert!(out.contains(&format!("[{n}]")), "{out}");
    assert!(!out.contains("[unpack4xU8("), "{out}");
    // The runtime index stays inline; the in-bounds literal one folded.
    assert_eq!(out.matches("let ").count(), 2, "{out}");
}

/// Both slots share one binding; a conversion of the override is no hazard.
#[test]
fn an_override_in_a_failable_slot_binds_once() {
    let src = format!(
        "override N: u32 = 0u; {HEAD} let n = N; \
         if n > 0u {{ out[0] = (inp[0] / n + inp[1] % n) << (n + 32u); }} \
         out[1] = u32(f32(N)) + 1u; }}"
    );
    let out = minify(&src);
    let n = bound_name(&out, "N");
    assert!(
        out.contains(&format!("/{n}+")) && out.contains(&format!("%{n})")),
        "{out}"
    );
    assert!(out.contains(&format!("<<({n}+32)")), "{out}");
    assert_eq!(out.matches("var ").count(), 1, "{out}");
    assert!(!out.contains("let "), "{out}");
    assert!(!out.contains(&format!("var {n}:")), "{out}");
    assert!(out.contains("u32(f32(N))+1"), "{out}");
}

#[test]
fn normalize_of_lanes_too_small_to_square_binds() {
    let out = minify(
        "enable f16;\
         @group(0) @binding(0) var<storage, read_write> o: array<f16>;\
         @compute @workgroup_size(1) fn main() {\
           let v = vec2h(0.0002h, 0.0h); o[0] = normalize(v).x; }",
    );
    let n = bound_name(&out, "vec2h(0x1.a38p-13,0)");
    assert!(out.contains(&format!("normalize({n})")), "{out}");
}

#[test]
fn a_4x4_determinant_binds_past_its_sum_bound() {
    let det = minify(
        "enable f16;\
         @group(0) @binding(0) var<storage, read_write> o: array<f16>;\
         @compute @workgroup_size(1) fn main() {\
           let m = mat4x4h(8.0h, 8.0h, 8.0h, 8.0h, 8.0h, -8.0h, 8.0h, -8.0h,\
                           8.0h, 8.0h, -8.0h, -8.0h, 8.0h, -8.0h, -8.0h, 8.0h);\
           o[0] = determinant(m); }",
    );
    let n = bound_name(&det, "mat4x4h(8,8,8,8,8,-8,8,-8,8,8,-8,-8,8,-8,-8,8)");
    assert!(det.contains(&format!("determinant({n})")), "{det}");
}

#[test]
fn a_break_if_condition_uses_the_hazard_binding() {
    let out = minify(&body(
        "var i: u32 = 0u; let bits = 0x7f800000u; \
         loop { i = i + 1u; continuing { break if bitcast<f32>(bits) < f32(i); } } \
         out[0] = i;",
    ));
    let n = bound_name(&out, "2139095040u");
    assert!(
        out.contains(&format!("break if bitcast<f32>({n})")),
        "{out}"
    );
}

#[test]
fn ldexp_result_overflow_binds() {
    let out = minify(&body(
        "var a = 1.0; var e = 128; out[0] = bitcast<u32>(ldexp(a, e));",
    ));
    assert!(
        !out.contains("ldexp(1f,128)") && out.contains("=1f;"),
        "the overflowing pair must not ship as a const-expression: {out}"
    );
    let ok = minify(&body(
        "var a = 1.0; var e = 127; out[0] = bitcast<u32>(ldexp(a, e));",
    ));
    assert!(ok.contains("ldexp(1f,127)"), "in range stays inline: {ok}");
}

#[test]
fn whole_float_into_integer_keeps_suffix() {
    let out = crate::run(
        &body(
            "var x = -1.0; out[0] = u32(x); var y = -2147483904.0; out[1] = bitcast<u32>(i32(y));",
        ),
        &Config::default(),
    )
    .expect("run failed");
    assert!(out.report.fallback.is_none(), "no fallback: {}", out.source);
    assert!(
        out.source.contains("u32(-1f)") && out.source.contains("i32(-2147484000f)"),
        "the conversions keep a typed operand: {}",
        out.source
    );
    let big = minify(&body(
        "var x = 2147483520.0; out[0] = bitcast<u32>(i32(x)); var y = 33554436.0; out[1] = u32(y);",
    ));
    assert!(
        big.contains("=2147483520;") && big.contains("=33554436;"),
        "large whole values fold to their exact integers: {big}"
    );
    // `cast_width4_to`'s exactly-rounded arms fold, taking the `bitcast` above along.
    let bare = minify(&body(
        "var x = 3.0; out[0] = u32(x); var y = -3.0; out[1] = bitcast<u32>(i32(y)); \
         var z = 3000000000u; out[2] = bitcast<u32>(f32(z));",
    ));
    let bits = 3000000000f32.to_bits();
    assert!(
        bare.contains("=3;")
            && bare.contains("=4294967293;")
            && bare.contains(&format!("={bits};")),
        "in-range conversions fold to their values: {bare}"
    );
}

#[test]
fn all_literal_math_call_pins_past_an_extracted_literal() {
    let mut stmts = String::from(
        "out[0] = bitcast<u32>(m(0.0, 4.0, 0.25)); \
         out[1] = bitcast<u32>(m(bitcast<f32>(inp[1]), 0.25, bitcast<f32>(inp[2])));",
    );
    for i in 2..14 {
        stmts.push_str(&format!(
            " out[{i}] = bitcast<u32>(bitcast<f32>(inp[{i}]) * 0.25);"
        ));
    }
    let src = format!(
        "fn m(a: f32, b: f32, t: f32) -> f32 {{ return mix(a, b, t); }} {}",
        body(&stmts)
    );
    let out = crate::run(&src, &Config::default()).expect("run failed");
    assert!(
        out.report.fallback.is_none() && out.report.bailout.is_none(),
        "generator text stands: {}",
        out.source
    );
    assert!(
        out.source.contains("=.25;") && out.source.contains("mix(0f,4,"),
        "first argument typed past the extracted `.25`: {}",
        out.source
    );
}

#[test]
fn all_literal_math_call_pins_one_argument() {
    let out = crate::run(
        &body(
            "var t = 0.25f; out[0] = bitcast<u32>(mix(0.0, 1.0, t)); \
               var h = 0.5f; out[1] = bitcast<u32>(smoothstep(0.0f, 1.0f, h));",
        ),
        &Config::default(),
    )
    .expect("run failed");
    assert!(out.report.fallback.is_none(), "no fallback: {}", out.source);
    assert!(
        out.source.contains("mix(0f,1,.25)") && out.source.contains("smoothstep(0f,1,.5)"),
        "one argument typed: {}",
        out.source
    );
}

#[test]
fn an_uncomputed_constant_argument_binds_under_a_failable_builtin() {
    for expr in [
        "inverseSqrt(dot(vec2f(1.0), vec2f(z)))",
        "inverseSqrt(length(vec2f(z, z)))",
        "log(dot(vec2f(1.0), vec2f(z)))",
    ] {
        let src = body(&format!("let z = 0.0; out[1] = bitcast<u32>({expr});"));
        let out = crate::run(&src, &Config::default()).expect("run failed");
        assert!(
            out.report.bailout.is_none() && out.report.fallback.is_none(),
            "{expr} must minify: {}",
            out.source
        );
        assert!(
            out.source.contains("let ") && !out.source.contains("(dot(vec2f(1),vec2f(0)))"),
            "{expr}: the uncomputed argument is bound: {}",
            out.source
        );
        // naga's front end folds the bound `dot` / `length` on re-parse, so the text settles by
        // the second run.
        let second = crate::run(&out.source, &Config::default())
            .expect("run failed")
            .source;
        let third = crate::run(&second, &Config::default())
            .expect("run failed")
            .source;
        assert!(
            second.len() <= out.source.len(),
            "{expr}: no growth: {second}"
        );
        assert_eq!(third, second, "a fixed point by the second pass: {expr}");
    }
}

/// A zero vector built from the bound `z` folds to a `ZeroValue`, which binds on its own under
/// `normalize`; a vector with a runtime lane spells `z`'s name.
#[test]
fn a_hazard_bound_zero_lane_keeps_its_name_through_the_value_folds() {
    let out = minify(&body(
        "let z = 0.0; out[0] = bitcast<u32>(log(z)); \
         out[1] = bitcast<u32>(normalize(vec3f(z)).x); \
         out[2] = bitcast<u32>(normalize(vec2f(z, z)).x); \
         out[3] = bitcast<u32>(normalize(vec4f(z, z, 1.0, f32(inp[0]))).x);",
    ));
    let n = bound_name(&out, "0f");
    assert!(
        !out.contains("normalize(vec3f())")
            && !out.contains("normalize(vec2f())")
            && out.contains(&format!("vec4({n},{n},1,")),
        "no `normalize` receives a zero const-expression; the mixed vector spells the name: {out}"
    );
    let out = minify(&body(
        "let z = 0.0; out[0] = bitcast<u32>(log(z)); \
         let f = f32(inp[0]); \
         out[1] = bitcast<u32>(log(select(z, f, inp[1] > 0u))); \
         out[2] = bitcast<u32>(inverseSqrt(dot(vec2f(1.0), vec2f(z, 0.0))));",
    ));
    let n = bound_name(&out, "0f");
    assert!(
        out.contains(&format!("select({n},")) && !out.contains("inverseSqrt(dot("),
        "the bound zero stays a name under `select`; the constant `dot` binds: {out}"
    );
}

#[test]
fn smoothstep_edges_that_overflow_the_span_stay_bound() {
    for (stmts, bound) in [
        (
            "let lo = -3e38f; let hi = 3e38f; \
             out[1] = bitcast<u32>(smoothstep(lo, hi, bitcast<f32>(inp[0])));",
            "-3e38",
        ),
        (
            "let lo = 0.0f; let hi = 1e-38f; let x = 3e38f; \
             out[2] = bitcast<u32>(smoothstep(lo, hi, x));",
            "0f",
        ),
    ] {
        let out = minify(&body(stmts));
        let name = bound_name(&out, bound);
        assert!(out.contains(&format!("smoothstep({name},")), "{out}");
    }
    let out = minify(
        "enable f16;\
         @group(0) @binding(0) var<storage, read_write> oh: array<f16>;\
         @compute @workgroup_size(1) fn main() {\
           let lo = -40000.0h; let hi = 40000.0h; oh[1] = smoothstep(lo, hi, oh[0]); }",
    );
    let name = bound_name(&out, "-4e4h");
    assert!(out.contains(&format!("smoothstep({name},")), "{out}");
}

/// naga's front end folds a const `normalize` and rejects the overflowing length, so an inline
/// call fails the self-check.
#[test]
fn normalize_of_a_vector_whose_squared_length_overflows_stays_runtime() {
    let run = |src: &str| {
        let out = crate::run(src, &Config::default()).expect("run failed");
        assert!(
            out.report.bailout.is_none() && out.report.fallback.is_none(),
            "{}",
            out.source
        );
        out.source
    };
    let out = run("enable f16;\
         @group(0) @binding(0) var<storage, read_write> oh: array<f16>;\
         @compute @workgroup_size(1) fn main() {\
           let v = vec2h(300.0h, 300.0h); oh[1] = normalize(v).x; }");
    assert!(!out.contains("normalize(vec2h("), "{out}");
    let out = run("const V = vec2f(1e20f, 1e20f);\
         @group(0) @binding(0) var<storage, read_write> ob: array<f32>;\
         @compute @workgroup_size(1) fn main() {\
           let v = V; ob[1] = normalize(v).x; ob[2] = V.y; }");
    assert!(!out.contains("normalize(A)"), "{out}");
}
