//! End-to-end regressions through [`crate::run`]: miscompiles, parser rejections, lost bytes.

use super::helpers::assert_valid_wgsl;
use crate::config::{Config, TraceConfig};

/// The CLI minifies on a big-stack worker; deep-chain fixtures overflow a debug test thread.
fn on_big_stack<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    match std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(f)
        .expect("spawn big-stack test thread")
        .join()
    {
        Ok(r) => r,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

fn minify(src: &str) -> String {
    minify_preserving(src, &[])
}

/// Keeps `preserve` by name: a helper called once would be spliced, and these fixtures test calls.
fn minify_preserving(src: &str, preserve: &[&str]) -> String {
    let src = src.to_string();
    let preserve: Vec<String> = preserve.iter().map(|s| s.to_string()).collect();
    on_big_stack(move || {
        let config = Config {
            preserve_symbols: preserve,
            ..Config::default()
        };
        let out = crate::run(&src, &config).expect("run failed");
        assert_valid_wgsl(&out.source);
        out.source
    })
}

#[test]
fn identity_fold_does_not_reorder_load_past_store() {
    let src = "@group(0)@binding(0) var<storage,read_write> data:array<u32>;\
        @compute @workgroup_size(1) fn main(){ let a=data[0]; data[0]=99u; data[1]=0u+a; }";
    let out = minify(src);
    assert!(
        out.contains("let a=A[0];A[0]=99;A[1]=0+a;"),
        "identity fold reordered a load past a store: {out}"
    );
    assert!(
        !out.contains("A[1]=A[0]"),
        "data[1] must not re-read A[0] after it is overwritten: {out}"
    );
}

#[test]
fn involution_fold_does_not_reorder_load_and_avoids_double_minus() {
    let src = "@group(0)@binding(0) var<storage,read_write> data:array<i32>;\
        @compute @workgroup_size(1) fn main(){ let a=data[0]; data[0]=99; data[1]=-(-a); }";
    let out = minify(src);
    assert!(
        out.contains("let a=A[0];A[0]=99;A[1]=- -a;"),
        "involution reordered a load past a store or emitted `--`: {out}"
    );
    assert!(
        !out.contains("--"),
        "must not emit the WGSL-reserved `--` token: {out}"
    );
}

#[test]
fn image_load_bound_before_intervening_texture_store() {
    let src = "@group(0)@binding(0) var tex: texture_storage_2d<r32float, read_write>;\
        @compute @workgroup_size(1) fn main(){\
          let c = vec2i(0,0);\
          let v = textureLoad(tex, c).x;\
          textureStore(tex, c, vec4f(99.0));\
          textureStore(tex, vec2i(1,1), vec4f(v));\
        }";
    let out = minify(src);
    assert!(
        out.contains("let a=textureLoad(A,vec2i());textureStore(A,vec2i(),"),
        "textureLoad must be bound before the intervening textureStore: {out}"
    );
}

/// A `continue` skips the body `let`, so `continuing` must recompute the shared expression.
#[test]
fn body_let_is_not_shared_into_continuing_past_continue() {
    let src = "@group(0) @binding(0) var<storage, read_write> buf: array<f32, 64>;\
        @group(0) @binding(1) var<uniform> k: f32;\
        @compute @workgroup_size(1)\
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\
            let p = f32(gid.x);\
            var i = 0u; var acc = 0.0;\
            loop {\
                if i >= 10u { break; }\
                let w = acc + p;\
                if i == 5u { continue; }\
                let a = sin(w)*cos(k) + tan(w)*sin(k);\
                buf[i] = a; buf[i + 1u] = a;\
                continuing {\
                    let b = sin(w)*cos(k) + tan(w)*sin(k);\
                    buf[0] = b; acc = acc + 1.0; i = i + 1u;\
                }\
            }\
        }";
    let out = minify(src);
    // A recompute leaves a `sin(` in `continuing`; reusing the body `let` leaves none.
    let continuing = out
        .split_once("continuing{")
        .map(|(_, rest)| rest)
        .expect("a continuing block must be emitted");
    assert!(
        continuing.contains("sin("),
        "continuing must recompute the shared expression, not reuse a body let: {out}"
    );
}

#[test]
fn neg_zero_conditional_store_is_not_dropped() {
    let src = "@fragment fn main(@location(0) c: f32, @location(1) d: f32) -> @location(0) vec4f {\
        var x: f32 = -0.0; if c > 0.5 { x = 0.0; } let r = x + d; return vec4f(r); }";
    let out = minify(src);
    assert!(
        out.contains("=-0f"),
        "the -0.0 initializer must keep its sign: {out}"
    );
    assert!(
        out.contains(">.5{") && out.contains("=0;}"),
        "the +0.0-vs--0.0 conditional store was wrongly eliminated: {out}"
    );
}

/// `rd` is preserved: its two-site clone renders shorter and would dissolve the pointer parameter.
#[test]
fn pointer_value_swizzle_is_dereferenced() {
    let src = "fn rd(q: ptr<function, vec4<f32>>) -> vec3<f32> {\
          return vec3<f32>((*q).x, (*q).y, (*q).z) * 2.0 + vec3<f32>((*q).z, (*q).y, (*q).x);\
        }\
        @fragment fn main(@location(0) k: f32) -> @location(0) vec4f {\
          var v = vec4f(k, k*2.0, k*3.0, k*4.0);\
          var w = vec4f(k*5.0, k*6.0, k*7.0, k*8.0);\
          let r = rd(&v) + rd(&w);\
          return vec4f(r, 1.0);\
        }";
    let out = minify_preserving(src, &["rd"]);
    assert!(
        out.contains("(*a).xyz"),
        "pointer-value swizzle must be dereferenced as (*p).xyz: {out}"
    );
    assert!(
        !out.contains("return a.xyz") && !out.contains("a)->vec3f{return a."),
        "must not emit a bare swizzle on a pointer value: {out}"
    );
}

#[test]
fn id_less_override_name_is_preserved_under_mangle() {
    let src = "@id(7) override has_id: f32 = 1.0;\
        override no_id: f32 = 2.0;\
        @fragment fn main() -> @location(0) vec4f { return vec4f(has_id * no_id); }";
    let out = minify(src);
    assert!(
        out.contains("override no_id:"),
        "@id-less override name must be preserved: {out}"
    );
    assert!(
        !out.contains("override has_id:"),
        "@id-bearing override should still be mangled: {out}"
    );
}

#[test]
fn subvector_compose_not_splat_elided() {
    let src = "@group(0)@binding(0) var<uniform> v: vec2f;\
        @group(0)@binding(1) var<uniform> w: vec4f;\
        @fragment fn main() -> @location(0) vec4f { let a = v; return vec4<f32>(a, a) * w; }";
    let out = minify(src);
    // The suffix may drop (the `vec2f` lanes pin f32); the two-lane shape is what matters.
    assert!(
        out.contains("vec4(A,A)*a")
            || out.contains("vec4(A,A) * a")
            || out.contains("vec4f(A,A)*a")
            || out.contains("vec4f(A,A) * a"),
        "sub-vector compose was wrongly splat-elided: {out}"
    );
}

#[test]
fn binding_array_texture_load_bound_before_store() {
    let src = "@group(0) @binding(0) var texs: binding_array<texture_storage_2d<r32uint, read_write>, 4>;\
        @compute @workgroup_size(1) fn main(){\
          let c = vec2i(0,0);\
          let v = textureLoad(texs[0], c).x;\
          textureStore(texs[0], c, vec4u(99u));\
          textureStore(texs[0], vec2i(1,1), vec4u(v));\
        }";
    let out = minify(src);
    assert!(
        out.contains("let a=textureLoad(A[0],vec2i());textureStore(A[0],vec2i(),"),
        "binding-array textureLoad must be bound before the intervening store: {out}"
    );
}

#[test]
fn inlined_pointee_load_postfix_base_is_parenthesized() {
    let src = "struct M { mx: vec4<f32>, my: vec4<f32> }\
        fn f(d: ptr<function, M>, s: f32) { let e = (*d); (*d).mx = e.mx + vec4f(s); }\
        @fragment fn main() -> @location(0) vec4f { var m: M; m.my = vec4f(1.0); f(&m, 2.0); return m.mx; }";
    let out = minify_preserving(src, &["f"]);
    // Names are mangled; the deref'd pointer is the first argument `a`.
    assert!(
        out.contains("(*a)."),
        "inlined pointee-Load postfix base must be parenthesised `(*p).field`: {out}"
    );
    assert!(
        !out.contains("*a."),
        "must not emit the WGSL-invalid unparenthesised `*ptr.field`: {out}"
    );
    assert!(
        out.matches('\n').count() <= 1,
        "output looks like the verbose naga fallback (lost minification): {out}"
    );
}

#[test]
fn immediate_address_space_is_preserved() {
    let src = "var<immediate> pc: vec4<f32>;\
        @fragment fn main() -> @location(0) vec4<f32> { return pc; }";
    let out = minify(src);
    assert!(
        out.contains("var<immediate>"),
        "var<immediate> must be preserved, not rewritten to another space: {out}"
    );
    assert!(
        !out.contains("var<private>"),
        "var<immediate> must not become var<private> (changes the data source): {out}"
    );
}

#[test]
fn enable_f16_emitted_for_surviving_f16_literal_in_conversion() {
    // No source `enable f16;`: detection injects it, and the output must re-assert it.
    let src = "@fragment fn main(@location(0) v: f32) -> @location(0) vec4<f32> { \
        let x = f16(v) + 2.0h; return vec4<f32>(f32(x), 0.0, 0.0, 1.0); }";
    let out = minify(src);
    assert!(
        out.contains("enable f16;"),
        "output uses an f16 literal but dropped `enable f16;`: {out}"
    );
}

#[test]
fn matrix_compound_assign_preserves_non_commutative_order() {
    let mm = minify(
        "@group(0)@binding(0) var<storage,read_write> m: mat3x3<f32>;\
         @group(0)@binding(1) var<storage,read> n: mat3x3<f32>;\
         @compute @workgroup_size(1) fn main() { m = n * m; }",
    );
    assert!(
        mm.contains("A=a*A;") && !mm.contains("*="),
        "mat*mat `m = n*m` was folded to a swapped `*=` (transposed product): {mm}"
    );
    let mv = minify(
        "@group(0)@binding(0) var<storage,read_write> v: vec3<f32>;\
         @group(0)@binding(1) var<storage,read> M: mat3x3<f32>;\
         @compute @workgroup_size(1) fn main() { v = M * v; }",
    );
    assert!(
        mv.contains("A=a*A;") && !mv.contains("*="),
        "mat*vec `v = M*v` was folded to a swapped `*=`: {mv}"
    );
    let ls = minify(
        "@group(0)@binding(0) var<storage,read_write> m: mat3x3<f32>;\
         @group(0)@binding(1) var<storage,read> n: mat3x3<f32>;\
         @compute @workgroup_size(1) fn main() { m = m * n; }",
    );
    assert!(
        ls.contains("A*=a;"),
        "left-self matrix `m = m*n` should still fold to `m *= n`: {ls}"
    );
    let ms = minify(
        "@group(0)@binding(0) var<storage,read_write> m: mat3x3<f32>;\
         @group(0)@binding(1) var<storage,read> k: f32;\
         @compute @workgroup_size(1) fn main() { m = k * m; }",
    );
    assert!(
        ms.contains("A*=a;"),
        "commutative matrix*scalar `m = k*m` should still fold to `m *= k`: {ms}"
    );
}

#[test]
fn f16_multiply_by_zero_is_not_mis_signed() {
    let out = minify(
        "enable f16;\
         @group(0)@binding(0) var<storage,read_write> out: array<f16, 4>;\
         @compute @workgroup_size(1) fn main() { let a = -2.0h; out[0] = a * 0.0h; }",
    );
    assert!(
        out.contains("*0;"),
        "f16 `-2.0h * 0.0h` must keep the signed product (the zero converts to its typed \
         partner), not fold to +0.0h: {out}"
    );
    assert!(
        !out.contains("A[0]=0h"),
        "f16 `-2.0h * 0.0h` was mis-signed to +0.0h: {out}"
    );
}

#[test]
fn an_ldexp_half_mantissa_keeps_its_suffix() {
    // The exponent is i32 whatever the mantissa is: bare, `ldexp(2,e)` is an f32 call.
    let out = minify(
        "enable f16;\
         @group(0)@binding(0) var<storage,read_write> o: array<f32, 2>;\
         @group(0)@binding(1) var<uniform> e: i32;\
         @compute @workgroup_size(1) fn main() { o[0] = f32(ldexp(2h, e)); }",
    );
    assert!(out.contains("ldexp(2h,"), "{out}");
}

#[test]
fn override_sized_array_does_not_abort() {
    let out = minify(
        "override O = 123;\
         alias A = array<i32, O*2>;\
         var<workgroup> W: A;\
         @compute @workgroup_size(1) fn main() { let p: ptr<workgroup, A> = &W; (*p)[0] = 42; }",
    );
    assert!(
        out.contains("array<i32,") && out.contains("var<workgroup>"),
        "override-sized workgroup array must survive minification: {out}"
    );
}

#[test]
fn void_fn_tail_switch_case_returns_are_elided() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: u32;\
        @compute @workgroup_size(1) fn main() {\
            switch o { case 0u: { o = 1u; return; } default: { o = 2u; return; } }\
        }";
    let out = minify(src);
    assert!(
        !out.contains("return"),
        "tail-position case returns are redundant in a void fn: {out}"
    );
    assert!(
        out.contains("switch"),
        "the switch itself must survive: {out}"
    );
}

#[test]
fn void_fn_arm_returns_fold_into_if_else() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: u32;\
        @compute @workgroup_size(1) fn main() {\
            if o > 3u { o = 1u; return; } else { o = 2u; return; }\
        }";
    let out = minify(src);
    assert!(
        out.contains("{A=1;}else{A=2;}") && !out.contains("return"),
        "each store keeps its own arm and no return survives: {out}"
    );
}

#[test]
fn multi_site_math_helper_is_not_duplicated() {
    let src = "fn h(x: vec2f) -> vec2f { return faceForward(x, x, x); }\
        @group(0)@binding(0) var<storage,read_write> o: vec2f;\
        @compute @workgroup_size(1) fn main() { o = h(o) + h(o.yx) + h(o * 2.0); }";
    let out = minify(src);
    assert_eq!(
        out.matches("faceForward").count(),
        1,
        "the Math body must render once, in the kept helper: {out}"
    );
}

#[test]
fn calls_to_empty_functions_dissolve() {
    let src = "fn e() {}\
        fn f() {}\
        @group(0)@binding(0) var<storage,read_write> o: u32;\
        @compute @workgroup_size(1) fn main() { e(); f(); f(); o = 1u; }";
    let out = minify(src);
    assert!(
        !out.contains("fn e") && !out.contains("fn f") && !out.contains("();"),
        "empty functions and their call sites must dissolve: {out}"
    );
}

#[test]
fn ctor_suffix_drops_only_under_a_literal_pin() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: vec4f;\
        @group(0)@binding(1) var<storage,read_write> u: vec2u;\
        @compute @workgroup_size(1) fn main() {\
            o = vec4f(0.5, o.x, o.y, o.z);\
            u = vec2u(4u, u.x);\
        }";
    let out = minify(src);
    assert!(
        out.contains("vec4(.5,"),
        "the float-form `.5` pins f32, so the suffix must drop: {out}"
    );
    assert!(
        !out.contains("vec2u(4") || out.contains("vec2("),
        "a u32 component (concrete, non-literal) may pin; bare `4` alone must not: {out}"
    );
}

#[test]
fn dead_frexp_special_type_does_not_emit_f16_enable() {
    let out = minify("enable f16; @compute @workgroup_size(1) fn m(){ let r = frexp(1.5h); }");
    assert!(
        !out.contains("enable f16;"),
        "no f16 survives DCE, so the enable must not be emitted: {out}"
    );
    let live = minify(
        "enable f16;\
         @group(0)@binding(0) var<storage,read_write> o: f32;\
         @compute @workgroup_size(1) fn m(){ o = f32(f16(o) * 2h); }",
    );
    assert!(
        live.contains("enable f16;"),
        "live f16 usage must keep the enable: {live}"
    );
}

#[test]
fn deep_single_use_chain_is_depth_capped() {
    // Distinct scalars: nothing folds the chain.
    let mut src = String::new();
    for i in 0..600 {
        src.push_str(&format!("var<private> v{i}: f32;"));
    }
    src.push_str("@group(0)@binding(0) var<storage,read_write> o: f32;");
    src.push_str("@compute @workgroup_size(1) fn main() { o = v0");
    for i in 1..600 {
        src.push_str(&format!("+v{i}"));
    }
    src.push_str("; }");
    let out = minify(&src);
    assert!(
        out.contains("let "),
        "a >512-deep chain must be split by at least one forced binding"
    );
}

/// tint counts the `break` in `if false {}` as the loop's exit; naga's self-check accepts the
/// exit-less `loop{}` a fold would leave.
#[test]
fn loop_only_exit_inside_const_false_if_is_kept() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: u32;\
        @compute @workgroup_size(1) fn main() {\
            loop { o = o + 1u; if (false) { break; } }\
        }";
    let out = minify(src);
    assert!(
        out.contains("if false{break;}"),
        "the loop's only lexical exit must survive the const-false fold: {out}"
    );
}

#[test]
fn loop_only_exit_break_if_false_is_kept() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: u32;\
        @compute @workgroup_size(1) fn main() {\
            loop { o = o + 1u; continuing { break if false; } }\
        }";
    let out = minify(src);
    assert!(
        out.contains("break if false;"),
        "the loop's only lexical exit must survive the break-if-false fold: {out}"
    );
}

#[test]
fn loop_only_exit_in_dropped_switch_case_is_kept() {
    let src = "fn f() -> u32 {\
            var i: u32 = 0u;\
            loop { i = i + 1u; switch (0u) { case 0u: { } default: { return i; } } }\
            return 0u;\
        }\
        @group(0)@binding(0) var<storage,read_write> o: u32;\
        @compute @workgroup_size(1) fn main() { o = f(); }";
    let out = minify(src);
    assert!(
        out.contains("default") && out.contains("return"),
        "the dropped switch case's return is the loop's only exit and must survive: {out}"
    );
}

#[test]
fn loop_exit_guard_does_not_block_ordinary_folds() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: u32;\
        fn g() -> u32 { if (false) { return 1u; } return 2u; }\
        @compute @workgroup_size(1) fn main() {\
            var i: u32 = 0u;\
            loop { i = i + 1u; if (false) { o = 5u; } if (i > 3u) { break; } }\
            o = g() + i;\
        }";
    let out = minify(src);
    assert!(
        !out.contains("if false"),
        "const-false ifs with no load-bearing exit must still fold: {out}"
    );
    assert!(
        !out.contains("=5"),
        "the dead store inside the folded branch must be gone: {out}"
    );
}

#[test]
fn loop_exit_shading_const_if_continue_is_kept() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: array<u32, 8>;\
        @compute @workgroup_size(1) fn main() {\
            var i: u32 = 0u;\
            loop { o[i % 8u] = i; i = i + 1u; if (true) { continue; } break; }\
        }";
    let out = minify(src);
    assert!(
        out.contains("if true{continue;}") && out.contains("break;"),
        "splicing the all-continue arm shades the trailing break from tint: {out}"
    );
}

#[test]
fn loop_exit_shading_const_switch_chain_is_kept() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: array<u32, 8>;\
        @compute @workgroup_size(1) fn main() {\
            var i: u32 = 0u;\
            loop {\
                o[i % 8u] = i; i = i + 1u;\
                switch (1i) { case 1i: { continue; } case 2i: { o[0] = 9u; } default: { } }\
                break;\
            }\
        }";
    let out = minify(src);
    assert!(
        out.contains("switch") && out.contains("break;"),
        "splicing the all-continue matched chain shades the trailing break: {out}"
    );
}

#[test]
fn loop_exit_shading_nested_case_collapse_keeps_outer_break() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: array<u32, 8>;\
        @compute @workgroup_size(1) fn main() {\
            var i: u32 = 0u;\
            loop {\
                o[i % 8u] = i; i = i + 1u;\
                switch (i32(i)) { default: { if (true) { continue; } } }\
                break;\
            }\
        }";
    let out = minify(src);
    assert!(
        out.contains("break;"),
        "the loop-level break must stay reachable after the nested collapse: {out}"
    );
}

#[test]
fn loop_exit_shading_guard_still_folds_break_splice() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: array<u32, 8>;\
        @compute @workgroup_size(1) fn main() {\
            var i: u32 = 0u;\
            loop { o[i % 8u] = i; i = i + 1u; if (true) { break; } }\
        }";
    let out = minify(src);
    assert!(
        !out.contains("if true") && out.contains("break;"),
        "an exit-carrying splice is safe and must still fold: {out}"
    );
}

#[test]
fn ray_query_candidate_read_stays_between_proceeds() {
    let src = "enable wgpu_ray_query;\
        @group(0) @binding(0) var acc: acceleration_structure;\
        @group(0) @binding(1) var<storage, read_write> out: vec4<f32>;\
        @compute @workgroup_size(1) fn main() {\
            var q: ray_query;\
            rayQueryInitialize(&q, acc, RayDesc(0u, 0xFFu, 0.1, 100.0, vec3<f32>(1.0, 2.0, 3.0), vec3<f32>(0.0, 1.0, 0.0)));\
            let p1 = rayQueryProceed(&q);\
            let i = rayQueryGetCandidateIntersection(&q);\
            let p2 = rayQueryProceed(&q);\
            out = vec4<f32>(i.t, f32(i.kind), f32(u32(p1)), f32(u32(p2)));\
        }";
    let out = minify(src);
    assert_eq!(
        out.matches("rayQueryGetCandidateIntersection").count(),
        1,
        "the stateful read must not be duplicated per use: {out}"
    );
    let first_proceed = out.find("rayQueryProceed").expect("first proceed");
    let get = out
        .find("rayQueryGetCandidateIntersection")
        .expect("intersection read");
    let second_proceed = out[first_proceed + 1..]
        .find("rayQueryProceed")
        .map(|p| p + first_proceed + 1)
        .expect("second proceed");
    assert!(
        first_proceed < get && get < second_proceed,
        "the read must stay between the two Proceeds: {out}"
    );
}

/// naga's expression validator admits a `ptr<function, ray_query>` parameter as the query operand,
/// unlike its statement validator.
#[test]
fn ray_query_read_through_pointer_param_minifies() {
    let src = "enable wgpu_ray_query;\
        @group(0) @binding(0) var acc: acceleration_structure;\
        @group(0) @binding(1) var<storage, read_write> out: f32;\
        fn get_t(p: ptr<function, ray_query>) -> f32 {\
            return rayQueryGetCommittedIntersection(p).t;\
        }\
        @compute @workgroup_size(1) fn main() {\
            var q: ray_query;\
            rayQueryInitialize(&q, acc, RayDesc(0u, 0xFFu, 0.1, 100.0, vec3<f32>(1.0, 2.0, 3.0), vec3<f32>(0.0, 1.0, 0.0)));\
            let p1 = rayQueryProceed(&q);\
            out = get_t(&q);\
        }";
    let out = minify(src);
    assert!(
        out.contains("rayQueryGetCommittedIntersection("),
        "pointer-parameter query reads must emit without a spurious `&`: {out}"
    );
}

#[test]
fn void_tail_if_use_blocks_for_init_absorption() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: f32;\
        @group(0)@binding(1) var<storage> s: f32;\
        @compute @workgroup_size(1) fn main() {\
            var i: i32;\
            o = s + 1.0;\
            i = i32(o);\
            for (; i < 10; i++) { o = o + 1.0; }\
            if s > 0.5 { o = f32(i); }\
        }";
    let out = minify(src);
    assert!(
        out.len() < src.len() - 40,
        "the scope bug ships the input verbatim (0% minification): {out}"
    );
}

#[test]
fn deep_paren_chain_is_bound_within_parser_budgets() {
    let mut expr = String::from("s");
    for _ in 0..150 {
        expr = format!("(s - {expr})");
    }
    let src = format!(
        "@group(0)@binding(0) var<storage,read_write> o: f32;\
         @group(0)@binding(1) var<storage> s: f32;\
         @compute @workgroup_size(1) fn main() {{ o = {expr}; }}"
    );
    let out = minify(&src);
    assert!(
        out.matches("let ").count() >= 2,
        "a 150-level paren chain must be split by the frame-weighted cap: {out}"
    );
}

#[test]
fn deep_for_guard_chain_falls_back_to_loop_emission() {
    let mut cond = String::from("f32(i)");
    for _ in 0..80 {
        cond = format!("abs({cond} + 0.5)");
    }
    let src = format!(
        "@group(0)@binding(0) var<storage,read_write> o: f32;\
         @compute @workgroup_size(1) fn main() {{\
             var i: i32 = 0;\
             loop {{\
                 if ({cond} > 1e30) {{ break; }}\
                 o = o + 1.0; i = i + 1;\
             }}\
         }}"
    );
    let out = minify(&src);
    assert!(
        !out.contains("for("),
        "an over-deep guard must not inline into a for-header: {out}"
    );
    assert!(
        out.matches("let ").count() >= 2,
        "the guard chain must be depth-bound on the loop path: {out}"
    );
}

#[test]
fn deep_for_preload_pointer_falls_back_to_loop_emission() {
    let mut idx = String::from("r");
    for _ in 0..90 {
        idx = format!("{idx}+r");
    }
    let src = format!(
        "@group(0)@binding(0) var<storage,read_write> o: u32;\
         @group(0)@binding(1) var<uniform> r: u32;\
         var<workgroup> wg: array<u32,8>;\
         @compute @workgroup_size(1) fn main() {{\
             for (var i: u32 = 0u; i < workgroupUniformLoad(&wg[({idx})%8u]); i = i + 1u) {{ o = o + 1u; }}\
         }}"
    );
    let out = minify(&src);
    assert!(
        !out.contains("for("),
        "an over-deep preload pointer must not inline into a for-header: {out}"
    );
    let shallow = "@group(0)@binding(0) var<storage,read_write> o: u32;\
         var<workgroup> wg: array<u32,8>;\
         @compute @workgroup_size(1) fn main() {\
             for (var i: u32 = 0u; i < workgroupUniformLoad(&wg[2]); i = i + 1u) { o = o + 1u; }\
         }";
    assert!(
        minify(shallow).contains("for("),
        "a shallow preload pointer must still convert to a for-header"
    );
}

#[test]
fn ray_query_minifies_without_baseline_abort() {
    let src = "enable wgpu_ray_query;\
        @group(0)@binding(0) var acc: acceleration_structure;\
        @group(0)@binding(1) var<storage,read_write> out: vec4<f32>;\
        @compute @workgroup_size(1) fn main(){\
            var rq: ray_query;\
            rayQueryInitialize(&rq, acc, RayDesc(4u,255u,0.1,100.0,vec3<f32>(0.0),vec3<f32>(0.0,1.0,0.0)));\
            loop { let p = rayQueryProceed(&rq); if !p { break; } }\
            let hit = rayQueryGetCommittedIntersection(&rq);\
            out = vec4<f32>(hit.t, f32(hit.kind), 0.0, 1.0);\
        }";
    let out = minify(src);
    assert!(
        out.contains("enable wgpu_ray_query;"),
        "query-only module must keep the input-faithful ray-query enable: {out}"
    );
    assert!(
        out.contains("rayQueryInitialize(&") && out.contains("rayQueryGetCommittedIntersection(&"),
        "ray-query builtins must render inline, not as `_eN` placeholders: {out}"
    );
    assert!(
        !out.contains("wgpu_ray_tracing_pipeline"),
        "no pipeline signal is present, so the pipeline enable must not appear: {out}"
    );
}

#[test]
fn ray_query_generate_intersection_hit_t_stays_f32() {
    let src = "enable wgpu_ray_query;\
        @group(0)@binding(0) var acc: acceleration_structure;\
        @compute @workgroup_size(1) fn main(){\
            var rq: ray_query;\
            rayQueryInitialize(&rq, acc, RayDesc(4u,255u,0.1,100.0,vec3<f32>(0.0),vec3<f32>(0.0,1.0,0.0)));\
            let kind = rayQueryGetCandidateIntersection(&rq).kind;\
            if kind == 3u { rayQueryGenerateIntersection(&rq, 10.0); }\
            rayQueryTerminate(&rq);\
        }";
    let out = minify(src);
    assert!(
        out.contains("rayQueryGenerateIntersection(") && out.contains("10f"),
        "hit_t must keep a typed f32 spelling (bare `10` re-parses as i32): {out}"
    );
}

#[test]
fn ray_query_vertex_return_round_trips() {
    let src = "enable wgpu_ray_query;\
        enable wgpu_ray_query_vertex_return;\
        @group(0)@binding(0) var acc: acceleration_structure<vertex_return>;\
        @group(0)@binding(1) var<storage,read_write> out: vec3<f32>;\
        @compute @workgroup_size(1) fn main(){\
            var rq: ray_query<vertex_return>;\
            rayQueryInitialize(&rq, acc, RayDesc(4u,255u,0.1,100.0,vec3<f32>(0.0),vec3<f32>(0.0,1.0,0.0)));\
            loop { let p = rayQueryProceed(&rq); if !p { break; } }\
            let verts = getCommittedHitVertexPositions(&rq);\
            out = verts[0];\
        }";
    let out = minify(src);
    assert!(
        out.contains("enable wgpu_ray_query;")
            && out.contains("enable wgpu_ray_query_vertex_return;"),
        "both ray-query enables must be emitted: {out}"
    );
    assert!(
        out.contains("ray_query<vertex_return>")
            && out.contains("acceleration_structure<vertex_return>"),
        "vertex_return type flags must survive the round trip: {out}"
    );
    assert!(
        out.contains("getCommittedHitVertexPositions(&"),
        "vertex-position query must render inline: {out}"
    );
}

#[test]
fn opaque_constant_tree_binds_before_a_failable_operator() {
    let head = "@group(0)@binding(0) var<storage,read_write> out:array<u32>;";
    let shift = format!(
        "{head}@compute @workgroup_size(1) fn main() {{\
            var v = i32(unpack2x16float(0x3c003c00u).x); out[0] = u32(v << 31u); }}"
    );
    let out = minify(&shift);
    assert!(
        out.contains("let ") && out.contains("<<31") && !out.contains(".x)<<31"),
        "unpack-rooted shift operand must be let-bound: {out}"
    );
    let folded = format!(
        "{head}@compute @workgroup_size(1) fn main() {{\
            var v = clamp(sign(bitcast<i32>(2u)), -100i, 100i); out[0] = u32(v << 31u); }}"
    );
    let out = minify(&folded);
    assert!(
        out.contains("=2147483648;") && !out.contains("bitcast") && !out.contains("<<"),
        "a literal bitcast folds, and the shift and conversion above it: {out}"
    );
    // A `let`: the forwarders' static-error decline keeps a `var` (a compound const target in a
    // divisor slot) from reaching the generator's binding.
    let div = format!(
        "{head}@compute @workgroup_size(1) fn main() {{\
            let b = bitcast<f32>(1u); out[0] = u32(1.0 / b); }}"
    );
    let out = minify(&div);
    assert!(
        out.contains("=1f;") && out.contains("/bitcast<f32>(1u)"),
        "division by a bitcast-rooted tree must bind an operand: {out}"
    );
    let matrix = format!(
        "{head}@fragment fn fs() -> @location(0) vec2f {{\
            return clamp(mat3x2f(-0.1146, 0.5, -0.3854, -0.4542, 0.5, -0.0458) * vec3f(1.0) + 0.5,\
                vec2f(0.0), vec2f(1.0)); }}"
    );
    let out = minify(&matrix);
    assert!(
        !out.contains("let "),
        "a non-opaque constant tree must stay inline: {out}"
    );
}

/// A builtin init keeps the pre-loop read from folding; the loop pin binds the comparison ahead
/// of the loop too.
#[test]
fn loop_break_if_does_not_read_loop_mutated_load() {
    let src = "@group(0)@binding(0) var<storage,read_write> out:array<i32>;\
        fn cond(v: i32) -> bool { return v >= 500; }\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {\
            var n: i32 = i32(id.x); var count: i32 = 0; let c = cond(n);\
            loop { count = count + 1; out[0] = count;\
                continuing { n = n + 100; break if c; } } }";
    let out = minify(src);
    let loop_at = out.find("loop{").expect("loop emitted: {out}");
    assert!(
        out[..loop_at].contains("let C=A;") && out[..loop_at].contains("=C>=500;"),
        "loop-invariant break value was relocated into the loop: {out}"
    );
}

#[test]
fn switch_with_nested_bare_break_keeps_code_after_switch() {
    let src = "@group(0)@binding(0) var<storage,read_write> out:array<i32>;\
        @group(0)@binding(1) var<storage,read> inp:array<i32>;\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\
            let x = inp[gid.x];\
            switch i32(gid.x) {\
                case 1: { if (x > 0) { break; } out[0] = -1; return; }\
                default: { out[0] = -2; return; }\
            }\
            out[0] = x; }";
    let out = minify(src);
    assert!(
        out.contains("if B[a.x]>0{break;}"),
        "the bare break inside the case was lost: {out}"
    );
    assert!(
        out.contains("}A[0]=B[a.x];}"),
        "post-switch store was wrongly dropped as unreachable: {out}"
    );
}

/// The arm's store keeps the guard out of the return merge.
#[test]
fn implicit_derivative_not_sunk_into_non_uniform_branch() {
    let src = "var<private> p: f32;\
        @fragment fn main(@location(0) tc: vec2<f32>) -> @location(0) vec4<f32> {\
        let d = dpdx(tc.x);\
        if (tc.y > 0.5) { p = 1.0; return vec4<f32>(d, 0.0, 0.0, 1.0); }\
        return vec4<f32>(1.0); }";
    let out = minify(src);
    assert!(
        out.contains("=dpdx(A.x);if "),
        "dpdx was sunk out of uniform control flow: {out}"
    );
}

#[test]
fn preserve_symbol_keeps_unused_parameter_arity() {
    let src = "@group(0)@binding(0) var<storage,read_write> out:array<f32>;\
        fn kept_api(a: f32, unused: f32) -> f32 { return a * 2.0 + a; }\
        @compute @workgroup_size(1) fn main() {\
            out[0]=kept_api(out[1],out[2]); out[3]=kept_api(out[4],out[5]);\
            out[6]=kept_api(out[7],out[8]); out[9]=kept_api(out[10],out[11]);\
            out[12]=kept_api(out[13],out[14]); out[15]=kept_api(out[16],out[17]);\
            out[18]=kept_api(out[19],out[20]); }";
    let config = Config {
        preserve_symbols: vec!["kept_api".to_string()],
        ..Default::default()
    };
    let out = crate::run(src, &config).expect("run failed").source;
    assert_valid_wgsl(&out);
    assert!(
        out.contains("fn kept_api(a:f32,B:f32)"),
        "preserved function lost its unused parameter (arity changed): {out}"
    );
    assert!(
        out.contains("kept_api(A[1],A[2])"),
        "call site to a preserved function dropped an argument: {out}"
    );
}

#[test]
fn pinned_load_does_not_under_bind_nested_index_load() {
    let src = "@group(0)@binding(0) var<storage,read_write> arr:array<i32>;\
        @group(0)@binding(1) var<storage,read_write> out:array<i32>;\
        @compute @workgroup_size(1) fn main() {\
            var k: i32 = 0; let kk = k; let av = arr[kk];\
            k = 1; arr[0] = 99; out[0] = av; out[1] = kk; }";
    let out = minify(src);
    assert!(
        out.contains("let B=A[0];A[0]=99;") && out.contains("a[0]=B;"),
        "nested-load pinning under-bound the outer load: {out}"
    );
    assert!(
        out.contains("a[1]=0;"),
        "inner index load read the mutated k instead of its pre-write value: {out}"
    );
}

#[test]
fn override_sized_array_survives_per_pass_text_emit() {
    let config = Config {
        trace: TraceConfig {
            validate_each_pass: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let src = "override O = 123;\
         alias A = array<i32, O*2>;\
         var<workgroup> W: A;\
         @compute @workgroup_size(1) fn main() { let p: ptr<workgroup, A> = &W; (*p)[0] = 42; }";
    // `validate_each_pass` errs on a per-pass validation failure or non-convergence.
    let out = crate::run(src, &config).expect("validate_each_pass must not abort or fail");
    assert!(
        out.source.contains("array<i32,"),
        "override-sized array did not survive: {}",
        out.source
    );
}

#[test]
fn bitcast_scalar_literal_folds_or_keeps_concrete_type() {
    let out = minify(
        "@group(0)@binding(0) var<storage,read_write> o:array<u32>;\
         @compute @workgroup_size(1) fn main(){ o[0]=bitcast<u32>(1.0f); o[1]=bitcast<u32>(2.0f); }",
    );
    assert!(
        out.contains("1065353216") && out.contains("1073741824") && !out.contains("bitcast"),
        "float bitcast sources must fold to their bits: {out}"
    );
    let out2 = minify(
        "@group(0)@binding(0) var<storage,read_write> r:array<f32>;\
         @compute @workgroup_size(1) fn main(){ let bits = 4286578688u; r[0]=bitcast<f32>(bits); }",
    );
    assert!(
        out2.contains("4286578688u") && out2.contains("bitcast<f32>("),
        "a -inf bitcast must survive with its `u`-suffixed source: {out2}"
    );
}

/// The -inf bits keep the bitcast from folding.
#[test]
fn bitcast_scalar_literal_pinned_even_when_extracted() {
    let out = minify(
        "@group(0)@binding(0) var<storage,read_write> o:array<u32>;\
         @group(0)@binding(1) var<storage,read_write> f:array<f32>;\
         @compute @workgroup_size(1) fn main(){ let bits = 4286578688u; f[0]=bitcast<f32>(bits);\
            o[0]=4286578688u; o[1]=4286578688u; o[2]=4286578688u; o[3]=4286578688u;\
            o[4]=4286578688u; o[5]=4286578688u; o[6]=4286578688u; o[7]=4286578688u; }",
    );
    assert!(
        out.contains("bitcast<f32>(") && (out.contains(":u32=") || out.contains("(4286578688u)")),
        "extracted-literal bitcast source was not pinned to its concrete type: {out}"
    );
    let out2 = minify(
        "@group(0)@binding(0) var<storage,read_write> f:array<f32>;\
         @compute @workgroup_size(1) fn main(){ let bits = 4286578688u;\
            f[0]=bitcast<f32>(bits); f[1]=bitcast<f32>(bits); f[2]=bitcast<f32>(bits);\
            f[3]=bitcast<f32>(bits); f[4]=bitcast<f32>(bits); f[5]=bitcast<f32>(bits); }",
    );
    assert!(
        out2.contains("4286578688u") && !out2.contains("const"),
        "all-bitcast extraction left a dangling const or failed to pin: {out2}"
    );
}

#[test]
fn chained_comparison_keeps_required_parens() {
    let out = minify(
        "@group(0)@binding(0) var<storage,read_write> o:array<u32>;\
         @group(0)@binding(1) var<storage,read> i:array<i32>;\
         @compute @workgroup_size(1) fn main(){ o[0]=u32(i[0]<i[1] == i[2]<i[3]); }",
    );
    assert!(
        out.contains(")==(") || out.contains(") == ("),
        "chained comparison must parenthesise its relational children: {out}"
    );
}

#[test]
fn terminal_loop_non_void_fn_synthesises_trailing_return() {
    let out = minify(
        "@group(0)@binding(0) var<storage,read_write> o:i32;\
         fn f()->i32{ var i:i32; i=0; loop{ if (true) { return 7; } i=i+1; \
            continuing{ break if i>3; } } return 9; }\
         @compute @workgroup_size(1) fn m(){ o=f(); }",
    );
    // `if (true)` makes the body always return, so `return 9` is stripped.
    assert!(
        out.contains("}return 0;}"),
        "terminal loop in a non-void fn must gain a trailing zero return: {out}"
    );
}

#[test]
fn terminal_loop_in_switch_case_synthesises_trailing_return() {
    let out = minify(
        "@group(0)@binding(0) var<storage,read_write> o:i32;\
         fn f(p:i32)->i32{ switch p { case 0: { loop { return 1; } } \
            default: { loop { return 2; } } } return 9; }\
         @compute @workgroup_size(1) fn m(){ o=f(0); }",
    );
    assert!(
        out.contains("return 0;}"),
        "switch-of-terminal-loops in a non-void fn must gain a trailing return: {out}"
    );
}

/// Seven call sites keep `g` a function.
#[test]
fn normal_returning_fn_not_padded_with_zero_return() {
    let out = minify(
        "@group(0)@binding(0) var<storage,read_write> o:array<i32>;\
         fn g(x:i32)->i32{ if (x>0) { return x; } return -x; }\
         @compute @workgroup_size(1) fn m(){ o[0]=g(1);o[1]=g(2);o[2]=g(3);\
            o[3]=g(4);o[4]=g(5);o[5]=g(6);o[6]=g(7); }",
    );
    assert!(
        !out.contains("return 0"),
        "normal value-returning fn must not gain a synthesised zero return: {out}"
    );
}

#[test]
fn override_binary_initializer_minifies_without_abort() {
    let out = minify(
        "override d: f32;\
         override h = 2.0 * d;\
         var<private> g: f32 = d * 10.0;\
         @group(0)@binding(0) var<storage,read_write> o:f32;\
         @compute @workgroup_size(1) fn m(){ o = h + g; }",
    );
    assert!(
        out.contains("override h") && out.contains("*d"),
        "override binary initializer must survive minification: {out}"
    );
}

#[test]
fn cooperative_matrix_minifies_without_role_collision() {
    let out = minify(
        "enable wgpu_cooperative_matrix;\
         var<private> a: coop_mat8x8<f32, A>;\
         var<private> bb: coop_mat8x8<f32, B>;\
         @group(0) @binding(0) var<storage, read_write> ext: array<f32>;\
         @compute @workgroup_size(8, 8, 1) fn main() {\
            var c = coopLoad<coop_mat8x8<f32, C>>(&ext[4]);\
            var d = coopMultiplyAdd(a, bb, c);\
            coopStore(d, &ext[0]); }",
    );
    assert!(
        out.contains("coop_mat8x8<f32, A>") || out.contains("coop_mat8x8<f32,A>"),
        "coop role positions must survive: {out}"
    );
}

#[test]
fn pure_call_lets_inline_in_a_single_pass() {
    let src = "fn bx(p:vec2f,b:vec2f)->f32{let d=abs(p)-b;\
        return length(max(d,vec2f(0.0)))+min(max(d.x,d.y),0.0);}\
        @fragment fn fs(@builtin(position) pos:vec4f)->@location(0) f32{\
        let p=pos.xy;let a=bx(p,vec2f(1.0));let b=bx(p,vec2f(2.0));\
        let c=bx(p,vec2f(3.0));return min(min(a,b),c);}";
    let out = minify(src);
    assert!(
        out.contains("return min(min(A("),
        "pure-call lets were not all inlined in one pass: {out}"
    );
    assert!(
        !out.contains("=A("),
        "a pure call result is still let-bound (single-pass-only inline): {out}"
    );
    assert_eq!(
        minify(&out),
        out,
        "minify must be idempotent on the pure-call chain"
    );
}

#[test]
fn matrix_scalar_columns_flatten() {
    // Formatted: a pre-minified input could ship as the shorter text and hide the flattening.
    let src = "@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {\
        let m = mat2x2f(cos(p.x), sin(p.x), -sin(p.x), cos(p.x));\
        return vec4f(m[0], m[1]);\
    }";
    let out = minify(src);
    assert!(
        out.contains("mat2x2f(cos(A.x),sin(A.x),-sin(A.x),cos(A.x))"),
        "matrix scalar columns were not flattened to the shorter form: {out}"
    );
    assert!(
        !out.contains("mat2x2f(vec2"),
        "matrix kept the longer per-column constructor form: {out}"
    );
}

#[test]
fn matrix_shared_column_keeps_name_form() {
    let src = "@fragment fn fs(@builtin(position) p:vec4f)->@location(0) f32{\
        let a=vec3f(p.x);return mat3x3f(a,a,a)[0].x;}";
    let out = minify(src);
    assert!(
        out.contains("mat3x3f(a,a,a)"),
        "shared matrix column was wrongly expanded to scalars: {out}"
    );
}

#[test]
fn array_type_params_elided_when_concretely_pinned() {
    // Two call sites: called once, `g` would be spliced into `fs`.
    let src = "fn g(i:u32)->vec2f{var a=array(vec2f(-1.5,0.0),vec2f(1.0,2.0),vec2f(3.0,4.0));return a[i];}\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{return vec4f(g(u32(p.x)),g(u32(p.y)));}";
    let out = minify(src);
    // Name-agnostic: the element constructor is a one-letter alias.
    assert!(
        out.contains("array(") && !out.contains("array<"),
        "concrete-element array constructor was not elided to array(...): {out}"
    );
}

#[test]
fn array_type_params_kept_for_abstract_literal_elements() {
    let src = "fn g(i:u32)->u32{var a=array<u32,2>(7u,9u);return a[i];}\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{return vec4f(f32(g(u32(p.x))));}";
    let out = minify(src);
    assert!(
        !out.contains("array(7"),
        "abstract-literal array was wrongly elided (would retype u32 -> i32): {out}"
    );
}

#[test]
fn repeated_vector_constant_is_hoisted_to_a_shared_const() {
    let src = "@group(0)@binding(0) var<storage,read_write> o:vec4f;\
        fn f(v:vec4f){o=o+v;}\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) f32{\
        switch u32(p.x){\
        case 0u{f(vec4f(7.0,2.0,9.0,3.0));}\
        case 1u{f(vec4f(7.0,2.0,9.0,3.0));}\
        default{f(vec4f(7.0,2.0,9.0,3.0));}}return 0.0;}";
    let out = minify(src);
    assert!(
        out.contains("const A=c(7,2,9,3);"),
        "repeated vector constant was not hoisted to a shared const: {out}"
    );
    assert!(
        !out.contains("c(7,2,9,3)") || out.matches("c(7,2,9,3)").count() == 1,
        "a use site still inlines the vector instead of the const: {out}"
    );
    assert_eq!(minify(&out), out, "const-hoist output must be idempotent");
}

#[test]
fn write_only_local_is_eliminated() {
    let src = "@group(0)@binding(0) var<storage,read_write> o:f32;\
        @compute @workgroup_size(1) fn main(){var d=1.0;d=2.0;o=5.0;}";
    let out = minify(src);
    assert!(
        !out.contains("var "),
        "write-only local was not eliminated: {out}"
    );
    assert!(
        out.contains("=5"),
        "the real store was wrongly removed: {out}"
    );
}

/// The sink needs a real body: a call to an empty callee is deleted outright.
#[test]
fn escaped_local_stores_are_not_removed() {
    let src = "@group(0)@binding(1) var<storage,read_write> g:f32;\
        fn sink(p:ptr<function,f32>){ g = *p; }\
        @group(0)@binding(0) var<storage,read_write> o:f32;\
        @compute @workgroup_size(1) fn main(){var d=1.0;d=2.0;sink(&d);o=5.0;}";
    let out = minify_preserving(src, &["sink"]);
    assert!(
        out.contains("var "),
        "an escaped local (passed by pointer) was wrongly eliminated: {out}"
    );
}

#[test]
fn inline_all_zero_vector_folds_to_zero_value() {
    let src = "@group(0)@binding(0) var t:texture_2d<f32>;\
        @fragment fn fs()->@location(0) vec4f{return textureLoad(t,vec2i(0,0),0);}";
    let out = minify(src);
    assert!(
        out.contains("vec2i()"),
        "inline all-zero vec2i did not fold to vec2i(): {out}"
    );
}

#[test]
fn bound_multi_use_zero_vector_is_one_zero_value_shared_by_a_constant() {
    let src = "fn d(a:vec2f,b:vec2f)->f32{return distance(a,b);}\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) f32{\
        let h=vec2f(0.0,0.0);return d(h,p.xy)+d(h,p.zw)+d(h,p.yx);}";
    let out = minify(src);
    assert!(
        out.contains("const ") && out.matches("vec2f()").count() == 1,
        "one zero value declared once for three uses: {out}"
    );
    assert!(
        !out.contains("vec2f(0)"),
        "the zero vector has no splat spelling left: {out}"
    );
    assert_eq!(minify(&out), out, "bound-zero handling must be idempotent");
}

#[test]
fn negative_zero_vector_is_never_folded() {
    let src = "fn g(x:f32)->vec2f{return vec2f(-0.0,-0.0)*x;}\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{return vec4f(g(p.x),0,0);}";
    let out = minify(src);
    assert!(out.contains("-0."), "the -0.0 sign bit was lost: {out}");
}

#[test]
fn struct_field_build_coalesces_to_constructor() {
    let src = "struct T{a:f32,b:f32,c:f32,}\
        fn mk(x:f32,y:f32,z:f32)->T{var t:T;t.a=x*2.0;t.b=y*3.0;t.c=z*4.0;return t;}\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{\
        let r=mk(p.x,p.y,p.z);return vec4f(r.a,r.b,r.c,1.0);}";
    let out = minify(src);
    let name = out
        .split("struct ")
        .nth(1)
        .and_then(|rest| rest.split('{').next())
        .expect("the struct survives");
    assert!(
        out.contains(&format!("={name}(")) || out.contains(&format!("return {name}(")),
        "struct field-build was not coalesced into a constructor: {out}"
    );
    assert!(
        !out.contains(".b=") && !out.contains(".a="),
        "member stores survived coalescing: {out}"
    );
}

#[test]
fn struct_build_with_sibling_read_is_not_coalesced() {
    let src = "struct T{a:f32,b:f32,}\
        fn mk(x:f32)->T{var t:T;t.a=x*2.0;t.b=t.a+1.0;return t;}\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{\
        let r=mk(p.x);return vec4f(r.a,r.b,0,0);}";
    let out = minify(src);
    // A coalesced build is `return T(...)` with no local.
    assert!(
        out.contains("var "),
        "a sibling-dependent struct build was wrongly coalesced (would read an unset member): {out}"
    );
}

#[test]
fn identity_swizzle_is_elided() {
    let src = "@group(0)@binding(0) var<uniform> s:vec2f;\
        @fragment fn fs()->@location(0) vec4f{let r=s.xy;return vec4f(r,0,0);}";
    let out = minify(src);
    assert!(
        !out.contains(".xy"),
        "identity swizzle `.xy` on a vec2 was not elided: {out}"
    );
}

#[test]
fn identity_swizzle_over_binary_base_is_kept() {
    let src = "@group(0)@binding(0) var<uniform> s:vec2f;\
        @fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{\
        let r=(s+p.xy).xy*p.zw;return vec4f(r,0,0);}";
    let out = minify(src);
    assert!(
        out.contains(").xy"),
        "identity swizzle over a Binary base was wrongly elided (parenthesisation hazard): {out}"
    );
}

#[test]
fn vector_subsplat_run_collapses_when_shorter() {
    let src = "@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{\
        return vec4f(0.333,0.333,0.333,1.0)*p.x;}";
    let out = minify(src);
    assert!(
        out.contains("vec3f(.333)"),
        "a long-valued scalar run was not collapsed to a sub-vector splat: {out}"
    );
}

#[test]
fn vector_subsplat_does_not_grow() {
    let src = "@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{\
        return vec4f(0.0,0.0,0.0,2.0)*p.x;}";
    let out = minify(src);
    assert!(
        !out.contains("vec3f()"),
        "an unprofitable zero sub-splat grew the output: {out}"
    );
}

#[test]
fn interleaved_struct_builds_do_not_drop_live_statements() {
    let src = "struct S{a:i32,b:i32,}struct R{x:i32,y:i32,}\
        @group(0)@binding(0) var<storage,read_write> g:i32;\
        @compute @workgroup_size(1) fn main(){\
        var t:S;var u:R;\
        t.a=1;u.x=100;u.y=200;g=7777;t.b=2;\
        g=g+t.a+t.b*10+u.x*1000+u.y*100000;}";
    let out = minify(src);
    assert!(
        out.contains("7777"),
        "the live `g = 7777` store between two interleaved struct builds was dropped: {out}"
    );
    assert!(
        !out.contains(".b=2") && !out.contains(".y=200"),
        "an interleaved struct build left orphan member stores: {out}"
    );
}

#[test]
fn sibling_pure_calls_in_if_condition_both_inline() {
    // `f`/`g` are pure but loop-bearing, so they stay calls, and neither body binds a `let`.
    let src = "\
        fn f(x:f32)->f32{ var s=0.0; for(var i=0;i<9;i=i+1){ s=s+x; } return s; }\
        fn g(x:f32)->f32{ var s=1.0; for(var i=0;i<9;i=i+1){ s=s*x; } return s; }\
        @fragment fn main(@location(0) v:f32,@location(1) w:f32)->@location(0) f32{\
            if(f(v)==g(w)){ return 1.0; } return 0.0; }";
    let out = minify(src);
    assert!(
        !out.contains("let "),
        "both pure calls should inline into the `if` condition, none `let`-bound: {out}"
    );
}

#[test]
fn vacuous_tail_if_keeps_stashed_impure_call() {
    let src = "@group(0)@binding(0) var<storage,read_write> out:array<u32,4>;\
        fn f()->bool{ out[0]=out[0]+1u; return out[0]>10u; }\
        @compute @workgroup_size(1) fn main(){ out[1]=7u; if f(){ return; } }";
    let out = minify_preserving(src, &["f"]);
    assert!(
        out.contains("f();") && !out.contains("if f()"),
        "the call must survive its drained consumer as a statement: {out}"
    );
}

#[test]
fn vacuous_tail_switch_keeps_stashed_selector_call() {
    let src = "@group(0)@binding(0) var<storage,read_write> out:array<u32,4>;\
        fn g()->u32{ out[0]=out[0]+1u; return out[0]; }\
        @compute @workgroup_size(1) fn main(){ out[1]=7u;\
            switch g() { case 0u: { return; } default: { return; } } }";
    let out = minify_preserving(src, &["g"]);
    assert!(
        out.contains("g();") && !out.contains("switch"),
        "the selector call must survive its drained switch as a statement: {out}"
    );
}

#[test]
fn body_call_consumed_in_continuing_stays_bound() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: vec2f;\
        fn f(p: f32) -> f32 { var t: f32 = p * 2.0; if (p > 1000.0) { t = 0.0; } return t; }\
        @compute @workgroup_size(1) fn main() {\
            var x: f32 = 1.0; var acc: f32 = 0.0; var i: i32 = 0;\
            loop { let c = f(x);\
                continuing { x = x + 1.0; acc = acc + c; i = i + 1; break if i >= 3; } }\
            o.x = acc; }\
        @compute @workgroup_size(1) fn main2() { o.y = f(4.0); }";
    let out = minify(src);
    assert!(
        out.contains("let B=a(C);continuing"),
        "the body call must bind before the continuing block that consumes it: {out}"
    );
    assert!(
        !out.contains("+=a(C)"),
        "the call text must not relocate into the continuing block: {out}"
    );
}

#[test]
fn body_call_consumed_in_break_if_stays_bound() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: vec2f;\
        fn f(p: f32) -> f32 { var t: f32 = p * 2.0; if (p > 1000.0) { t = 0.0; } return t; }\
        @compute @workgroup_size(1) fn main() {\
            var x: f32 = 1.0;\
            loop { o.x = o.x + 1.0; let c = f(x);\
                continuing { x = x + 1.0; break if c > 4.0; } } }\
        @compute @workgroup_size(1) fn main2() { o.y = f(4.0); }";
    let out = minify(src);
    assert!(
        out.contains("let B=a(C);"),
        "the body call feeding `break if` must stay bound in the body: {out}"
    );
    assert!(
        out.contains("break if B>4"),
        "`break if` must read the pre-increment binding: {out}"
    );
}

#[test]
fn composed_call_inherits_inner_argument_reads() {
    let src = "@group(0)@binding(0) var<storage,read_write> o: vec2f;\
        fn g(p: f32) -> f32 { var t: f32 = p * 2.0; if (p > 1000.0) { t = 0.0; } return t; }\
        fn f(q: f32) -> f32 { var t: f32 = q + 10.0; if (q > 1000.0) { t = 0.0; } return t; }\
        @compute @workgroup_size(1) fn main() {\
            var y: f32 = o.y; var acc: f32 = 0.0; var i: i32 = 0;\
            loop { let a = g(y); let c = f(a); y = f32(i) * 5.0; acc = acc + c; i = i + 1;\
                if (i >= 3) { break; } }\
            o.x = acc; }\
        @compute @workgroup_size(1) fn main2() { o.y = g(3.0) + f(4.0); }";
    let out = minify(src);
    assert!(
        out.contains("let b=c(B(E));E="),
        "the composed call must bind BEFORE the store to the inner argument's local: {out}"
    );
    assert!(
        !out.contains("+=c(B(E))"),
        "the composed call text must not relocate past the store to `b`: {out}"
    );
}

/// Inlining manufactures `MIN / -1` and `MIN % -1`, whose runtime values WGSL defines (`e1`, `0`);
/// a declined fold fails naga's re-parse const-eval.
#[test]
fn manufactured_min_div_rem_shl_fold_to_defined_values() {
    let src = "@group(0)@binding(0) var<storage,read_write> out:array<i32,4>;\
        fn f(x:i32)->i32{ return x / -1; }\
        fn g(x:i32)->i32{ return x % -1; }\
        fn h(x:i32)->i32{ return x << 1u; }\
        @compute @workgroup_size(1) fn main(){\
            out[0]=f(-2147483648); out[1]=g(-2147483648); out[2]=h(1073741824); }";
    let out = minify(src);
    assert!(
        out.contains("i32(-2147483648)"),
        "MIN / -1 and 1073741824 << 1u must fold to the defined value MIN: {out}"
    );
    assert!(
        out.contains("A[1]=0;"),
        "MIN % -1 must fold to the defined value 0: {out}"
    );
}

#[test]
fn float_div_zero_ships_as_runtime_division() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: f32;\n\
        @compute @workgroup_size(1)\n\
        fn main() {\n  var a: f32 = 5.0;\n  var b: f32 = 0.0;\n  out = a / b;\n}";
    let result = crate::run(src, &crate::config::Config::default())
        .expect("float division by zero must minify, not error");
    assert!(
        result.report.bailout.is_none(),
        "division by zero must not bail out: {}",
        result.source
    );
    assert!(
        result.source.contains("var a=0f;A=5/a;"),
        "the divisor must stay a variable so the division stays runtime: {}",
        result.source
    );
    assert_valid_wgsl(&result.source);
}

#[test]
fn deep_pure_call_chain_binds_past_depth_budget() {
    let mut src = String::from(
        "@group(0)@binding(0) var<storage,read_write> o: f32;\
         fn f(x: f32) -> f32 { return x * 0.5 + 0.25; }\
         @compute @workgroup_size(1) fn main(){ var a: f32 = 1.0; let b0 = f(a);",
    );
    for i in 1..150 {
        src.push_str(&format!("let b{i} = f(b{});", i - 1));
    }
    src.push_str("o = b149; }");
    let out = minify(&src);
    let mut cur = 0i32;
    let mut max_depth = 0i32;
    for c in out.chars() {
        match c {
            '(' => {
                cur += 1;
                max_depth = max_depth.max(cur);
            }
            ')' => cur -= 1,
            _ => {}
        }
    }
    assert!(
        max_depth <= 80,
        "stashed-call chain must bind past the depth budget, got paren depth {max_depth}: {}",
        &out[..out.len().min(400)]
    );
}

#[test]
fn switch_meet_keeps_stores_when_case_breaks() {
    let src = "@group(0)@binding(0) var<storage,read_write> out: array<f32>;\
        @group(0)@binding(1) var<uniform> u: vec4u;\
        @compute @workgroup_size(1) fn main() {\
            let s = i32(u.x); let c = u.y == 1u; let v = f32(u.z);\
            var x: f32 = 3.0;\
            switch (s) {\
                case 0 { if (c) { break; } x = v; }\
                default { x = v; }\
            }\
            out[0] = x; }";
    let out = minify(src);
    assert!(
        out.contains("var a=3f;"),
        "the init must survive - the break path reads it: {out}"
    );
    assert!(
        out.contains("a=f32(A.z);}default{a=f32(A.z);}"),
        "case stores must survive - only the fall-through paths write v: {out}"
    );
    assert!(
        out.contains("B[0]=a;"),
        "the post-switch read must consult the local, not a forwarded value: {out}"
    );
}

#[test]
fn all_literal_float_builtin_args_keep_a_typed_pin() {
    for call in ["mix(1.f, 2.f, 1.f)", "smoothstep(2.f, 4.f, 3.f)"] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> out: f32;\n\
             fn helper() -> f32 {{ return {call}; }}\n\
             @compute @workgroup_size(1) fn main() {{ out = helper(); }}"
        );
        let output = crate::run(&src, &Config::default()).expect("must minify");
        let gen_report = output
            .report
            .pass_reports
            .iter()
            .find(|p| p.pass_name == "generator_emit")
            .expect("generator_emit pass must exist");
        assert!(
            !gen_report.rolled_back,
            "{call} must not drop the module to naga's emitter: {}",
            output.source
        );
        assert_valid_wgsl(&output.source);
    }
}

#[test]
fn a_shadowed_predeclared_alias_falls_back_to_the_long_form() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: vec4<f32>;\n\
        @compute @workgroup_size(1) fn vec4f() { out = vec4<f32>(1.0, 2.0, 3.0, 4.0); }";
    let output = crate::run(src, &Config::default()).expect("must minify");
    let gen_report = output
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit")
        .expect("generator_emit pass must exist");
    assert!(
        !gen_report.rolled_back,
        "an entry point named `vec4f` must not cost the custom generator: {}",
        output.source
    );
    assert!(
        output.source.contains("vec4<f32>"),
        "the shadowed short alias must not spell the type: {}",
        output.source
    );
    assert_valid_wgsl(&output.source);
}

#[test]
fn a_preamble_shadowing_an_alias_still_minifies() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: vec4<f32>;\n\
        @compute @workgroup_size(1) fn main() {\n\
          var s: vec4f;\n  s.i = 3;\n  out = vec4<f32>(f32(s.i), 1.0, 1.0, 1.0);\n}";
    let config = Config {
        preamble: Some("struct vec4f { i : i32, }".to_string()),
        ..Default::default()
    };
    let output = crate::run(src, &config).expect("a shadowed alias must not hard-error");
    assert!(
        output.source.contains("vec4<f32>"),
        "the preamble's `vec4f` must not spell the builtin type: {}",
        output.source
    );
}

#[test]
fn rounded_literals_are_judged_by_the_printed_value() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: f32;\n\
        @compute @workgroup_size(1) fn main() { out = smoothstep(0.01, 0.02, out); }";
    let config = Config {
        float_precision: crate::config::FloatPrecision::all(
            crate::config::PrecisionMode::DecimalPlaces(1),
        ),
        ..Default::default()
    };
    let output = crate::run(src, &config).expect("must minify");
    assert!(
        !output.source.contains("smoothstep(0,0,"),
        "both edges rounded together; one must be bound to keep the call runtime: {}",
        output.source
    );
    assert_valid_wgsl(&output.source);
}

/// A constant an override reads by name in a mangled library, and a module-scope initializer
/// reading an override, are override-expressions too.
#[test]
fn lossy_precision_never_rounds_an_override_expression() {
    let config = Config {
        float_precision: crate::config::FloatPrecision::all(
            crate::config::PrecisionMode::DecimalPlaces(0),
        ),
        ..Default::default()
    };
    let src = "override scale: f32 = 0.4;\n\
        override inv: f32 = 1.0 / scale;\n\
        override K: f32 = 2.0;\n\
        var<workgroup> w: array<f32, u32(K * 1.5)>;\n\
        @group(0) @binding(0) var<storage, read_write> o: array<f32>;\n\
        @compute @workgroup_size(u32(K * 1.5)) fn main(@builtin(local_invocation_index) i: u32) {\n\
            w[i] = inv * o[i + 3u] + 0.4;\n\
            workgroupBarrier();\n\
            o[i] = w[i];\n\
        }";
    let out = crate::run(src, &config).expect("must minify").source;
    assert!(out.contains("override scale:f32=.4;"), "{out}");
    assert_eq!(out.matches("u32(K*1.5)").count(), 2, "{out}");
    assert!(out.contains("]+0;"), "a function body stays rounded: {out}");
    assert_valid_wgsl(&out);

    let library = "const C: f32 = 0.4;\n\
        override k: f32 = 1.0;\n\
        override inv: f32 = k / C;\n\
        fn f(x: f32) -> f32 { return x * C + inv; }";
    let out = crate::run(library, &config).expect("must minify").source;
    assert!(out.contains("=.4f;"), "{out}");

    let private = "override scale: f32 = 2.0;\n\
        var<private> inv: f32 = 1.0 / (scale * 0.4);\n\
        var<private> kept: f32 = 0.4;\n\
        @group(0) @binding(0) var<storage, read_write> o: array<f32>;\n\
        @compute @workgroup_size(1) fn main() { o[0] = inv + kept; inv += 1.0; kept += 1.0; }";
    let out = crate::run(private, &config).expect("must minify").source;
    assert!(out.contains("=1/(scale*.4);"), "{out}");
    assert!(
        out.contains(":f32=0;"),
        "a constant initializer rounds: {out}"
    );
}

#[test]
fn inlined_argument_never_manufactures_a_static_error_slot() {
    // (source, a token proving the IR pipeline ran)
    let cases = [
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             fn f(d: u32) -> u32 { return 5u / (d + 1u - 1u); }\n\
             @compute @workgroup_size(1) fn main() { o[0] = f(0u); }",
            "5/(B+1-1)",
        ),
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             fn f(s: u32) -> u32 { return 5u << (s + 1u); }\n\
             @compute @workgroup_size(1) fn main() { o[0] = f(63u); }",
            "5u<<(B+1)",
        ),
        // The failable operator on the CALLER's side, fed by the inlined
        // return value: a decline inside the callee's clone cannot see it.
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             fn f(x: u32) -> u32 { return x - 1u; }\n\
             @compute @workgroup_size(1) fn main() { o[0] = 5u / f(1u); }",
            "5/a(1)",
        ),
        // The zero arrives through a module `const`, not a literal argument.
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             const Z: u32 = 1u;\n\
             fn f(d: u32) -> u32 { return 5u / (d - Z); }\n\
             @compute @workgroup_size(1) fn main() { o[0] = f(1u); }",
            "5/(B-1)",
        ),
    ];
    for (src, marker) in cases {
        let result = crate::run(src, &Config::default()).expect("must minify");
        assert!(
            result.report.bailout.is_none(),
            "must not degrade to the lexical bailout: {:?}\n{}",
            result.report.bailout,
            result.source
        );
        assert!(
            result.source.contains(marker),
            "expected the un-inlined, renamed form containing {marker}: {}",
            result.source
        );
        assert_valid_wgsl(&result.source);
    }
}

#[test]
fn a_sign_sensitive_float_slot_keeps_the_input_const_ness() {
    let cases = [
        // const_fold's narrowing: the other operand is a storage read, so
        // nothing can be forwarded and only the `select` fold is at fault.
        "let rt = bitcast<f32>(o[1]);\n  let res = -(select(0.0f, rt, false));",
        // load_dedup's forwarding: `v`'s initializer completes the slot.
        "var v = 1.0f;\n  v = -(select(0.0f, v, false));\n  let res = v;",
        "var v = 1.0f;\n  v = select(-0.25f, v, false) * select(0.0f, v, false);\n  let res = v;",
    ];
    for body in cases {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             @compute @workgroup_size(1) fn main() {{\n  {body}\n  o[0] = bitcast<u32>(res);\n}}"
        );
        let result = crate::run(&src, &Config::default()).expect("must minify");
        assert!(
            result.source.contains("select("),
            "the select must survive so the slot stays runtime: {}",
            result.source
        );
        assert_valid_wgsl(&result.source);
    }
}

#[test]
fn narrowing_a_select_keeps_a_sign_sensitive_slot_runtime() {
    let cases = [
        // `accept == reject` needs ONE handle, which a `let` supplies; two
        // spellings of `0.0` are two handles and never reach the arm.
        "let z = 0.0;\n  let res = -(select(z, z, c));",
        // A `ZeroValue` source, so the guard cannot key on the literal.
        "let zv = vec2f();\n  let res = (-(select(zv, zv, c))).y;",
        // The `*` slot, not just the negation.
        "let z = 0.0;\n  let res = select(z, z, c) * bitcast<f32>(o[3]);",
    ];
    for body in cases {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             @compute @workgroup_size(1) fn main() {{\n  let c = o[2] > 0u;\n  {body}\n  \
             o[0] = bitcast<u32>(res);\n}}"
        );
        let result = crate::run(&src, &Config::default()).expect("must minify");
        assert!(
            result.source.contains("select("),
            "the select must survive so the slot stays runtime: {}",
            result.source
        );
        assert_valid_wgsl(&result.source);
    }
}

#[test]
fn a_sibling_crossing_keeps_a_sign_sensitive_slot_runtime() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
               @compute @workgroup_size(1) fn main() {\n  var v: f32;\n  \
               o[0] = bitcast<u32>((v - 1.0) * 0.0);\n}";
    let result = crate::run(src, &Config::default()).expect("must minify");
    // Every all-literal spelling of the product is the miscompile.
    assert!(
        result.source.contains("var "),
        "the zero-init local must survive: {}",
        result.source
    );
    assert!(
        !result.source.contains("bitcast<u32>(-1"),
        "`v - 1.` must not fold into the product: {}",
        result.source
    );
    assert_valid_wgsl(&result.source);
}

#[test]
fn substituting_a_binding_keeps_a_sign_sensitive_slot_runtime() {
    // (body, the text that proves the binding survived)
    let cases = [
        ("var t: f32;\n  t = -1.0;\n  let res = t * 0.0;", "var "),
        ("var t: f32;\n  t = 0.0;\n  let res = -t;", "var "),
        ("var v = -1.0;\n  let res = v * 0.0;", "var "),
        ("var t: f32;\n  t = -1.0;\n  let res = 0.0 / t;", "var "),
        // A `ZeroValue` is a zero the operator re-signs, and it is not a
        // `Literal`, so a zero test that only reads literals misses it.
        (
            "var t: f32;\n  t = -1.0;\n  let res = (vec2f(t, 1.0) * vec2f()).x;",
            "var ",
        ),
    ];
    for (body, keeps) in cases {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             @compute @workgroup_size(1) fn main() {{\n  {body}\n  \
             o[0] = bitcast<u32>(res);\n}}"
        );
        let result = crate::run(&src, &Config::default()).expect("must minify");
        assert!(
            result.source.contains(keeps),
            "the binding must survive so the slot stays runtime: {}",
            result.source
        );
        assert_valid_wgsl(&result.source);
    }
}

#[test]
fn inlining_a_const_argument_keeps_a_sign_sensitive_slot_runtime() {
    // (callee, call, must the call survive?)
    let cases = [
        ("fn c(a: f32) -> f32 { return -a; }", "c(0.0)", true),
        ("fn c(a: f32) -> f32 { return a * 0.0; }", "c(-1.0)", true),
        (
            "fn c(a: f32, b: f32) -> f32 { return a * b; }",
            "c(-1.0, 0.0)",
            true,
        ),
        ("fn c(a: f32) -> f32 { return a / -1.0; }", "c(0.0)", true),
        // No zero anywhere: inlining must still happen.
        ("fn c(a: f32) -> f32 { return a * 2.0; }", "c(3.0)", false),
        // A runtime argument leaves the slot runtime either way.
        (
            "fn c(a: f32) -> f32 { return -a; }",
            "c(bitcast<f32>(o[1]))",
            false,
        ),
        // A float `ZeroValue` counts as the zero...
        (
            "fn c(a: vec2f) -> vec2f { return a * vec2f(); }",
            "c(vec2f(-1.0, 1.0)).x",
            true,
        ),
        // ...but an INTEGER one has no signed zero, and the untyped roots
        // stop being inert if it is counted: this must still inline.
        (
            "fn c(a: vec4i) -> vec4i { return -a; }",
            "c(vec4i()).x",
            false,
        ),
    ];
    for (callee, call, keeps_call) in cases {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             {callee}\n\
             @compute @workgroup_size(1) fn main() {{\n  \
             o[0] = bitcast<u32>({call});\n}}"
        );
        let result = crate::run(&src, &Config::default()).expect("must minify");
        // Only `fn main` is left once the callee is inlined: nothing else
        // keeps a single-use function alive.
        let inlined = result.source.matches("fn ").count() == 1;
        assert_eq!(
            inlined, !keeps_call,
            "call {call} into {callee}: inlined={inlined}: {}",
            result.source
        );
        assert_valid_wgsl(&result.source);
    }
}

#[test]
fn a_float_literal_pair_keeps_its_type() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
               @compute @workgroup_size(1) fn main() {\n  let a = -2.0;\n  \
               let b = 0.0;\n  o[0] = bitcast<u32>(a * b);\n}";
    let result = crate::run(src, &Config::default()).expect("must minify");
    assert!(
        result.source.contains("-2f*0"),
        "one operand must carry its type so the pair stays f32: {}",
        result.source
    );
    assert_valid_wgsl(&result.source);
}

#[test]
fn a_diverging_loop_inside_a_branch_still_minifies() {
    let cases = [
        "fn h(a: u32, i: u32) -> u32 {\n  var v = a;\n\
         if ((v ^ i) > 9u) {\n    loop { v = v + 7u; if (v > 25u) { return v; } }\n\
         } else {\n    return v * 3u;\n  }\n}",
        "fn h(a: u32, i: u32) -> u32 {\n  var v = a;\n\
         switch (v & 1u) {\n\
         case 0u: { loop { v = v + 7u; if (v > 25u) { return v; } } }\n\
         default: { return v + i; }\n  }\n}",
        // A `Block` tail, the third arm of naga's descent.
        "fn h(a: u32, i: u32) -> u32 {\n  var v = a;\n\
         { loop { v = v + 7u; if (v > 25u) { return v + i; } } }\n}",
    ];
    for helper in cases {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             {helper}\n\
             @compute @workgroup_size(1) fn main() {{ o[0] = h(o[1], 2u); }}"
        );
        let result = crate::run(&src, &Config::default()).expect("must minify");
        assert!(
            result.report.bailout.is_none(),
            "the input must validate, not bail out: {:?}",
            result.report.bailout
        );
        assert!(
            !result.source.contains("var v = a"),
            "the IR pipeline must have run, not just lexical compaction: {}",
            result.source
        );
        assert_valid_wgsl(&result.source);
    }
}

#[test]
fn a_negated_float_zero_keeps_its_float_marker() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n\
        @group(0) @binding(1) var<storage, read> inp: array<u32>;\n\
        @compute @workgroup_size(1) fn main() {\n\
          let z = select(0.0, 0.0, true) * 7.216;\n\
          out[0] = bitcast<u32>(-(z) * bitcast<f32>(inp[1]));\n\
        }";
    let out = minify(src);
    assert!(
        out.contains("-0.*") || out.contains("-0f*"),
        "the negated zero must stay float-typed, not the abstract int `-0`: {out}"
    );
    assert_valid_wgsl(&out);
}

/// The text a short-circuit `op` evaluates conditionally, up to the consuming `if`'s `{`.
fn short_circuit_rhs_text<'a>(out: &'a str, op: &str) -> &'a str {
    let start = out.find(op).unwrap_or_else(|| panic!("no `{op}` in {out}")) + op.len();
    let rest = &out[start..];
    &rest[..rest.find('{').expect("the condition opens a block")]
}

/// A memory-free left operand: beside a storage read the call would stay bound anyway.
#[test]
fn an_impure_call_is_not_sunk_into_a_short_circuit_operand() {
    for (cond, op) in [("g.x == 7u && t", "&&"), ("g.x == 7u || t", "||")] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n\
             var<private> c: u32;\n\
             fn f() -> bool {{ c = 1u; return true; }}\n\
             @compute @workgroup_size(1)\n\
             fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
               let t = f();\n  if ({cond}) {{ out[1] = 1u; }}\n  out[0] = c;\n}}"
        );
        let out = minify_preserving(&src, &["f"]);
        assert!(
            !short_circuit_rhs_text(&out, op).contains('('),
            "the call must stay bound before the `if`: {out}"
        );
    }
}

/// Baseline, so the IR inliner keeps the call; the arm's store keeps the guard out of the
/// return merge.
#[test]
fn a_pure_call_with_a_derivative_is_not_sunk_into_a_short_circuit_operand() {
    let src = "@group(0) @binding(0) var t: texture_2d<f32>;\n\
               @group(0) @binding(1) var s: sampler;\n\
               var<private> p: f32;\n\
               fn f(uv: vec2f) -> f32 { return textureSample(t, s, uv).x; }\n\
               @fragment fn main(@location(0) uv: vec2f, @location(1) k: f32) -> @location(0) vec4f {\n\
                 let v = f(uv);\n  if (k > 0.5 && v > 0.5) { p = 1.0; return vec4f(1.0); }\n  return vec4f(0.0);\n}";
    let config = Config {
        profile: crate::config::Profile::Baseline,
        ..Config::default()
    };
    let out = crate::run(src, &config).expect("run failed").source;
    assert_valid_wgsl(&out);
    assert!(
        !short_circuit_rhs_text(&out, "&&").contains('('),
        "the sampling call must stay bound before the `if`: {out}"
    );
}

/// Past `discard` the invocation runs on as a helper; quad neighbours read the store via `dpdx`.
#[test]
fn a_store_pending_at_a_discard_survives() {
    let src = "@fragment\n\
               fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {\n\
                 var x: f32 = 0.0;\n\
                 if (p.y > 100.0) { x = p.x * 3.0; discard; }\n\
                 let d = dpdx(x);\n  return vec4<f32>(d, 0.0, 0.0, 1.0);\n}";
    let out = minify(src);
    assert!(out.contains("*3;discard;"), "the store must survive: {out}");
    assert!(
        !out.contains("dpdx(0"),
        "the derivative must read the local: {out}"
    );
}

#[test]
fn a_float_modulo_keeps_the_input_const_ness() {
    let forwarded = |body: &str| {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\n\
             @compute @workgroup_size(1) fn main() {{\n  {body}\n}}"
        );
        minify(&src)
    };
    let out = forwarded("var a = 33554432.0;\n  var b = 3.0;\n  o[0] = a % b;");
    assert!(
        out.contains("var ") && !out.contains("0x1p25%3"),
        "load_dedup must not forward both operands: {out}"
    );
    let out = forwarded("var a: f32;\n  o[0] = 33554432.0 % (a + 3.0);");
    assert!(
        out.contains("var ") && !out.contains("0x1p25%3"),
        "const_fold must not fold the zero-init local into the divisor: {out}"
    );
    let out = forwarded("var a = 33554432.0;\n  var b = 3.0;\n  o[0] = a * b;");
    assert!(
        !out.contains("var "),
        "`*` without a zero still folds: {out}"
    );

    let src = "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\n\
               fn g(a: f32) -> f32 { return a % 3.0; }\n\
               @compute @workgroup_size(1) fn main() { o[0] = g(33554432.0); }";
    let out = minify(src);
    assert!(
        out.contains("fn ") && !out.contains("0x1p25%"),
        "inlining must not substitute the const argument: {out}"
    );
}

#[test]
fn a_preload_under_a_short_circuit_operand_keeps_the_plain_loop() {
    let src = "var<workgroup> flag: u32;\n\
               @group(0)@binding(0) var<storage,read_write> out: array<u32>;\n\
               @compute @workgroup_size(4) fn main(@builtin(local_invocation_index) li: u32) {\n\
                 var i: u32 = 0u;\n\
                 loop {\n    let r = workgroupUniformLoad(&flag);\n\
                   if (!(i < 4u && r == 0u)) { break; }\n    out[li] = i;\n\
                   continuing { i = i + 1u; }\n  }\n}";
    let out = minify(src);
    assert!(
        out.contains("loop{") && !out.contains("for("),
        "the for-conversion must be declined: {out}"
    );
}

#[test]
fn a_continuing_clause_reading_a_body_bound_result_keeps_the_plain_loop() {
    let src = "@group(0)@binding(0) var<storage,read_write> out: array<atomic<u32>>;\n\
               @compute @workgroup_size(1) fn main() {\n\
                 var i: u32 = 0u;\n\
                 loop {\n    if (i >= 10u) { break; }\n\
                   let old = atomicAdd(&out[0], 1u);\n\
                   continuing { i = i + old; }\n  }\n}";
    let out = minify(src);
    assert!(
        out.contains("var ") && out.contains("loop{") && !out.contains("_e"),
        "{out}"
    );
}

#[test]
fn a_helper_with_a_diagnostic_filter_is_not_inlined() {
    let src = "@group(0) @binding(0) var t: texture_2d<f32>;\n\
               @group(0) @binding(1) var s: sampler;\n\
               @diagnostic(off, derivative_uniformity)\n\
               fn f(uv: vec2f) -> f32 { return textureSample(t, s, uv).x; }\n\
               @fragment fn main(@location(0) uv: vec2f, @location(1) k: f32) -> @location(0) vec4f {\n\
                 if (k > 0.5) { return vec4f(f(uv)); }\n  return vec4f(0.0);\n}";
    let out = minify(src);
    assert!(
        out.contains("@diagnostic(off,derivative_uniformity)fn "),
        "the filtered helper must survive with its attribute: {out}"
    );
}

#[test]
fn a_cheap_wrapper_over_a_stashed_call_binds_before_reuse() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<f32>;\n\
               var<private> p: u32;\n\
               fn f() -> f32 { p = p + 1u; return 1.0; }\n\
               @compute @workgroup_size(1) fn main() {\n\
                 let a = f();\n  let c = -a;\n  out[0] = c + c;\n  out[1] = f32(p);\n}";
    for profile in [
        crate::config::Profile::Baseline,
        crate::config::Profile::Max,
    ] {
        let config = Config {
            profile,
            preserve_symbols: vec!["f".to_string()],
            ..Config::default()
        };
        let out = crate::run(src, &config).expect("run failed").source;
        assert_valid_wgsl(&out);
        // `fn f()`, `fn main()`, and exactly one call.
        assert_eq!(
            out.matches("()").count(),
            3,
            "the call must render once: {out}"
        );
    }
}

#[test]
fn const_float_modulo_pair_stays_runtime() {
    let src = "@group(0)@binding(0) var<storage,read_write> out: array<u32>;\
        @compute @workgroup_size(1) fn main(){ let a = 33554432.0f; out[0] = bitcast<u32>(a % 3.0f); }";
    let out = minify(src);
    assert!(
        !out.contains("0x1p25%3") && out.contains("=0x1p25;") && out.contains("%3);"),
        "the const pair must not become an abstract const-expression: {out}"
    );
}

#[test]
fn an_override_expression_array_size_is_spelled_in_place() {
    let src = "override O2 : i32 = 3;\
        override N : i32;\
        var<workgroup> w : array<i32, N * 2>;\
        @group(0) @binding(0) var<storage, read_write> out : array<i32>;\
        @compute @workgroup_size(1) fn main() {\
          w[0] = O2; out[0] = workgroupUniformLoad(&w[0]) + i32(arrayLength(&out)); }";
    let out = minify(src);
    assert!(
        out.contains("override O2:i32=3;override N:i32;")
            && out.matches("override ").count() == 2
            && out.contains("array<i32,(N*2)>"),
        "user overrides keep their names, the anonymous one is its expression: {out}"
    );
    let module = crate::io::parse_wgsl(&out).expect("re-parses");
    let anonymous = module
        .overrides
        .iter()
        .filter(|(_, o)| o.name.is_none())
        .count();
    assert_eq!(
        anonymous, 1,
        "the size re-parses to one anonymous override: {out}"
    );
}

#[test]
fn an_aliased_override_sized_array_spells_its_size_in_the_alias() {
    let src = "override N: u32 = 4u;        alias T = array<u32, N * 2>;        var<workgroup> w1: T; var<workgroup> w2: T; var<workgroup> w3: T; var<workgroup> w4: T;        @group(0) @binding(0) var<storage, read_write> out: array<u32>;        fn f(p: ptr<workgroup, T>) -> u32 { return (*p)[0] + (*p)[1]; }        @compute @workgroup_size(1) fn main() {          w1[0] = 1u; w2[1] = 2u; w3[2] = 3u; w4[3] = 4u;          out[0] = f(&w1) + f(&w2) + f(&w3) + f(&w4); }";
    let out = minify(src);
    assert!(
        out.starts_with("alias ")
            && out.contains("=array<u32,(N*2)>;")
            && !out.contains("array<u32,>")
            && out.matches("override ").count() == 1,
        "the alias spells the anonymous override's expression: {out}"
    );
    let module = crate::io::parse_wgsl(&out).expect("re-parses");
    assert!(
        module.global_variables.iter().all(|(_, g)| {
            g.space != naga::AddressSpace::WorkGroup
                || matches!(
                    module.types[g.ty].inner,
                    naga::TypeInner::Array {
                        size: naga::ArraySize::Pending(_),
                        ..
                    }
                )
        }),
        "every workgroup array keeps its override size: {out}"
    );
}

#[test]
fn an_override_size_spelling_a_type_is_spelled_at_construction() {
    for (size, spelled) in [
        ("u32(K)", "array<u32,(u32(K))>"),
        ("u32(K) * 2u", "array<u32,(u32(K)*2)>"),
        ("bitcast<u32>(K)", "array<u32,(bitcast<u32>(K))>"),
        ("u32(F * 2.0)", "array<u32,(u32(F*2))>"),
    ] {
        let src = format!(
            "override K: i32 = 2; override F: f32 = 1.5;\
             var<workgroup> w: array<u32, {size}>;\
             @group(0) @binding(0) var<storage, read_write> o: array<u32>;\
             @compute @workgroup_size(1) fn main() {{\
               w[0] = 1u; o[0] = workgroupUniformLoad(&w[0]); }}"
        );
        let out = minify(&src);
        assert!(out.contains(spelled), "{size}: {out}");
        let module = crate::io::parse_wgsl(&out).expect("re-parses");
        assert_eq!(
            module
                .overrides
                .iter()
                .filter(|(_, o)| o.name.is_none())
                .count(),
            1,
            "{size}: {out}"
        );
    }
}

/// naga's extension, which tint does not read: dropped, a forced or conservative depth test
/// vanishes on wgpu.
#[test]
fn a_fragment_entry_point_keeps_its_early_depth_test() {
    use naga::{ConservativeDepth as D, EarlyDepthTest as T};
    for (attr, expected) in [
        ("force", T::Force),
        (
            "greater_equal",
            T::Allow {
                conservative: D::GreaterEqual,
            },
        ),
        (
            "less_equal",
            T::Allow {
                conservative: D::LessEqual,
            },
        ),
        (
            "unchanged",
            T::Allow {
                conservative: D::Unchanged,
            },
        ),
    ] {
        let src = format!(
            "@fragment @early_depth_test({attr}) fn main(@builtin(position) p: vec4f) \
             -> @builtin(frag_depth) f32 {{ return p.z - 0.1; }}"
        );
        let out = minify(&src);
        assert!(out.contains(&format!("@early_depth_test({attr})")), "{out}");
        let module = crate::io::parse_wgsl(&out).expect("re-parses");
        assert_eq!(
            module.entry_points[0].early_depth_test,
            Some(expected),
            "{out}"
        );
    }
}

#[test]
fn matrix_local_passed_by_pointer_keeps_its_declared_type() {
    let src = "struct S { m: mat3x3<f32>, n: mat3x3<f32> }\
        @group(0) @binding(0) var<uniform> u: S;\
        fn f(p: ptr<function, mat3x3<f32>>) -> f32 { return (*p)[0][0]; }\
        @compute @workgroup_size(1) fn main() {\
          var a: mat3x3<f32> = u.m;  var b: mat3x3<f32> = u.n;\
          var p: mat3x3<f32> = a * b;  var q: mat3x3<f32> = b * a;  var r: mat3x3<f32> = a + b;\
          _ = f(&p) + f(&q) + f(&r); }";
    // Preserved: three clones of `(*p)[0][0]` would price cheaper than the
    // definition and dissolve the pointer calls this fixture is about.
    let config = Config {
        preserve_symbols: vec!["f".to_string()],
        ..Config::default()
    };
    let out = on_big_stack(move || crate::run(src, &config).expect("run failed"));
    assert!(
        out.report.fallback.is_none() && !out.source.contains("_e"),
        "the generator's text must survive the re-parse: {}",
        out.source
    );
    // Name-agnostic: every `var` initialised from a product keeps `: T`.
    let typed_var_count = out
        .source
        .split("var ")
        .skip(1)
        .filter(|rest| {
            rest.split('=')
                .next()
                .is_some_and(|decl| decl.contains(':'))
        })
        .count();
    assert!(
        typed_var_count >= 3,
        "the pointer-argument locals are declared with their type: {}",
        out.source
    );
}

#[test]
fn pointer_argument_locals_spell_the_alias_at_every_declaration_site() {
    let head = "@group(0) @binding(0) var<storage, read_write> out: array<mat4x4<f32>>;\
        @group(0) @binding(1) var<storage, read> inm: array<mat4x4<f32>>;\
        fn f(p: ptr<function, mat4x4<f32>>) { (*p)[0][0] += 1.0; }\
        fn g1(a: mat4x4<f32>, b: mat4x4<f32>) -> mat4x4<f32> { return a * b; }\
        fn g2(a: mat4x4<f32>, b: mat4x4<f32>) -> mat4x4<f32> { return a + b; }\
        fn g3(a: mat4x4<f32>, b: mat4x4<f32>) -> mat4x4<f32> { return a - b; }";
    let copy = format!(
        "{head} @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {{\
           var a = inm[id.x] * inm[id.y]; var b = a; a[1][1] = 7.0; f(&b);\
           out[0] = g1(a, b); out[1] = g2(a, b); out[2] = g3(a, b); out[4] = b; out[5] = a; }}"
    );
    let header = format!(
        "{head} @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {{\
           var acc = inm[0];\
           for (var m = inm[id.x] * inm[id.y]; m[0][0] < 10.0; m = m * inm[1]) {{\
             f(&m); acc = g2(acc, g3(m, m)); }}\
           out[0] = acc; }}"
    );
    // No inlining (preserved helpers, zero node budget) keeps every
    // `mat4x4<f32>` spelling, so an alias is minted.
    let config = Config {
        max_inline_node_count: Some(0),
        preserve_symbols: ["f", "g1", "g2", "g3"].map(String::from).to_vec(),
        ..Config::default()
    };
    for (src, site) in [(copy, "var "), (header, "for(var ")] {
        let config = config.clone();
        let out = on_big_stack(move || crate::run(&src, &config).expect("run failed"));
        assert!(
            out.report.fallback.is_none() && !out.source.contains("_e"),
            "the generator's text must survive the re-parse: {}",
            out.source
        );
        let alias = out
            .source
            .strip_prefix("alias ")
            .and_then(|s| s.split('=').next())
            .expect("an alias is minted");
        assert!(
            out.source.contains(site) && out.source.contains(&format!(":{alias}=")),
            "the `{site}` declaration spells the alias: {}",
            out.source
        );
    }
    // Inlined, nothing is aliased: the copy stays untyped.
    let plain = "@group(0) @binding(0) var<storage, read_write> out: array<mat4x4<f32>>;\
        fn f(p: ptr<function, mat4x4<f32>>) { (*p)[0][0] += 1.0; }\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {\
          var a = mat4x4<f32>(vec4f(1.0), vec4f(2.0), vec4f(3.0), vec4f(f32(id.x)));\
          var b = a; f(&b); out[0] = a * b; out[1] = b; }";
    let out = on_big_stack(move || crate::run(plain, &Config::default()).expect("run failed"));
    assert!(
        out.report.fallback.is_none()
            && !out.source.contains("alias ")
            && !out.source.contains(":mat4x4f="),
        "no alias, no declared type: {}",
        out.source
    );
}

#[test]
fn swizzle_merged_base_is_not_let_bound() {
    let src = "@group(0) @binding(0) var<uniform> u : vec4f;\
        @fragment fn fs() -> @location(0) vec4f {\
        let a = u * 2.0; return vec4f(a.x, a.y, 0.0, 1.0);}";
    let out = minify(src);
    assert!(
        out.contains("vec4((A*2).xy,0,1)"),
        "the swizzle-merged base was still let-bound: {out}"
    );
    assert!(
        !out.contains("let "),
        "a single-use let survived the swizzle-merge discount: {out}"
    );
    assert_eq!(
        minify(&out),
        out,
        "swizzle-merge pricing must be idempotent"
    );
}

#[test]
fn splat_collapsed_value_is_not_let_bound() {
    let src = "@fragment fn fs(@builtin(position) p : vec4f) -> @location(0) vec4f {\
        let d = pow(p.x, 1.7); return vec4f(d, d, d, d);}";
    let out = minify(src);
    assert!(
        out.contains("return vec4(pow("),
        "the splat-collapsed value was still let-bound: {out}"
    );
    assert_eq!(minify(&out), out, "splat pricing must be idempotent");
}

#[test]
fn swizzle_base_over_a_call_stays_bound() {
    let src = "@group(0) @binding(0) var<storage, read_write> o : array<vec4f>;\
        var<private> n : i32;\
        fn tick(x : f32) -> vec4f { n = n + 1; o[n] = vec4f(x);\
        return vec4f(x, x * 2.0, x * 3.0, x * 4.0); }\
        @fragment fn fs(@builtin(position) p : vec4f) -> @location(0) vec4f {\
        let a = tick(p.x) * 2.0; return vec4f(a.x, a.y, 0.0, 1.0);}";
    let out = minify_preserving(src, &["tick"]);
    assert_eq!(
        out.matches("tick(").count(),
        2,
        "the call must be spelled once at its definition and once at its site: {out}"
    );
    assert!(
        out.contains("=tick("),
        "a base whose cone holds a call must stay let-bound: {out}"
    );
}

#[test]
fn splat_column_of_a_flattened_matrix_keeps_its_call_bound() {
    let src = "@group(0) @binding(0) var<storage, read_write> o : array<f32>;\
        var<private> n : u32;\
        fn tick() -> f32 { n = n + 1u; return f32(n); }\
        @compute @workgroup_size(1) fn main() {\
        let v = tick();\
        let m = mat2x2f(vec2f(v, v), vec2f(1.0, 2.0));\
        o[0] = m[0][0] + m[1][1];}";
    let out = minify_preserving(src, &["tick"]);
    assert_eq!(
        out.matches("tick(").count(),
        2,
        "the call must be spelled once at its definition and once at its site: {out}"
    );
    assert!(
        out.contains("=tick("),
        "a splat column the matrix arm may flatten must keep its call bound: {out}"
    );
}

#[test]
fn splat_over_an_image_op_stays_bound_outside_a_loop() {
    let src = "@group(0) @binding(0) var<storage, read_write> o : array<f32>;\
        @group(0) @binding(2) var t : texture_2d<f32>;\
        @compute @workgroup_size(1) fn main() {\
        let s = textureLoad(t, vec2i(0), 0).x;\
        let v = vec4f(s, s, s, s);\
        var acc = 0.0;\
        for (var i = 0; i < 4; i++) { acc = acc + dot(v, vec4f(f32(i))); }\
        o[0] = acc;}";
    let out = minify(src);
    let (before_loop, in_loop) = out.split_once("for(").expect("a loop survives");
    assert!(
        before_loop.contains("textureLoad("),
        "the fetch must stay bound outside the loop: {out}"
    );
    assert!(
        !in_loop.contains("textureLoad("),
        "the fetch must not sink into the loop body: {out}"
    );
}

// MARK: Splice-gate and emitter regressions

#[test]
fn a_nested_call_argument_is_judged_on_the_inner_splices_value() {
    for (body, spelled) in [
        ("fn h(p: f32) -> f32 { return -p; }", "-B"),
        ("fn h(p: f32) -> f32 { return p * -1.0; }", "B*-1"),
    ] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
             fn f() -> f32 {{ return 0.0; }}\
             {body}\
             @compute @workgroup_size(1) fn main() {{ o[0] = bitcast<u32>(h(f() + 0.0)); }}"
        );
        let out = minify(&src);
        assert!(
            !out.contains("-0.") && !out.contains("0f*-1"),
            "the negation must stay a runtime operation: {out}"
        );
        assert!(
            out.contains(spelled),
            "the sign-sensitive operator survives: {out}"
        );
    }
}

#[test]
fn a_nested_call_argument_that_zeroes_a_divisor_keeps_the_outer_call() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
        fn f() -> u32 { return 1u; }\
        fn h(d: u32) -> u32 { return o[1] / d; }\
        @compute @workgroup_size(1) fn main() { o[0] = h(f() - 1u); }";
    let out = minify(src);
    assert!(
        out.contains("fn ") && !out.contains("/(1-1)") && !out.contains("/0"),
        "the outer call must survive with a runtime divisor: {out}"
    );
}

#[test]
fn a_computed_zero_crossing_a_sign_sensitive_operator_stays_runtime() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
        fn f(p: u32) -> f32 { if (o[2] > 0u) { o[1] = 1u; } return -f32(p); }\
        fn g(p: f32) -> f32 { if (o[3] > 0u) { o[1] = 1u; } return -(p - 1.0); }\
        @compute @workgroup_size(1) fn main() {\
          o[0] = bitcast<u32>(f(0u));\
          o[4] = bitcast<u32>(g(1.0));\
          var q = 1.0;\
          o[5] = bitcast<u32>(-(q - 1.0));\
          var r = 3.0;\
          o[6] = bitcast<u32>(-(r - 1.0));\
        }";
    let out = minify(src);
    assert!(
        !out.contains("-0."),
        "no negative-zero literal may appear: {out}"
    );
    assert!(
        out.contains("-f32(") && out.contains("-(") && out.contains("var "),
        "the negations stay runtime, the forwarded var survives: {out}"
    );
    assert!(
        out.contains("3221225472"),
        "a non-zero result still folds (`-(3-1)` is `-2`): {out}"
    );
}

#[test]
fn an_out_of_range_conversion_operand_keeps_its_type() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        fn conv(x: f32) -> i32 { return i32(x) + 1; }\
        fn convs(x: f32) -> vec2i { return vec2i(vec2f(x)) + vec2i(1); }\
        @compute @workgroup_size(1) fn main() {\
          var f = 3e9; out[0] = bitcast<u32>(i32(f));\
          var g = 5e9; out[1] = u32(g);\
          out[2] = bitcast<u32>(conv(3e9));\
          out[3] = bitcast<u32>(convs(3e9).x);\
          out[4] = k(1.0);\
        }\
        fn k(p: f32) -> u32 { var v0: i32 = i32(p) - 7; v0 = v0 * v0 + 1;\
          return vec4u(vec4i(v0, -7, -7, -7)).y; }";
    let out = minify(src);
    assert!(
        out.contains("i32(3e9f)") && out.contains("u32(5e9f)"),
        "scalar operands keep the f32 suffix: {out}"
    );
    assert!(
        out.contains("vec2i(vec2f(3e9))"),
        "a splat operand spells its constructor type: {out}"
    );
    assert!(
        out.contains("vec4u(vec4i(37,-7,-7,-7))") || out.contains("4294967289"),
        "an all-literal operand with a negative i32 lane spells its type: {out}"
    );
}

#[test]
fn a_call_inside_a_shared_pointer_chain_stays_bound() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        fn f() -> u32 { out[8] = out[8] + 1u; return out[8] % 8u; }\
        @compute @workgroup_size(1) fn main() {\
          let p = &out[f()]; *p = 100u; out[16] = *p;\
          let q = &out[f()]; *q = 300u; *q = 500u; out[17] = *q;\
        }";
    let out = minify_preserving(src, &["f"]);
    assert_eq!(
        out.matches("=f()").count(),
        2,
        "each call is spelled once, bound at its own statement: {out}"
    );
}

#[test]
fn a_const_index_into_an_override_sized_array_stays_runtime() {
    let src = "override N: u32 = 4u;\
        var<workgroup> wg: array<u32, N>;\
        @group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        fn wr(i: u32) { wg[i] = 1u; }\
        @compute @workgroup_size(1) fn main() {\
          wr(8u);\
          let x = 8u; wg[x] = 2u;\
          var i = 0u; i = 5u; wg[i] = 3u;\
          wg[0] = 4u;\
          out[0] = wg[0] + wg[1];\
        }";
    let out = minify(src);
    assert!(!out.contains("[8]") && !out.contains("[5]"), "{out}");
    assert!(
        out.contains("[0]=4"),
        "index 0 is in bounds for every count: {out}"
    );
}

#[test]
fn a_subsplat_spelling_counts_as_a_use_of_its_alias() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
        @group(0) @binding(1) var<storage, read_write> p: array<vec3f>;\
        @compute @workgroup_size(1) fn other(@builtin(global_invocation_id) id: vec3u) {\
          var q: vec3f = p[id.x] * 2.0;\
          var r: vec3f = q + vec3f(1.0, 2.0, 3.0);\
          p[id.y] = q + r + vec3f(4.0, 5.0, 6.0) + vec3f(7.0, 8.0, 9.0) + vec3f(10.0, 11.0, 12.0)\
            + vec3f(13.0, 14.0, 15.0);\
        }\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {\
          o[id.y] = vec4f(2.0, 2.0, 2.0, f32(id.x));\
        }";
    let config = Config::default();
    let out = crate::run(src, &config).expect("run failed");
    assert!(
        out.report.fallback.is_none(),
        "the generator's text must pass the self-check: {}",
        out.source
    );
}

#[test]
fn a_deep_manufactured_divisor_is_bound() {
    let terms = "+1u".repeat(40);
    let src = format!(
        "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
         fn f(v: u32) -> u32 {{ return out[1] / (unpack4xU8(v).x{terms}-40u); }}\
         @compute @workgroup_size(1) fn main() {{ out[0] = f(256u); }}"
    );
    let out = minify(&src);
    assert!(out.contains("let "), "the divisor must be let-bound: {out}");
}

#[test]
fn a_divisor_only_naga_can_fold_keeps_its_call() {
    for (helper, call) in [
        (
            "fn f() -> vec2u { return vec2u(4u, 4u); }",
            "out[1] << dot(f(), f())",
        ),
        (
            "const V = vec4u(0u, 1u, 2u, 3u); fn f() -> vec4u { return V; }",
            "out[1] / f().x",
        ),
        (
            "fn f(v: vec2f) -> u32 { return u32(length(v)); }",
            "out[1] / f(vec2f(0.0))",
        ),
        (
            "fn f(v: vec2f) -> u32 { return u32(vec2u(v).x); }",
            "out[1] / f(vec2f(0.0))",
        ),
    ] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
             {helper}\
             @compute @workgroup_size(1) fn main() {{ out[0] = {call}; }}"
        );
        let config = Config::default();
        let result = crate::run(&src, &config).expect("run failed");
        assert!(
            result.report.bailout.is_none(),
            "the module must not ship compacted: {}",
            result.source
        );
    }
}

#[test]
fn a_multi_site_clone_declined_at_one_site_lands_at_none() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        fn f() -> vec2u { return vec2u(4u, 4u); }\
        @compute @workgroup_size(1) fn main() { out[0] = out[1] << dot(f(), f()); }";
    let out = minify(src);
    assert_eq!(
        out.matches("vec2u(4)").count(),
        1,
        "the body is spelled once, in the definition: {out}"
    );
    assert!(out.contains("dot(a(),a())"), "both calls stay: {out}");
}

#[test]
fn an_image_op_read_by_break_if_stays_bound_outside_the_loop() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
        @group(0) @binding(2) var t: texture_2d<f32>;\
        @compute @workgroup_size(1) fn main() {\
          let lim = textureLoad(t, vec2i(1, 2), 0);\
          var i = 0u;\
          loop { o[i] = vec4f(1.0); i++; continuing { break if f32(i) > lim.x; } }\
        }";
    let out = minify(src);
    let (before_loop, in_loop) = out.split_once("loop{").expect("a loop survives");
    assert!(before_loop.contains("textureLoad("), "{out}");
    assert!(!in_loop.contains("textureLoad("), "{out}");
}

/// Scalar lanes of each value `src`'s entry point stores, as naga's front end folds them.
fn naga_stored_lanes(src: &str) -> Vec<Vec<naga::Literal>> {
    fn lanes(
        arena: &naga::Arena<naga::Expression>,
        h: naga::Handle<naga::Expression>,
    ) -> Vec<naga::Literal> {
        match &arena[h] {
            naga::Expression::Literal(l) => vec![*l],
            naga::Expression::Compose { components, .. } => {
                components.iter().flat_map(|&c| lanes(arena, c)).collect()
            }
            _ => Vec::new(),
        }
    }
    let module = crate::io::parse_wgsl(src).expect("re-parses");
    let func = &module.entry_points[0].function;
    func.body
        .iter()
        .filter_map(|stmt| match stmt {
            naga::Statement::Store { value, .. } => Some(lanes(&func.expressions, *value)),
            _ => None,
        })
        .collect()
}

/// Two operands that print abstract evaluate abstractly: exactly (no `i32` / `u32` wrap) and over
/// the spelled decimals (`2.501` is not the `f32` 2.50099992). naga stores what the input computes.
#[test]
fn an_abstract_operand_pair_computes_in_its_own_type() {
    use naga::Literal as L;
    let cases: [(&str, Option<u64>, Vec<L>); 4] = [
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<vec2f>;\
             @compute @workgroup_size(1) fn main() { var v: vec2i; v = vec2i(-16, 3);\
             v *= vec2i(2147483647, 5); o[0] = vec2f(v); }",
            None,
            vec![L::F32(16.0), L::F32(15.0)],
        ),
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<vec2f>;\
             @compute @workgroup_size(1) fn main() { var c: vec2f; c = vec2f(2.501, 1.0);\
             c += vec2f(-7.649, 1.0); o[0] = c; }",
            None,
            vec![L::F32(2.501f32 + -7.649f32), L::F32(2.0)],
        ),
        // Literal pairs reach the emitter unfolded only in a bisect cut.
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\
             @compute @workgroup_size(1) fn main() { let a = 1u; let b = 2u; o[0] = f32(a - b); }",
            Some(0),
            vec![L::F32(4294967296.0)],
        ),
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\
             @compute @workgroup_size(1) fn main() { let c = 2.501; let d = -7.649; o[0] = c + d; }",
            Some(0),
            vec![L::F32(2.501f32 + -7.649f32)],
        ),
    ];
    for (src, opt_bisect_limit, lanes) in cases {
        let config = Config {
            trace: crate::config::TraceConfig {
                opt_bisect_limit,
                ..Default::default()
            },
            ..Config::default()
        };
        let out = on_big_stack(move || crate::run(src, &config).expect("run failed"));
        assert_eq!(naga_stored_lanes(&out.source), [lanes], "{}", out.source);
    }
}

/// A literal pair the pair rule leaves bare is abstract where it stands: a hazard binding of one
/// keeps its type (untyped, `4000000000+0` is an i32 to tint where naga folds it), and an outer
/// operator types it (`2*3*1073741824` overflows `u32` as an abstract value). Both reach the
/// emitter only in a bisect cut.
#[test]
fn a_bare_literal_pair_is_abstract_where_it_stands() {
    for (src, needle) in [
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
             @compute @workgroup_size(1) fn main() {\
               let a = 4000000000u; let b = a + 0u; o[0] = b << 1u; }",
            ":u32=4000000000+0;",
        ),
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
             @compute @workgroup_size(1) fn main() {\
               let a = 2u; let b = a * 3u; o[0] = b * 1073741824u; }",
            "u32(2*3)*1073741824",
        ),
    ] {
        let config = Config {
            trace: TraceConfig {
                opt_bisect_limit: Some(0),
                ..Default::default()
            },
            ..Config::default()
        };
        let out = on_big_stack(move || crate::run(src, &config).expect("run failed"));
        assert!(
            out.report.fallback.is_none() && out.source.contains(needle),
            "{}",
            out.source
        );
    }
}

#[test]
fn a_constant_constructor_naga_evaluates_spells_scalar_lanes() {
    use naga::Literal as L;
    let cases: [(&str, &str, Option<Vec<L>>); 4] = [
        (
            "@group(0) @binding(0) var<storage, read_write> out: array<vec2f>;\
             @group(0) @binding(1) var<storage, read> inp: array<f32>;\
             @compute @workgroup_size(1) fn main() {\
               let z = vec3f(); let v = vec4f(z, 7.0).zw; out[0] = v * inp[0]; }",
            "vec4f(0,0,0,7).zw",
            None,
        ),
        (
            "@group(0) @binding(0) var<storage, read_write> o: array<vec4i>;\
             @compute @workgroup_size(1) fn main() {\
               var z: vec2i; let a = z - vec2i(7); var c: vec4<bool>;\
               o[0] = select(vec4i(2, 3, a), vec4i(5), vec4<bool>(c.xy, true, false)); }",
            "select(vec4(2,3,-7,-7),",
            Some(vec![L::I32(2), L::I32(3), L::I32(5), L::I32(-7)]),
        ),
        (
            "@group(0) @binding(0) var<storage, read_write> out: array<vec4u>;\
             @compute @workgroup_size(1) fn main() {\
               var m: vec2<bool>;\
               out[0] = select(vec4u(1u), vec4u(2u), vec4<bool>(m, true, true)); }",
            "=vec4u(1,1,2,2);",
            Some(vec![L::U32(1), L::U32(1), L::U32(2), L::U32(2)]),
        ),
        (
            "const K = vec4f(0.95, 0.95, 0.95, 1.0);\
             @group(0) @binding(0) var<storage, read_write> out: array<vec4f>;\
             @compute @workgroup_size(1) fn main() {\
               let k = K;\
               out[0] = select(k, vec4f(3.0), vec4<bool>(true, false, true, false)); }",
            "=vec4f(.95,.95,.95,1);",
            Some(vec![L::F32(3.0), L::F32(0.95), L::F32(3.0), L::F32(1.0)]),
        ),
    ];
    for (src, spelled, stored) in cases {
        let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
        assert!(
            out.report.fallback.is_none()
                && out.report.bailout.is_none()
                && out.source.contains(spelled),
            "{spelled}: {}",
            out.source
        );
        if let Some(lanes) = stored {
            assert_eq!(naga_stored_lanes(&out.source), [lanes], "{}", out.source);
        }
    }
}

#[test]
fn a_constant_constructor_spells_lanes_the_evaluator_cannot_compute() {
    use naga::Literal as L;
    let cases = [
        (
            "const C = vec2f(1.5, 2.5);",
            "var z: vec2f; let a = vec4f(C + z, 1.0, 2.0);",
            "+0).y,1,2),",
            [L::F32(1.5), L::F32(9.0), L::F32(1.0), L::F32(9.0)],
        ),
        (
            "",
            "var z: vec3f; let a = vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0);",
            "normalize(vec3f(3,0,4)).z,2)",
            [L::F32(0.6), L::F32(9.0), L::F32(0.8), L::F32(9.0)],
        ),
        (
            "",
            "var z: vec2i; let a = vec4f(vec2f(z + vec2i(1, 2)), 1.0, 2.0);",
            "vec2f(vec2(1,2)).y,1,2)",
            [L::F32(1.0), L::F32(9.0), L::F32(1.0), L::F32(9.0)],
        ),
    ];
    for (decl, body, spelled, lanes) in cases {
        let src = format!(
            "{decl}\
             @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
             @compute @workgroup_size(1) fn main() {{ {body}\
               o[0] = select(a, vec4f(9.0), vec4<bool>(false, true, false, true)); }}"
        );
        let out = on_big_stack(move || crate::run(&src, &Config::default()).expect("run failed"));
        assert!(
            out.report.fallback.is_none()
                && out.report.bailout.is_none()
                && out.source.contains(spelled),
            "{spelled}: {}",
            out.source
        );
        assert_eq!(naga_stored_lanes(&out.source), [lanes], "{}", out.source);
    }
}

#[test]
fn a_select_arm_under_an_override_holds_no_nested_lane() {
    let cases = [
        (
            "",
            "o[0] = select(vec4f(vec3f(k, 0.0, 1.5).zx, 1.0, 2.0), vec4f(9.0), m);",
        ),
        (
            "",
            "var z: vec2f; o[0] = select(vec4f(max(z, vec2f(k)), 1.0, 2.0), vec4f(9.0), m);",
        ),
        (
            "",
            "var z: vec2f; let s = z + vec2f(1.0, k);\
             o[0] = select(vec4f(s, 1.0, 2.0), vec4f(9.0), m);\
             o[1] = select(vec4f(s, 3.0, 4.0), vec4f(8.0), m.wzyx); o[2] = vec4f(s.x + s.y);",
        ),
        (
            "",
            "var z: vec3f; let a = array<vec4f, 2>(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0), vec4f(k));\
             o[0] = select(a[0], vec4f(9.0), m); o[1] = a[1] + a[0];",
        ),
        (
            "struct S { v: vec4f, w: f32 }",
            "var z: vec3f; let s = S(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0), k);\
             o[0] = select(s.v, vec4f(9.0), m); o[1] = vec4f(s.w);",
        ),
        (
            "",
            "var z: vec3f; let c = mat2x4f(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0), vec4f(k));\
             o[0] = select(c[0], vec4f(9.0), m); o[1] = c[1];",
        ),
        (
            "",
            "var z: vec3f; let b = array<vec4<bool>, 2>(vec4<bool>(normalize(z + vec3f(3.0, 0.0, 4.0)) > vec3f(0.5), true), vec4<bool>(k > 1.0));\
             o[0] = select(vec4f(1.0), vec4f(9.0), b[0]); o[1] = select(vec4f(2.0), vec4f(8.0), b[1]);",
        ),
        // An identity lane constructor prints as its base, which then meets the reader.
        (
            "",
            "var z: vec3f; let t = vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0);\
             o[0] = select(vec4f(t.x, t.y, t.z, t.w), vec4f(k), m);",
        ),
        (
            "struct S { v: vec4f, w: f32 }",
            "var z: vec3f; let s = S(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0), k); let t = s.v;\
             o[0] = select(vec4f(t.x, t.y, t.z, t.w), vec4f(9.0), m);",
        ),
        (
            "",
            "var z: vec3f; let b = vec4<bool>(normalize(z + vec3f(3.0, 0.0, 4.0)) > vec3f(0.5), true);\
             o[0] = select(vec4f(1.0), vec4f(k), vec4<bool>(b.x, b.y, b.z, b.w));",
        ),
    ];
    for (decl, body) in cases {
        let src = format!(
            "override k: f32 = 3.0; {decl}\
             @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
             @compute @workgroup_size(1) fn main() {{\
               let m = vec4<bool>(false, true, false, true); {body} }}"
        );
        let out = on_big_stack(move || crate::run(&src, &Config::default()).expect("run failed"));
        let module = crate::io::parse_wgsl(&out.source).expect("re-parses");
        let info = crate::io::validate_module(&module).expect("validates");
        let (func, finfo) = (&module.entry_points[0].function, info.get_entry_point(0));
        // Every constant vector constructor of the text, which naga's pipeline-time evaluation
        // reaches through `let`s; a `var` read is runtime.
        let classes = crate::analysis::Classes::of(&func.expressions);
        let nested = func.expressions.iter().any(|(h, e)| {
            matches!(e, naga::Expression::Compose { components, .. }
            if classes[h].any(crate::analysis::ExprClass::CONST_CONE)
                && matches!(finfo[h].ty.inner_with(&module.types), naga::TypeInner::Vector { .. })
                && components.iter().any(|&c| !matches!(
                    finfo[c].ty.inner_with(&module.types),
                    naga::TypeInner::Scalar(_)
                )))
        });
        assert!(!nested && out.report.bailout.is_none(), "{}", out.source);
    }
}

#[test]
fn a_select_over_an_aggregates_element_spells_its_lanes() {
    let cases = [
        (
            "",
            "let a = array<vec4f, 1>(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0)); o[0] = select(a[0], vec4f(9.0), m);",
        ),
        (
            "struct S { v: vec4f }",
            "let s = S(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0)); o[0] = select(s.v, vec4f(9.0), m);",
        ),
        (
            "",
            "let c = mat2x4f(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0), vec4f(1.0)); o[0] = select(c[0], vec4f(9.0), m);",
        ),
        (
            "",
            "let a = array<vec4f, 1>(vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0)); o[0] = select(a[0].xyzw, vec4f(9.0), m);",
        ),
    ];
    for (decl, body) in cases {
        let src = format!(
            "{decl}\
             @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
             @compute @workgroup_size(1) fn main() {{ var z: vec3f;\
               let m = vec4<bool>(false, true, false, true); {body} }}"
        );
        let out = on_big_stack(move || crate::run(&src, &Config::default()).expect("run failed"));
        assert!(
            out.report.fallback.is_none()
                && out.report.bailout.is_none()
                && out.source.contains("normalize(vec3f(3,0,4)).x"),
            "{}",
            out.source
        );
    }
}

#[test]
fn a_matrix_product_spells_its_columns_flat() {
    let src = "override k: f32 = 3.0;\
        @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
        @compute @workgroup_size(1) fn main() {\
          o[0] = mat2x4f(vec4f(1.25, 1.25, 1.25, k), vec4f(k)) * vec2f(1, 10); }";
    let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
    assert!(out.source.contains("(1.25,1.25,1.25,k)"), "{}", out.source);
    let src = "override k: f32 = 1.0;\
        @group(0) @binding(0) var<storage, read_write> o: array<f32>;\
        @group(0) @binding(1) var<storage, read_write> p: array<vec3f>;\
        @group(0) @binding(2) var<storage, read_write> q: array<vec2f>;\
        @compute @workgroup_size(1) fn main() {\
          p[0] = vec3f(o[1]); p[1] = vec3f(o[2]); p[2] = vec3f(o[3]); p[3] = vec3f(o[4]);\
          q[0] = vec2f(o[1]); q[1] = vec2f(o[2]); q[2] = vec2f(o[3]); q[3] = vec2f(o[4]);\
          o[0] = dot(mat2x3f(vec3f(), vec3f(3.0, 1.25, 1.25))\
            * select(vec2f(k, k), vec2f(-2.5, 3.0), true), vec3f(1.0)); }";
    let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
    assert!(
        out.report.fallback.is_none() && out.report.bailout.is_none(),
        "{:?}: {}",
        out.report.fallback,
        out.source
    );
}

#[test]
fn an_atomic_operand_spells_i32_min() {
    let src = "@group(0) @binding(0) var<storage, read_write> a: atomic<i32>;\
        @compute @workgroup_size(1) fn main() { atomicMin(&a, -2147483647 - 1); }";
    let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
    assert!(
        out.report.fallback.is_none() && out.source.contains("atomicMin(&A,i32(-2147483648))"),
        "{:?}: {}",
        out.report.fallback,
        out.source
    );
}

#[test]
fn a_bound_matrix_column_keeps_the_column_form() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        @compute @workgroup_size(1) fn main() {\
          let z = vec2f(0.0);\
          out[0] = bitcast<u32>(normalize(z).x);\
          let m = mat2x2f(z, vec2f(1.0, 2.0));\
          let r = m * vec2f(3e38, 3e38);\
          out[1] = bitcast<u32>(r.x + r.y); }";
    let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
    assert!(
        out.report.fallback.is_none()
            && out.report.bailout.is_none()
            && !out.source.contains("mat2x2f(0,0,"),
        "{}",
        out.source
    );
}

#[test]
fn a_texture_offset_is_never_let_bound() {
    let src = "@group(0) @binding(0) var t: texture_2d<f32>;\
        @group(0) @binding(1) var s: sampler;\
        @fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f {\
          const offset = vec2<i32>(3, 1);\
          var a = vec4f(0);\
          a += textureSample(t, s, uv, offset);\
          a += textureSample(t, s, uv * 2.0, offset);\
          a += textureSampleBias(t, s, uv * 3.0, 1.0, offset);\
          return a; }";
    for mangle in [None, Some(false)] {
        let config = Config {
            mangle,
            ..Config::default()
        };
        let out = on_big_stack(move || crate::run(src, &config).expect("run failed"));
        assert!(
            out.report.fallback.is_none()
                && out.report.bailout.is_none()
                && out.source.len() < src.len(),
            "{mangle:?}: {}",
            out.source
        );
    }
}

/// Both renders exceed tint's parse depth, so the input ships.
#[test]
fn tint_parse_depth_limit_holds() {
    let chain: String = (1..=40)
        .map(|k| format!("let a{k} = sin(a{});", k - 1))
        .collect();
    let src = format!(
        "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\
         @compute @workgroup_size(1) fn main() {{ {}let a0 = o[0]; {chain} o[1] = a40; {} }}",
        "{ ".repeat(100),
        "} ".repeat(100)
    );
    let out = on_big_stack(move || crate::run(&src, &Config::default()).expect("run failed"));
    assert!(
        crate::text::parse_depth(&out.source) <= crate::text::TINT_MAX_PARSE_DEPTH,
        "{}",
        out.source
    );
    assert!(
        out.report
            .bailout
            .as_deref()
            .is_some_and(|b| b.contains("parser nesting depth")),
        "{:?}",
        out.report.bailout
    );
}

#[test]
fn the_depth_measure_reads_no_frame_the_text_lacks() {
    let pairs: String = (1..=60)
        .map(|i| format!("if (p.x * f32({i}) < u.texture_scale) {{ if (u.texture_scale < f32({i}) * p.y) {{ c += vec4f({i}.0); }} }}"))
        .collect();
    let member = format!(
        "struct U {{ texture_scale: f32, pad: vec3f }}\
         @group(0) @binding(0) var<uniform> u: U;\
         @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {{\
           var c = vec4f(0.0); {pairs} return c; }}"
    );
    let negated = format!(
        "@group(0) @binding(0) var<storage, read_write> o: f32; var<private> b: bool;\
         @compute @workgroup_size(1) fn m() {{ {}o = {}o{}; {} }}",
        "if !b { ".repeat(40),
        "sin(".repeat(50),
        ")".repeat(50),
        "} ".repeat(40)
    );
    for (src, config) in [
        (
            member,
            Config {
                preserve_interface: true,
                ..Config::default()
            },
        ),
        (negated, Config::default()),
    ] {
        let out = on_big_stack(move || crate::run(&src, &config).expect("run failed"));
        assert!(
            out.report.bailout.is_none() && out.report.fallback.is_none(),
            "{:?} {:?}",
            out.report.bailout,
            out.report.fallback
        );
    }
}

/// Forwarding a never-written local builds the shape; an aggregate reading no override binds
/// nothing.
#[test]
fn an_indexed_override_expression_aggregate_holds_as_a_var() {
    let cases = [
        (
            "var z: vec3f; let a = array<vec4f, 2>(vec4f(z, 2.0), vec4f(k)); o[0] = a[0]; o[1] = a[1];",
            "var a=array(vec4f(0,0,0,2),vec4(k));",
        ),
        (
            "var z: vec3f; o[0] = array<vec4f, 2>(vec4f(z, 2.0), vec4f(k))[1];",
            "var a=array(vec4f(0,0,0,2),vec4(k));",
        ),
        (
            "var z: vec3f; let m = mat2x4f(vec4f(z, 2.0), vec4f(k)); o[0] = m[0]; o[1] = m[1] + vec4f(1.0);",
            "=mat2x4f(vec4f(0,0,0,2),vec4(k));",
        ),
        (
            "var z: vec3f; let a = array<vec4f, 2>(vec4f(z, 2.0), vec4f(3.0)); o[0] = a[0]; o[1] = a[1];",
            // Indexed in place; whether `vec4f` gets an alias is the plan's call.
            "A[0]=array(",
        ),
        (
            "var z: vec3f; let a = array<vec4f, 2>(vec4f(z, 2.0), vec4f(k)); o[0] = a[i]; o[1] = a[i + 1u];",
            "var B=array(vec4(vec3f(),2),vec4(k));",
        ),
    ];
    for (body, spelled) in cases {
        let src = format!(
            "override k: f32 = 3.0;\
             @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
             @group(0) @binding(1) var<uniform> i: u32;\
             @compute @workgroup_size(1) fn main() {{ {body} }}"
        );
        let out = on_big_stack(move || crate::run(&src, &Config::default()).expect("run failed"));
        assert!(
            out.report.bailout.is_none()
                && out.source.contains(spelled)
                && !out.source.contains("let "),
            "{spelled}: {}",
            out.source
        );
    }
}

/// naga's `process_overrides` re-evaluates every `let` of a module that declares an override:
/// a constant index into a bound aggregate re-emits an expression (`ExpressionAlreadyInScope`),
/// and a failable consumer (`sqrt(min(k, 0))`) fails at pipeline creation. No `let` of the text
/// may hold a constant cone.
#[test]
fn a_constant_binding_under_an_override_holds_as_a_var() {
    let cases = [
        "override k: f32; @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
         @compute @workgroup_size(1) fn main() { var i: vec2i;\
         let a = array(vec2f(i) + 0.5, vec2f(1.0)); o[0] = vec4f(a[0], a[0]); o[1] = vec4f(a[0], k, k); }",
        "override k: f32; struct S { v: vec2f, w: f32 }\
         @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
         @compute @workgroup_size(1) fn main() { var i: vec2i;\
         let s = S(vec2f(i) + 0.5, k); o[0] = vec4f(k, s.v, s.w); o[1] = vec4f(s.v, s.v); }",
        "override k: f32; @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
         @compute @workgroup_size(1) fn main() { var i: vec2i; let v = vec2f(i) + 0.5;\
         let s = v.x + v.y; o[0] = vec4f(s * k); o[1] = vec4f(v, s, s); }",
        "override k: f32; @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
         @compute @workgroup_size(1) fn main() { var i: vec2i;\
         let m = mat2x2f(vec2f(i) + 0.5, vec2f(1.0)); o[0] = vec4f(m[0], m[1]) * k;\
         o[1] = vec4f(m[0], m[0]); }",
        "override k: f32 = -1.0; @group(0) @binding(0) var<storage, read_write> o: array<f32>;\
         @compute @workgroup_size(1) fn main() { var z: f32; let a = min(k, z);\
         o[0] = sqrt(a) + log(a); o[2] = a; }",
        "override k: f32 = 3.0; struct T { a: array<vec4f, 2>, w: f32 }\
         @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
         @compute @workgroup_size(1) fn main() { var z: vec3f;\
         let s = T(array<vec4f, 2>(vec4f(z, 2.0), vec4f(k)), 1.0); o[0] = s.a[0]; o[1] = s.a[1]; }",
    ];
    for src in cases {
        let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
        let module = crate::io::parse_wgsl(&out.source).expect("re-parses");
        let func = &module.entry_points[0].function;
        let classes = crate::analysis::Classes::of(&func.expressions);
        assert!(
            out.report.fallback.is_none()
                && out.report.bailout.is_none()
                && func
                    .named_expressions
                    .keys()
                    .all(|&h| !classes[h].any(crate::analysis::ExprClass::CONST_CONE)),
            "{}",
            out.source
        );
    }
}

/// A literal lane of a vector prints as its member, place or value: `vec4(1,k,2,3)[0]` hands
/// naga's `process_overrides` an index literal splitting the `Emit` range it mis-remaps
/// (`ExpressionAlreadyInScope`), and `.x` is a byte shorter.
#[test]
fn a_literal_vector_index_prints_as_a_member() {
    let src = "override k: f32 = 3.0; @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
         @compute @workgroup_size(1) fn main() { var zi: i32; var zu: u32; var v = o[5];\
         o[0] = vec4f(vec4f(1.0, k, 2.0, 3.0)[zi]);\
         o[1] = vec4f(vec4f(k, 1.0, 2.0, 3.0)[zu + 2u], 1.0, 2.0, 3.0);\
         v[zi + 1] = 4.0; o[2] = v; o[3] = vec4f(o[4][zu]); }";
    let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
    // Only the six array elements index.
    assert!(
        out.report.fallback.is_none()
            && out.report.bailout.is_none()
            && out.source.matches('[').count() == 6,
        "{}",
        out.source
    );
}

/// With no override naga's parse evaluates the `select` itself, and the nested lane an identity
/// lane constructor handed it panicked the self-check.
#[test]
fn an_identity_lane_constructor_reaches_a_select_flat() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
         @compute @workgroup_size(1) fn main() { var z: vec3f;\
         let t = vec4f(normalize(z + vec3f(3.0, 0.0, 4.0)), 2.0);\
         o[0] = select(vec4f(t.x, t.y, t.z, t.w), vec4f(9.0), vec4<bool>(false, true, false, true)); }";
    let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
    assert!(
        out.report.fallback.is_none() && out.report.bailout.is_none(),
        "{}",
        out.source
    );
}

/// The cone bits see the whole tree, where a walk capped at 64 levels answered "no override".
#[test]
fn an_override_aggregate_past_any_depth_holds_as_a_var() {
    let mut value = String::from("(z + k)");
    for i in 0..30u32 {
        value = format!("((({value}) * 3u + {}u) ^ {}u)", 2 * i + 1, 2 * i + 8);
    }
    let src = format!(
        "override k: u32 = 1u;\
         @group(0) @binding(0) var<storage, read_write> o: array<u32>;\
         @compute @workgroup_size(1) fn main() {{ var z: u32; let a = array<u32, 2>({value}, 5u);\
         var e = vec2u(a[0]); e.x += o[3]; o[0] = e.x + e.y; o[1] = a[1]; }}"
    );
    let out = on_big_stack(move || crate::run(&src, &Config::default()).expect("run failed"));
    assert!(
        out.report.bailout.is_none() && !out.source.contains(")[0]"),
        "{}",
        out.source
    );
}

#[test]
fn tint_statement_depth_limit_holds() {
    let arms: String = (1..70)
        .map(|k| format!(" else if o[0] == {k}u {{ o[1] = {k}u; }}"))
        .collect();
    let chain = format!(
        "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
         @compute @workgroup_size(1) fn main() {{ if o[0] == 0u {{ o[1] = 0u; }}{arms} }}"
    );
    let out = on_big_stack(move || crate::run(&chain, &Config::default()).expect("run failed"));
    assert!(
        out.report.fallback.is_none()
            && out.report.bailout.is_none()
            && out.source.matches("else if").count() >= 60,
        "{}",
        out.source
    );
    assert!(crate::text::statement_depth(&out.source) <= crate::text::TINT_MAX_STATEMENT_DEPTH);

    let nest =
        |n: usize, inner: &str| format!("{}{inner}{}", "if o[0] > 1u { ".repeat(n), " }".repeat(n));
    let deep = format!(
        "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
         fn g() {{ {} }}\
         @compute @workgroup_size(1) fn main() {{ {} }}",
        nest(32, "o[1] = 1u;"),
        nest(32, "g();")
    );
    let out = on_big_stack(move || crate::run(&deep, &Config::default()).expect("run failed"));
    assert!(
        crate::text::statement_depth(&out.source) <= crate::text::TINT_MAX_STATEMENT_DEPTH,
        "{}",
        out.source
    );
}

#[test]
fn a_for_header_never_repeats_the_loops_work() {
    let march = "@group(0) @binding(0) var<uniform> u: vec4f;\
        fn sdf(p: vec3f) -> f32 { let q = abs(p) - vec3f(1.0, 0.5, 0.25);\
          return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - 0.1; }\
        @fragment fn main(@builtin(position) c: vec4f) -> @location(0) vec4f {\
          let dir = normalize(vec3f(c.xy / u.xy - vec2f(0.5), 1.0));\
          var t = 0.0;\
          loop { let d = sdf(u.xyz + dir * t); if (d < 0.001 || t > 100.0) { break; } t += d; }\
          return vec4f(t); }";
    let sample = "@group(0) @binding(0) var tex: texture_2d<f32>;\
        @group(0) @binding(1) var smp: sampler;\
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {\
          var acc = 0.0;\
          loop { let c = textureSampleLevel(tex, smp, p.xy * acc, 0.0);\
            if c.x >= 0.5 { break; } acc += c.y; }\
          return vec4f(acc, 0.0, 0.0, 1.0); }";
    let deriv = "@diagnostic(off, derivative_uniformity)\
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {\
          var a = 0.0;\
          loop { let c = dpdx(p.x * a); if c >= 4.0 { break; } a += 1.0; }\
          return vec4f(a, 0.0, 0.0, 1.0); }";
    for (src, once) in [
        (march, "abs("),
        (sample, "textureSampleLevel("),
        (deriv, "dpdx("),
    ] {
        let out = minify(src);
        assert_eq!(out.matches(once).count(), 1, "{once}: {out}");
    }
}

#[test]
fn a_dot_does_not_turn_const_across_a_zero_sign() {
    let head = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        @compute @workgroup_size(1) fn main() {";
    for body in [
        "var w = -0.5; out[0] = bitcast<u32>(dot(vec2f(0.0, -0.0), vec2f(w, 3.0))); }",
        "var z: vec2f; out[0] = bitcast<u32>(dot(vec2f(-1.0, -1.0), z)); }",
    ] {
        let out = minify(&format!("{head}{body}"));
        assert!(out.contains("var "), "the operand stays runtime: {out}");
    }
    let out = minify(&format!(
        "{head}var x = 0.0; out[0] = bitcast<u32>(dot(vec2f(2.0, 1.0), vec2f(1.0, x))); }}"
    ));
    assert!(
        !out.contains("dot(") && out.contains("1073741824"),
        "2f folds: {out}"
    );
}

/// A constructor slot is judged lane by lane at a call site too: `zero()` spliced into
/// `vec2i(d.x, zero())` under a `%` once made naga reject the function and the whole inlining
/// run roll back, `f` included.
#[test]
fn a_call_result_in_a_constructor_lane_of_a_divisor_is_not_spliced() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec2i>;\
        fn zero() -> i32 { return 0; }\
        fn f(d: vec2i) -> vec2i { return d % vec2i(d.x, zero()); }\
        @compute @workgroup_size(1) fn main() { o[0] = f(o[1]); }";
    let out = on_big_stack(move || crate::run(src, &Config::default()).expect("run failed"));
    assert!(
        out.report.pass_reports.iter().all(|p| p.validation_ok)
            && out.source.matches("fn ").count() == 2,
        "{}",
        out.source
    );
}
