use super::*;

/// The CLI's big-stack worker: deep chains overflow a debug test thread's stack.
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

const TRIVIAL_SHADER: &str = r#"
        @vertex fn main() -> @builtin(position) vec4<f32> {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    "#;

#[test]
fn run_module_report_bytes_nonzero() {
    let mut module = io::parse_wgsl(TRIVIAL_SHADER).unwrap();
    let config = Config::default();
    let report = run_module(&mut module, &config).unwrap();
    assert!(report.input_bytes > 0, "input_bytes must be nonzero");
    assert!(report.output_bytes > 0, "output_bytes must be nonzero");
    assert!(
        report.output_bytes <= report.input_bytes,
        "output should not exceed input for a trivial shader"
    );
}

#[test]
fn non_const_initializer_predicate_flags_binary_override_init() {
    let m = io::parse_wgsl(
        "override d: f32;\
             override h = 2.0 * d;\
             @compute @workgroup_size(1) fn m(){ var t = h; }",
    )
    .unwrap();
    assert!(module_has_non_const_global_initializer(&m));
    assert!(module_needs_naga_baseline_skip(&m));
}

#[test]
fn ray_query_predicate_flags_module() {
    let m = io::parse_wgsl(
            "enable wgpu_ray_query;\
             @group(0)@binding(0) var acc: acceleration_structure;\
             @compute @workgroup_size(1) fn m(){\
                 var rq: ray_query;\
                 rayQueryInitialize(&rq, acc, RayDesc(4u,255u,0.1,100.0,vec3<f32>(0.0),vec3<f32>(0.0,1.0,0.0)));\
             }",
        )
        .unwrap();
    assert!(module_has_ray_query(&m));
    assert!(module_needs_naga_baseline_skip(&m));
}

#[test]
fn ray_tracing_pipeline_without_query_keeps_naga_baseline() {
    // naga's writer handles ray-tracing pipeline stages, payloads and builtins.
    let m = io::parse_wgsl(
        "enable wgpu_ray_tracing_pipeline;\
             struct P { hit: u32 }\
             var<ray_payload> payload: P;\
             @ray_generation fn rgen(){ payload = P(0u); }",
    )
    .unwrap();
    assert!(!module_has_ray_query(&m));
    assert!(!module_needs_naga_baseline_skip(&m));
}

#[test]
fn non_const_initializer_predicate_flags_binary_global_var_init() {
    let m = io::parse_wgsl(
        "override k: f32;\
             var<private> g: f32 = k * 10.0;\
             @compute @workgroup_size(1) fn m(){ g = g + 1.0; _ = k; }",
    )
    .unwrap();
    assert!(module_has_non_const_global_initializer(&m));
}

#[test]
fn non_const_initializer_predicate_ignores_const_foldable_inits() {
    let m = io::parse_wgsl(
        "const c = 2.0 * 3.0;\
             var<private> g: f32 = c;\
             override d: f32 = 1.5;\
             @compute @workgroup_size(1) fn m(){ g = g + d; }",
    )
    .unwrap();
    assert!(!module_has_non_const_global_initializer(&m));
}

#[test]
fn run_produces_generator_emit_pass() {
    let config = Config::default();
    let output = run(TRIVIAL_SHADER, &config).unwrap();
    let gen_pass = output
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit");
    assert!(
        gen_pass.is_some(),
        "report must include generator_emit pass"
    );
    let gen_pass = gen_pass.unwrap();
    assert!(gen_pass.validation_ok, "generator output must be valid");
    assert!(!gen_pass.rolled_back, "generator should not need rollback");
    assert!(
        output.report.output_bytes > 0,
        "output_bytes must be nonzero"
    );
}

#[test]
fn run_output_matches_report_bytes() {
    let config = Config::default();
    let output = run(TRIVIAL_SHADER, &config).unwrap();
    assert_eq!(
        output.source.len(),
        output.report.output_bytes,
        "report.output_bytes must match source length"
    );
    assert_eq!(
        TRIVIAL_SHADER.len(),
        output.report.input_bytes,
        "report.input_bytes must match original source length"
    );
}

#[test]
fn validate_each_pass_reports_after_bytes() {
    let config = Config {
        trace: config::TraceConfig {
            enabled: false,
            validate_each_pass: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let output = run(TRIVIAL_SHADER, &config).unwrap();
    for pr in output
        .report
        .pass_reports
        .iter()
        .filter(|p| p.pass_name != "generator_emit")
    {
        assert!(
            pr.after_bytes.is_some(),
            "pass '{}' should have after_bytes when validate_each_pass is on",
            pr.pass_name
        );
    }
}

#[test]
fn generator_emit_report_consistency() {
    let config = Config::default();
    let output = run(TRIVIAL_SHADER, &config).unwrap();
    let gen_report = output
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit")
        .expect("generator_emit pass must exist");

    if !gen_report.rolled_back {
        assert_eq!(
            gen_report.after_bytes,
            Some(output.source.len()),
            "after_bytes must match output source length"
        );
        assert!(gen_report.validation_ok);
        assert_eq!(gen_report.text_validation_ok, Some(true));
    }
    assert!(
        gen_report.before_bytes.is_none(),
        "the plain path renders no naga baseline"
    );
    assert!(gen_report.after_bytes.is_some());
    assert_eq!(
        gen_report.changed,
        output.source != TRIVIAL_SHADER,
        "changed says whether the output differs from the input"
    );
}

#[test]
fn generator_emit_reports_before_bytes_only_under_full_fidelity() {
    let config = Config {
        trace: config::TraceConfig {
            enabled: false,
            validate_each_pass: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let output = run(TRIVIAL_SHADER, &config).unwrap();
    let gen_report = output
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit")
        .expect("generator_emit pass must exist");
    assert!(gen_report.before_bytes.is_some_and(|n| n > 0));
    assert_eq!(gen_report.after_bytes, Some(output.source.len()));
    assert_eq!(gen_report.changed, output.source != TRIVIAL_SHADER);
}

// MARK: End-to-end

/// Whole-number `f32` literals where a bare spelling retypes them (a `let`, an `atan2` argument).
#[test]
fn e2e_concrete_float_literals_round_trip_after_minification() {
    let src = r#"
            @compute @workgroup_size(1)
            fn m() {
                // F32 literals as standalone let initializers (concretize path).
                let a: f32 = 1.0;
                let b: f32 = 2.0;
                // F32 literals as atan2 arguments (overload-resolution path).
                let c: f32 = atan2(a, b);
                // Vec constructor with repeated concrete-typed float component
                // (splat-collapse + bare-emit path).
                let d: vec3<f32> = vec3<f32>(3.0, 3.0, 3.0);
                // Binary-arithmetic with literal (left & right both typed).
                let e: f32 = c + 1.0;
                // Suppress unused-variable warnings in the emitted code.
                _ = d.x + e;
            }
        "#;
    let config = Config::default();
    let output = run(src, &config).expect("pipeline should succeed");
    io::parse_wgsl(&output.source).expect("minified output must round-trip");
}

#[test]
fn e2e_preserve_symbols_struct_type_survives_mangle() {
    let src = r#"
            struct Uniforms {
                resolution: vec2<f32>,
                time: f32,
            }
            @group(0) @binding(0) var<uniform> uniforms: Uniforms;
            @fragment
            fn fs_main() -> @location(0) vec4f {
                return vec4f(uniforms.resolution, uniforms.time, 1.0);
            }
        "#;
    let config = Config {
        profile: config::Profile::Max,
        mangle: Some(true),
        preserve_symbols: vec!["Uniforms".to_string()],
        ..Default::default()
    };
    let output = run(src, &config).unwrap();
    assert!(
        output.source.contains("Uniforms"),
        "preserved struct type name must survive full pipeline: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

#[test]
fn e2e_later_declarations_see_earlier_constant_names() {
    let src = "const K: vec2<i32> = vec2<i32>(42, 43);\n\
               var<private> P: vec2<i32> = K;\n\
               @group(0) @binding(0) var<storage, read_write> out: array<i32>;\n\
               @compute @workgroup_size(1) fn main() { out[0] = P.x + P.y; }";
    let config = Config {
        preserve_symbols: vec!["K".to_string()],
        ..Default::default()
    };
    let out = run(src, &config).expect("minifies").source;
    assert!(
        out.contains("=K;") && out.matches("vec2i(42,43)").count() == 1,
        "the global initializer must reuse the constant's name: {out}"
    );
    io::validate_wgsl_text(&out).expect("output must be valid WGSL");
}

#[test]
fn e2e_library_constants_keep_their_concrete_type() {
    let src = "const PI: f32 = 3.1415927;\n\
               const IX: i32 = 7;\n\
               const CF: f32 = 1.0;\n\
               const VI: vec2<i32> = vec2<i32>(42, 43);\n\
               fn use_them(x: f32) -> f32 { return x * PI + f32(IX) + CF + f32(VI.x); }";
    let config = Config {
        profile: config::Profile::Max,
        preserve_symbols: ["PI", "IX", "CF", "VI"]
            .into_iter()
            .map(str::to_string)
            .collect(),
        ..Default::default()
    };
    let once = run(src, &config).expect("library module minifies").source;
    let twice = run(&once, &config).expect("output re-minifies").source;
    assert_eq!(once, twice, "constants must survive a second pass");

    let module = io::parse_wgsl(&once).expect("output parses");
    let info = io::validate_module(&module).expect("output validates");
    for (name, expected) in [
        ("PI", naga::ScalarKind::Float),
        ("IX", naga::ScalarKind::Sint),
        ("CF", naga::ScalarKind::Float),
    ] {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("`{name}` must survive as a constant: {once}"));
        assert_eq!(
            module.types[c.ty].inner.scalar_kind(),
            Some(expected),
            "`{name}` changed type: {once}"
        );
    }
    let _ = info;
}

#[test]
fn e2e_preserve_symbols_struct_member_survives_mangle() {
    let src = r#"
            struct Uniforms {
                resolution: vec2<f32>,
                time: f32,
            }
            @group(0) @binding(0) var<uniform> uniforms: Uniforms;
            @fragment
            fn fs_main() -> @location(0) vec4f {
                return vec4f(uniforms.resolution, uniforms.time, 1.0);
            }
        "#;
    let config = Config {
        profile: config::Profile::Max,
        mangle: Some(true),
        preserve_symbols: vec!["resolution".to_string()],
        ..Default::default()
    };
    let output = run(src, &config).unwrap();
    assert!(
        output.source.contains("resolution"),
        "preserved member name must survive full pipeline: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

#[test]
fn e2e_preserve_symbols_multiple_categories() {
    let src = r#"
            const MY_CONST: f32 = 3.14;
            struct Material {
                color: vec3<f32>,
                roughness: f32,
            }
            @group(0) @binding(0) var<uniform> mat: Material;
            @fragment fn fs_main() -> @location(0) vec4f {
                return vec4f(mat.color * MY_CONST, mat.roughness);
            }
        "#;
    let config = Config {
        profile: config::Profile::Max,
        mangle: Some(true),
        preserve_symbols: vec![
            "Material".to_string(),
            "color".to_string(),
            "MY_CONST".to_string(),
        ],
        ..Default::default()
    };
    let output = run(src, &config).unwrap();
    assert!(
        output.source.contains("Material"),
        "preserved struct type must survive: {}",
        output.source
    );
    assert!(
        output.source.contains("color"),
        "preserved member must survive: {}",
        output.source
    );
    assert!(
        output.source.contains("MY_CONST"),
        "preserved constant must survive: {}",
        output.source
    );
    assert!(
        !output.source.contains("roughness"),
        "non-preserved member should be mangled: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

#[test]
fn e2e_flat_reassignment_chain_stays_depth_bounded() {
    let mut src = String::from(
        "@group(0) @binding(0) var<storage, read_write> s: f32;\n\
         @compute @workgroup_size(1)\n\
         fn main() {\n    var a: f32 = 1.0;\n",
    );
    for _ in 0..600 {
        src.push_str("    a = a * 2.0 + 1.0;\n");
    }
    src.push_str("    s = a;\n}\n");
    let output = on_big_stack(move || run(&src, &Config::default()).unwrap());
    let (mut depth, mut max_depth) = (0i32, 0i32);
    for ch in output.source.chars() {
        match ch {
            '(' => {
                depth += 1;
                max_depth = max_depth.max(depth);
            }
            ')' => depth -= 1,
            _ => {}
        }
    }
    assert!(
        max_depth <= 200,
        "output nesting must stay near the substitution cap, got {max_depth}"
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

#[test]
fn e2e_const_array_with_forwarded_index_folds_to_element() {
    let src = r#"
            @group(0) @binding(0) var<storage, read_write> s: array<u32>;
            @compute @workgroup_size(1)
            fn main() {
                const kArray = array(10u, 20u, 30u, 40u);
                var q = 2u;
                s[0] = kArray[q];
            }
        "#;
    let output = run(src, &Config::default()).unwrap();
    assert!(
        output.source.contains("=30"),
        "the picked element must be stored directly: {}",
        output.source
    );
    assert!(
        !output.source.contains("40"),
        "the composite (its unpicked elements) must be gone: {}",
        output.source
    );
}

#[test]
fn e2e_preserve_symbols_function_keeps_definition_and_call_site() {
    let src = r#"
            fn palette(t: f32) -> f32 {
                return t * 2.0 + 1.0;
            }
            @fragment
            fn fs_main() -> @location(0) vec4f {
                let v = palette(0.25);
                return vec4f(v);
            }
        "#;
    let config = Config {
        profile: config::Profile::Max,
        preserve_symbols: vec!["palette".to_string()],
        ..Default::default()
    };
    let output = run(src, &config).unwrap();
    assert!(
        output.source.matches("palette(").count() >= 2,
        "preserved function must survive as declaration + intact call: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

// MARK: Struct name collisions

#[test]
fn e2e_struct_name_does_not_collide_with_function_params() {
    let src = r#"
            struct Data { value: f32, extra: f32 }
            @group(0) @binding(0) var<uniform> d: Data;
            fn helper(a: f32, b: f32, c: f32) -> Data {
                var result: Data;
                result.value = a + b + c + d.value;
                result.extra = a * d.extra;
                return result;
            }
            @fragment fn main() -> @location(0) vec4f {
                let r = helper(1.0, 2.0, 3.0);
                return vec4f(r.value, r.extra, 0.0, 1.0);
            }
        "#;
    let config = Config {
        profile: config::Profile::Max,
        mangle: Some(true),
        ..Default::default()
    };
    let output = run(src, &config).unwrap();
    let gen_report = output
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit")
        .expect("generator_emit pass must exist");
    assert!(
        !gen_report.rolled_back,
        "generator should not roll back; struct names must not collide \
             with function parameter names: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

#[test]
fn e2e_struct_name_does_not_collide_with_local_variables() {
    let src = r#"
            struct Result { x: f32, y: f32 }
            @group(0) @binding(0) var<uniform> input: Result;
            fn compute(val: f32) -> Result {
                var a: f32 = val;
                var b: f32 = val * 2.0;
                var c: f32 = a + b;
                var out: Result;
                out.x = c + input.x;
                out.y = a * input.y;
                return out;
            }
            @fragment fn main() -> @location(0) vec4f {
                let r = compute(1.0);
                return vec4f(r.x, r.y, 0.0, 1.0);
            }
        "#;
    let config = Config {
        profile: config::Profile::Max,
        mangle: Some(true),
        ..Default::default()
    };
    let output = run(src, &config).unwrap();
    let gen_report = output
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit")
        .expect("generator_emit pass must exist");
    assert!(
        !gen_report.rolled_back,
        "generator should not roll back; struct names must not collide \
             with local variable names: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

// MARK: Preamble

#[test]
fn preamble_declarations_excluded_from_output() {
    let preamble = "\
            struct Inputs { time: f32, size: vec2f, }\n\
            @group(0) @binding(0) var<uniform> inputs: Inputs;\
        ";
    let source = "\
            @fragment fn main() -> @location(0) vec4f {\
                return vec4f(inputs.time, inputs.size, 1.0);\
            }\
        ";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let output = run(source, &config).unwrap();
    assert!(
        !output.source.contains("Inputs"),
        "preamble struct should not appear in output: {}",
        output.source
    );
    assert!(
        output.source.contains("main"),
        "entry point must still appear in output: {}",
        output.source
    );
    let (emit_dirs, emit_body) = split_directives(&output.source);
    let (pre_dirs, pre_body) = split_directives(preamble);
    let combined = join_with_newline(&[emit_dirs, pre_dirs, pre_body, emit_body]);
    io::validate_wgsl_text(&combined).expect("output + preamble must be valid WGSL");
}

#[test]
fn preamble_missing_the_bodys_enable_names_the_directive() {
    let config = Config {
        preamble: Some("const K: u32 = 1u;".to_string()),
        ..Default::default()
    };
    let source = "enable f16;\n@group(0) @binding(0) var<storage, read_write> o: f16;\n\
                  @compute @workgroup_size(1) fn main() { o = f16(K) + 1h; }";
    let err = match run(source, &config) {
        Err(e) => e.to_string(),
        Ok(out) => panic!("accepted: {}", out.source),
    };
    assert!(err.contains("the preamble lacks `enable f16;`"), "{err}");
}

#[test]
fn preamble_names_preserved_from_renaming() {
    let preamble = "\
            struct Inputs { time: f32, size: vec2f, }\n\
            @group(0) @binding(0) var<uniform> inputs: Inputs;\
        ";
    let source = "\
            @fragment fn main() -> @location(0) vec4f {\
                return vec4f(inputs.time, inputs.size, 1.0);\
            }\
        ";
    let config = Config {
        preamble: Some(preamble.to_string()),
        mangle: Some(true),
        ..Default::default()
    };
    let output = run(source, &config).unwrap();
    assert!(
        output.source.contains("time"),
        "preamble member 'time' must survive mangling: {}",
        output.source
    );
    assert!(
        output.source.contains("size"),
        "preamble member 'size' must survive mangling: {}",
        output.source
    );
}

#[test]
fn empty_preamble_treated_as_none() {
    let source = TRIVIAL_SHADER;
    let config_empty = Config {
        preamble: Some(String::new()),
        ..Default::default()
    };
    let config_none = Config::default();
    let out_empty = run(source, &config_empty).unwrap();
    let out_none = run(source, &config_none).unwrap();
    assert_eq!(
        out_empty.source, out_none.source,
        "empty preamble should produce same output as no preamble"
    );
}

#[test]
fn preamble_report_input_bytes_excludes_preamble() {
    let preamble = "struct Inputs { time: f32, }";
    let source = "@fragment fn main() -> @location(0) vec4f { return vec4f(1.0); }";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let output = run(source, &config).unwrap();
    assert_eq!(
        output.report.input_bytes,
        source.len(),
        "input_bytes should reflect user source, not preamble"
    );
}

// MARK: Error diagnostics

#[test]
fn parse_error_contains_source_annotation() {
    let bad = "@vertex fn bad() -> vec4<f32> { return bad_func(); }";
    let config = Config::default();
    let err = match run(bad, &config) {
        Err(e) => e,
        Ok(_) => panic!("expected parse error"),
    };
    let msg = err.to_string();
    assert_eq!(err.kind(), "parse");
    assert!(
        msg.contains("bad_func"),
        "parse error should reference the problematic identifier: {msg}"
    );
    assert!(
        msg.contains("wgsl:"),
        "parse error should have source location: {msg}"
    );
}

#[test]
fn preamble_parse_error_uses_preamble_label() {
    let bad_preamble = "struct Bad { x: nonexistent_type }";
    let source =
        "@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0,0.0,0.0,1.0); }";
    let config = Config {
        preamble: Some(bad_preamble.to_string()),
        ..Default::default()
    };
    let err = match run(source, &config) {
        Err(e) => e,
        Ok(_) => panic!("expected preamble parse error"),
    };
    let msg = err.to_string();
    assert!(
        msg.contains("<preamble>"),
        "preamble parse error should identify <preamble> as the source: {msg}"
    );
}

#[test]
fn error_kind_and_message_accessors() {
    let bad = "fn oops { }";
    let config = Config::default();
    let err = match run(bad, &config) {
        Err(e) => e,
        Ok(_) => panic!("expected parse error"),
    };
    assert_eq!(err.kind(), "parse");
    assert!(!err.message().is_empty(), "error message must not be empty");
}

#[test]
fn atomic_compare_exchange_members_do_not_trigger_generator_rollback() {
    let src = r#"
            @group(0) @binding(0)
            var<storage, read_write> val: atomic<u32>;

            @compute @workgroup_size(1)
            fn main() {
                let result = atomicCompareExchangeWeak(&val, 0u, 1u);
                let old = result.old_value;
                let exchanged = result.exchanged;
                _ = old;
                _ = exchanged;
            }
        "#;

    let config = Config {
        profile: config::Profile::Max,
        mangle: Some(true),
        ..Default::default()
    };
    let output = run(src, &config).expect("run should succeed");

    let gen_report = output
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit")
        .expect("generator_emit pass must exist");
    assert!(
        !gen_report.rolled_back,
        "generator should not roll back for atomic compare-exchange member access: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must be valid WGSL");
}

#[test]
fn run_keeps_the_binding_array_enable_the_output_still_needs() {
    let body = |enable: &str| {
        format!(
            "{enable}\n\
             @group(0) @binding(0) var arr: binding_array<texture_2d<f32>>;\n\
             @fragment fn main() -> @location(0) vec4<f32> {{\n\
               return textureLoad(arr[0], vec2<i32>(0, 0), 0);\n\
             }}"
        )
    };
    let output =
        run(&body("enable wgpu_binding_array;"), &Config::default()).expect("run should succeed");
    assert!(
        output.source.contains("enable wgpu_binding_array;"),
        "an opted-in extension the output still uses must survive: {}",
        output.source
    );
    assert!(
        output.source.contains("binding_array<"),
        "the binding_array type itself must survive minification: {}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must re-parse");

    let implicit = run(&body(""), &Config::default()).expect("run should succeed");
    assert!(
        !implicit.source.contains("enable wgpu_binding_array;"),
        "a tint-facing source must not gain a naga-only directive: {}",
        implicit.source
    );
}

/// Only naga's error prose could tell this from a recoverable parse failure, so the run fails.
#[test]
fn a_directive_naga_cannot_parse_is_a_hard_error() {
    let src = "enable subgroups;\n@compute @workgroup_size(1) fn m() {}";
    let Err(err) = run(src, &Config::default()) else {
        panic!("naga declines `subgroups`");
    };
    assert!(matches!(err, Error::Parse(_)), "{err:?}");
}

/// A divisor the IR holds as a const-expression once the input's `let`s are gone is nagami's
/// refusal, not naga's: the input is valid WGSL (a `let` is no const-expression) that nothing
/// downstream can keep runtime.
#[test]
fn a_let_erased_zero_divisor_bails_out_in_nagamis_words() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\
        @compute @workgroup_size(1) fn m() { let a = 3u; let b = a + 0u; o[0] = o[1] / (b - 3u); }";
    let output = run(src, &Config::default()).expect("bailout returns Ok");
    let reason = output
        .report
        .bailout
        .as_deref()
        .expect("a bailout carries its reason");
    assert!(
        reason.starts_with("nagami cannot keep the input's `let`s runtime: "),
        "{reason}"
    );
}

#[test]
fn validation_bailout_sets_reason_and_ships_compacted() {
    let src = "@compute @workgroup_size(1) fn m() { var x = 1; let d = x / 0; }";
    let output = run(src, &Config::default()).expect("bailout returns Ok");
    assert_eq!(
        output.source, "@compute@workgroup_size(1)fn m(){var x=1;let d=x/0;}",
        "bailout must ship the lexically compacted source"
    );
    assert!(
        output.report.pass_reports.is_empty(),
        "the IR pipeline must not have run"
    );
    let reason = output
        .report
        .bailout
        .as_deref()
        .expect("bailout runs must carry the triggering naga error");
    assert!(
        reason.starts_with("naga rejects the input: "),
        "reason must name the stage that gave up: {reason}"
    );

    let ok = run(
        "@compute @workgroup_size(1) fn m() { var x = 1; let d = x / 2; }",
        &Config::default(),
    )
    .expect("valid shader minifies");
    assert!(ok.report.bailout.is_none());
}

#[test]
fn preamble_plus_validation_bailout_with_directives_hard_errors() {
    let src = "enable f16;\n@compute @workgroup_size(1) fn m() { var x = 1; let d = x / 0; }";
    let config = Config {
        preamble: Some("const K: f32 = 1.0;".to_string()),
        ..Default::default()
    };
    assert!(
        run(src, &config).is_err(),
        "directive-carrying validation bailout must not ship"
    );
}

// MARK: Pointer-parameter recovery

fn assert_ptr_param_recovered(src: &str, helper_name: &str) {
    let output = run(src, &Config::default()).expect("recovered run returns Ok");
    assert!(
        output.report.bailout.is_none(),
        "ptr-param shader must be specialized, not bailed out"
    );
    assert!(
        output
            .report
            .pass_reports
            .iter()
            .any(|p| p.pass_name == "specialize_ptr_params"),
        "recovery must be visible on the report"
    );
    assert!(
        !output.source.contains(helper_name),
        "full pipeline (incl. mangling) must have run, got: {}",
        output.source
    );
}

#[test]
fn ptr_workgroup_param_whole_var_root_is_recovered() {
    assert_ptr_param_recovered(
        "var<workgroup> sh: array<vec2f, 256>;\n\
         fn touch(a: ptr<workgroup, array<vec2f, 256>>, i: u32) { (*a)[i] = vec2f(1.0); }\n\
         @compute @workgroup_size(64) fn m(@builtin(local_invocation_id) lid: vec3u) {\n\
           touch(&sh, lid.x);\n\
           workgroupBarrier();\n\
         }",
        "touch",
    );
}

#[test]
fn requires_unrestricted_pointer_parameters_shader_is_recovered() {
    assert_ptr_param_recovered(
        "requires unrestricted_pointer_parameters;\n\
         var<workgroup> sh: array<f32, 8>;\n\
         fn touch(p: ptr<workgroup, array<f32, 8>>, i: u32) { (*p)[i] = 1.0; }\n\
         @compute @workgroup_size(8) fn m(@builtin(local_invocation_id) l: vec3u) { touch(&sh, l.x); }",
        "touch",
    );
}

#[test]
fn ptr_param_clone_keeps_the_original_name() {
    let src = "var<workgroup> a: array<f32, 8>;\n\
               var<workgroup> b: array<f32, 8>;\n\
               fn touch(p: ptr<workgroup, array<f32, 8>>, i: u32) { (*p)[i] = 1.0; }\n\
               @compute @workgroup_size(8) fn m(@builtin(local_invocation_id) l: vec3u) {\n\
                 touch(&a, l.x);\n\
                 touch(&a, l.y);\n\
                 touch(&b, l.x);\n\
                 touch(&b, l.y);\n\
               }";
    // Each clone is called twice: called once, it would be spliced away.
    let output = run(src, &Config::default()).expect("recovers");
    let functions = output.name_map.expect("recovered run has a map").functions;
    assert!(
        functions.contains_key("touch") && functions.keys().any(|k| k.starts_with("touch_sp")),
        "one clone keyed by the original name, one suffixed: {functions:?}"
    );

    let preserved = run(
        src,
        &Config {
            preserve_symbols: vec!["touch".to_string()],
            ..Default::default()
        },
    )
    .expect("recovers");
    assert!(
        preserved.source.contains("fn touch("),
        "preserved helper must survive by name: {}",
        preserved.source
    );
    assert_eq!(preserved.name_map.expect("map").functions["touch"], "touch");
}

#[test]
fn type_names_are_assigned_by_use_count() {
    let globals: String = (0..30)
        .map(|i| format!("var<private> g{i}: vec4f;\n"))
        .collect();
    let sum: String = (0..30).map(|i| format!("acc += g{i};\n")).collect();
    let src = format!(
        "struct S {{ x: f32 }}\n@group(0) @binding(0) var<uniform> s: S;\n{globals}\
         @fragment fn m(@location(0) k: f32) -> @location(0) vec4f {{\n\
         var acc = vec4f(k);\n{sum}return acc + vec4f(s.x);\n}}"
    );
    let output = run(&src, &Config::default()).expect("runs");
    let alias = output
        .source
        .split("alias ")
        .nth(1)
        .and_then(|rest| rest.split('=').next())
        .expect("an alias for vec4f is minted");
    let strukt = output
        .source
        .split("struct ")
        .nth(1)
        .and_then(|rest| rest.split('{').next())
        .expect("the struct survives");
    let position = |name: &str| {
        let mut counter = 0;
        std::iter::repeat_with(|| crate::name_gen::next_name(&mut counter))
            .position(|n| n == name)
            .expect("a minted name")
    };
    assert!(
        position(alias) < position(strukt),
        "the alias ({alias}) must take the earlier letter over the struct ({strukt}): {}",
        output.source
    );
    let again = run(&output.source, &Config::default()).expect("re-runs");
    assert_eq!(
        again.source, output.source,
        "the output re-minifies to itself"
    );
}

/// The splice puts each const composite under its pick chain, past naga's front-end fold.
#[test]
fn composite_element_chains_fold_after_splicing() {
    let src = "struct P { a: vec2u, b: u32 }\n\
               @group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
               @group(0) @binding(1) var<storage, read_write> f: array<f32>;\n\
               fn zeros(a: array<array<u32, 4>, 3>) -> u32 { return a[2][3]; }\n\
               fn member(a: array<P, 2>) -> u32 { return a[1].a.y; }\n\
               fn column(a: array<mat2x2f, 2>) -> f32 { return a[1][1].x; }\n\
               fn dynamic(a: array<u32, 2>, i: u32) -> u32 { return a[i]; }\n\
               @compute @workgroup_size(1) fn m(@builtin(global_invocation_id) id: vec3u) {\n\
                 o[0] = zeros(array<array<u32, 4>, 3>());\n\
                 o[1] = member(array(P(vec2u(1u, 2u), 3u), P(vec2u(4u, 5u), 6u)));\n\
                 f[0] = column(array(mat2x2f(0.0, 1.0, 2.0, 3.0), mat2x2f(4.0, 5.0, 6.0, 7.0)));\n\
                 o[2] = dynamic(array(7u, 8u), id.x);\n\
               }";
    let output = run(src, &Config::default()).expect("runs");
    assert!(output.report.bailout.is_none());
    for expected in ["[0]=0;", "[1]=5;", "[0]=6;"] {
        assert!(
            output.source.contains(expected),
            "{expected}: {}",
            output.source
        );
    }
    assert!(
        output.source.contains("array(7,8)[") || output.source.contains("array<u32,2>(7,8)["),
        "a runtime index keeps its access: {}",
        output.source
    );
}

#[test]
fn negated_guard_condition_spells_a_call_bare() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
               @compute @workgroup_size(1) fn m(@builtin(global_invocation_id) id: vec3u) {\n\
                 if (any(id.xy >= vec2u(4u))) { return; }\n\
                 o[id.x] = 1u;\n\
               }";
    let output = run(src, &Config::default()).expect("runs");
    assert!(
        output.source.contains("if !any(") && !output.source.contains("!("),
        "{}",
        output.source
    );
}

#[test]
fn void_helper_with_a_tail_if_is_spliced() {
    let src = "var<private> acc: u32;\n\
               fn bump(c: bool) { if (c) { acc = acc + 1u; } }\n\
               @compute @workgroup_size(1) fn m(@builtin(global_invocation_id) id: vec3u) { bump(id.x > 4u); }";
    let output = run(src, &Config::default()).expect("runs");
    assert!(output.report.bailout.is_none());
    assert_eq!(output.source.matches("fn ").count(), 1, "{}", output.source);
}

#[test]
fn guarded_single_call_helper_is_merged_and_spliced() {
    let src = "fn safe_sqrt(x: f32) -> f32 { if (x < 0.0) { return 0.0; } return sqrt(x); }\n\
               @fragment fn m(@location(0) x: f32) -> @location(0) vec4f { return vec4f(safe_sqrt(x)); }";
    let output = run(src, &Config::default()).expect("runs");
    assert!(output.report.bailout.is_none());
    assert_eq!(output.source.matches("fn ").count(), 1, "{}", output.source);
    assert!(output.source.contains("select("), "{}", output.source);
}

#[test]
fn ptr_param_element_chain_root_runs_the_full_pipeline() {
    // Two call sites: called once, the helper would be spliced and the parameter dissolved.
    let src = "var<workgroup> a: array<f32, 64>;\n\
               fn setf(p: ptr<workgroup, f32>) { *p = 1.0; }\n\
               @compute @workgroup_size(64) fn m(@builtin(local_invocation_id) lid: vec3u) {\n\
                 setf(&a[lid.x]);\n\
                 setf(&a[lid.y]);\n\
               }";
    let output = run(src, &Config::default()).expect("runs");
    assert!(
        output.report.bailout.is_none(),
        "{:?}",
        output.report.bailout
    );
    assert!(
        !output.source.contains("setf") && output.source.contains("ptr<workgroup,f32>"),
        "mangled helper keeps its pointer parameter: {}",
        output.source
    );
    assert!(
        output.source.contains("(&") && output.source.contains("*"),
        "call passes the element address, the callee derefs: {}",
        output.source
    );
    assert!(output.name_map.is_some());
}

#[test]
fn library_module_pointer_helper_runs_the_full_pipeline() {
    let src = "const N: u32 = 8u;\n\
               fn cmul(a: vec2f, b: vec2f) -> vec2f {\n\
                 return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);\n\
               }\n\
               fn stage(a: ptr<workgroup, array<vec2f, 256>>, b: ptr<workgroup, array<vec2f, 256>>, lid: u32) {\n\
                 for (var s: u32 = 0u; s < N; s = s + 1u) {\n\
                   let half = 1u << s;\n\
                   if (lid < 128u) {\n\
                     let i0 = ((lid >> s) << (s + 1u)) + (lid & (half - 1u));\n\
                     let i1 = i0 + half;\n\
                     let w = vec2f(cos(f32(i0)), sin(f32(i0)));\n\
                     let a0 = (*a)[i0];\n\
                     let a1 = cmul(w, (*a)[i1]);\n\
                     (*a)[i0] = a0 + a1;\n\
                     (*a)[i1] = a0 - a1;\n\
                     (*b)[i0] = (*b)[i0] + cmul(w, (*b)[i1]);\n\
                   }\n\
                   workgroupBarrier();\n\
                 }\n\
               }";
    let output = run(src, &Config::default()).expect("runs");
    assert!(
        output.report.bailout.is_none(),
        "{:?}",
        output.report.bailout
    );
    assert!(
        output.source.contains("ptr<workgroup,") && output.source.contains("(*"),
        "pointer parameters and their explicit derefs survive: {}",
        output.source
    );
    assert!(
        !output.source.contains("stage("),
        "mangled: {}",
        output.source
    );
    assert!(
        output.report.pass_reports.iter().all(|p| !p.rolled_back),
        "every pass must handle the pointer-parameter shape"
    );
    let again = run(&output.source, &Config::default()).expect("re-runs");
    assert!(again.report.bailout.is_none());
    assert!(again.source.len() <= output.source.len());
}

#[test]
fn storage_pointer_parameter_keeps_its_access_mode_and_array_length() {
    // Two call sites: called once, the helper would be spliced away.
    let src = "struct Buf { data: array<f32> }\n\
               @group(0) @binding(0) var<storage, read_write> buf: Buf;\n\
               fn bump(p: ptr<storage, array<f32>, read_write>, i: u32) {\n\
                 if (i < arrayLength(p)) { (*p)[i] += 1.0; }\n\
               }\n\
               @compute @workgroup_size(1) fn m(@builtin(global_invocation_id) g: vec3u) {\n\
                 bump(&buf.data, g.x);\n\
                 bump(&buf.data, g.y);\n\
               }";
    let output = run(src, &Config::default()).expect("runs");
    assert!(
        output.report.bailout.is_none(),
        "{:?}",
        output.report.bailout
    );
    assert!(
        output.source.contains(",read_write>"),
        "a writable storage pointer spells its access mode: {}",
        output.source
    );
    assert!(
        output.source.contains("arrayLength(") && !output.source.contains("arrayLength(&"),
        "a pointer parameter is already the pointer operand: {}",
        output.source
    );
}

#[test]
fn line_comments_end_at_every_wgsl_line_break() {
    for brk in [
        '\u{000B}', '\u{000C}', '\r', '\u{0085}', '\u{2028}', '\u{2029}',
    ] {
        let src = format!("// note{brk}live();\n");
        let stripped = strip_wgsl_comments(&src);
        assert!(
            stripped.contains("live();"),
            "statement after {brk:?}-terminated comment was blanked: {stripped:?}"
        );
    }
}

#[test]
fn compact_keeps_space_before_non_ascii_identifier() {
    let compacted = compact_wgsl_text("let \u{2118} = subgroupAdd(1.0);");
    assert!(
        compacted.starts_with("let \u{2118}"),
        "non-ASCII identifier fused with the keyword: {compacted}"
    );
}

#[test]
fn a_directive_naga_cannot_parse_in_the_preamble_is_a_hard_error() {
    let config = Config {
        preamble: Some(
            "enable chromium_experimental_subgroup_matrix;\n\
             @group(0) @binding(0) var<storage, read_write> buf: array<i32>;"
                .to_string(),
        ),
        ..Config::default()
    };
    let body = "@compute @workgroup_size(64) fn m() { \
                subgroupMatrixStore(&buf, 0, subgroup_matrix_left<i8, 8, 8>(), false, 64); }";
    let Err(err) = run(body, &config) else {
        panic!("naga declines the preamble's directive");
    };
    assert!(matches!(err, Error::Parse(_)), "{err:?}");
}

#[test]
fn int16_fallback_keeps_enable_and_compacted_text_validates() {
    let src = "enable wgpu_int16;\n\
                   @group(0) @binding(0) var<storage, read_write> o: u32;\n\
                   @compute @workgroup_size(1) fn m() {\n  var x: i16;\n  o = u32(x);\n}\n";
    let compacted = compact_wgsl_text(src);
    assert!(
        io::validate_wgsl_text(&compacted).is_ok(),
        "compacted int16 text must re-validate: {compacted}"
    );
    let out = run(src, &Config::default()).expect("int16 module should minify via fallback");
    assert!(
        out.source.contains("enable wgpu_int16;"),
        "load-bearing enable stripped: {}",
        out.source
    );
    assert!(
        io::validate_wgsl_text(&out.source).is_ok(),
        "shipped int16 output must be naga-valid: {}",
        out.source
    );
}

#[test]
fn output_never_exceeds_input_without_beautify() {
    let src = "@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{\
            let m=mat2x2f(cos(p.x),sin(p.x),-sin(p.x),cos(p.x));return vec4f(m[0],m[1]);}";
    let output = run(src, &Config::default()).expect("run succeeds");
    assert!(
        output.source.len() <= src.len(),
        "output must never exceed the input: {} > {}",
        output.source.len(),
        src.len()
    );
    let pretty = run(
        src,
        &Config {
            beautify: true,
            ..Default::default()
        },
    )
    .expect("beautify run succeeds");
    assert!(
        pretty.source.len() > src.len(),
        "beautify must not be clamped by the size guard"
    );
}

#[test]
fn run_auto_enables_f16_when_used() {
    let src = r#"
            fn id(x: f16) -> f16 { return x; }
        "#;
    let output = run(src, &Config::default()).expect("run should succeed with auto f16 enable");
    assert!(
        !output.source.is_empty(),
        "output should be emitted after auto f16 enable"
    );
}

#[test]
fn preprocess_preserves_wgpu_directive_with_cr_only_endings() {
    let src =
        "enable wgpu_binding_array;\r@fragment fn m() -> @location(0) vec4f { return vec4f(0); }";
    let out = preprocess_source_for_naga(src);
    assert!(
        out.contains("enable wgpu_binding_array;"),
        "implemented wgpu_* directive must be preserved: {out:?}"
    );
    assert!(
        !out.contains('\r'),
        "lone CR must be normalised to LF: {out:?}"
    );
}

#[test]
fn preprocess_does_not_inject_for_identifier_only() {
    let src = "var myf16_var: i32 = 0;\n";
    let out = preprocess_source_for_naga(src);
    assert!(
        !out.contains("enable f16;"),
        "must not inject enable when `f16` appears only in identifiers: {out}"
    );
}

#[test]
fn preprocess_injects_for_real_f16_use() {
    let src = "fn f() -> f16 { return 0h; }\n";
    let out = preprocess_source_for_naga(src);
    assert!(
        out.starts_with("enable f16;\n"),
        "must inject enable directive for real f16 use: {out}"
    );
}

#[test]
fn preprocess_blanks_requires_unrestricted_pointer_parameters() {
    let src = "requires unrestricted_pointer_parameters;\nfn f() {}\n";
    let out = preprocess_source_for_naga(src);
    assert_eq!(out.len(), src.len());
    assert!(!out.contains("requires"), "{out:?}");

    let src = "// requires unrestricted_pointer_parameters;\n\
               requires pointer_composite_access, unrestricted_pointer_parameters;\n";
    let out = preprocess_source_for_naga(src);
    assert_eq!(out.len(), src.len());
    assert!(out.contains("requires pointer_composite_access"), "{out:?}");
    assert_eq!(
        out.matches("unrestricted_pointer_parameters").count(),
        1,
        "only the comment's copy survives: {out:?}"
    );

    let src =
        "requires\n  unrestricted_pointer_parameters,\n  pointer_composite_access;\nfn f() {}\n";
    let out = preprocess_source_for_naga(src);
    assert_eq!(out.len(), src.len());
    assert_eq!(out.lines().count(), src.lines().count(), "{out:?}");
    assert!(out.contains("pointer_composite_access;"), "{out:?}");
}

#[test]
fn preprocess_blanks_a_requires_naga_does_not_implement() {
    let src = "requires uniform_buffer_standard_layout, pointer_composite_access;\n\
               @compute @workgroup_size(1) fn main() {}\n";
    let out = preprocess_source_for_naga(src);
    assert_eq!(out.len(), src.len());
    assert!(
        !out.contains("uniform_buffer_standard_layout")
            && out.contains("pointer_composite_access;"),
        "{out:?}"
    );
    let run = crate::run(src, &Config::default()).expect("run failed");
    assert!(run.report.bailout.is_none(), "{:?}", run.report.bailout);
}

#[test]
fn directives_not_in_compares_enable_names() {
    let owned = "enable f16, clip_distances;\nrequires pointer_composite_access;";
    assert_eq!(
        directives_not_in("enable f16;\nenable clip_distances;", owned),
        ""
    );
    assert_eq!(
        directives_not_in("enable f16,dual_source_blending;", owned),
        "enable dual_source_blending;\n"
    );
    assert_eq!(
        directives_not_in("requires pointer_composite_access;", owned),
        ""
    );
    assert_eq!(
        directives_not_in("diagnostic(off, derivative_uniformity);", owned),
        "diagnostic(off, derivative_uniformity);\n"
    );
}

#[test]
fn preprocess_does_not_duplicate_enable_f16_with_extra_whitespace() {
    let src = "enable  f16;\nfn f() -> f16 { return 0h; }\n";
    let out = preprocess_source_for_naga(src);
    assert_eq!(
        out.matches("enable").count(),
        1,
        "must not inject a second `enable` directive when the source already enables f16: {out}"
    );
    assert!(
        !out.contains("enable f16;\nenable  f16;"),
        "must not inject a second enable f16 directive: {out}"
    );
}

#[test]
fn preamble_with_enable_f16_shader() {
    let preamble = "\
            enable f16;\n\
            @group(0) @binding(0) var<uniform> bias: f16;\
        ";
    let source = "\
            @group(0) @binding(1) var<storage, read_write> sink: f16;\n\
            @compute @workgroup_size(1) fn main() {\n\
                var h: f16 = 1.0h;\n\
                h = h + bias;\n\
                sink = h;\n\
            }\
        ";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let output = run(source, &config)
        .expect("enable f16; in preamble + f16 source must minify in compact mode");
    assert!(
        !output.source.contains("enable f16;"),
        "output body must not carry the directive when the preamble supplies it: {}",
        output.source
    );
    let shipped = format!("{preamble}\n{}", output.source);
    io::validate_wgsl_text(&shipped)
        .expect("the shipped [preamble, output] concatenation must be valid WGSL");
}

#[test]
fn preamble_missing_directive_errors_not_silent_ship() {
    let preamble = "\
            @group(0) @binding(0) var<uniform> bias: f32;\
        ";
    // The storage write keeps the f16 use alive through DCE.
    let source = "\
            @group(0) @binding(1) var<storage, read_write> sink: f16;\n\
            @compute @workgroup_size(1) fn main() {\n\
                sink = 1.0h;\n\
            }\
        ";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let msg = match run(source, &config) {
        Err(e) => e.to_string(),
        Ok(_) => panic!(
            "f16 source with a preamble lacking `enable f16;` must error, \
                 not silently ship invalid WGSL"
        ),
    };
    assert!(
        msg.contains("f16"),
        "the error should name the missing f16 extension: {msg}"
    );
}

#[test]
fn preamble_declares_f16_in_comma_separated_enable_list() {
    let preamble = "\
            enable f16, clip_distances;\n\
            @group(0) @binding(0) var<uniform> bias: f16;\
        ";
    let source = "\
            @group(0) @binding(1) var<storage, read_write> sink: f16;\n\
            @compute @workgroup_size(1) fn main() {\n\
                sink = 1.0h + bias;\n\
            }\
        ";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let output = run(source, &config)
        .expect("f16 declared in a comma-separated enable list must minify, not error");
    assert!(
        !output.source.contains("enable f16;"),
        "the preamble owns the directive; the body must not carry it: {}",
        output.source
    );
    let shipped = format!("{preamble}\n{}", output.source);
    io::validate_wgsl_text(&shipped)
        .expect("the shipped [preamble, output] concatenation must be valid WGSL");
}

#[test]
fn an_opted_in_binding_array_needs_the_enable_in_the_preamble() {
    let source = "\
            enable wgpu_binding_array;\n\
            @group(0) @binding(0) var tex: binding_array<texture_2d<f32>>;\n\
            @fragment fn m() -> @location(0) vec4f {\n\
                return textureLoad(tex[0], vec2i(0), 0) * SCALE;\n\
            }";
    let err = run(
        source,
        &Config {
            preamble: Some("const SCALE: f32 = 2.0;".to_string()),
            ..Default::default()
        },
    )
    .err()
    .expect("a preamble without the extension cannot carry this body");
    assert!(
        err.to_string().contains("wgpu_binding_array"),
        "the error must name the missing directive: {err}"
    );

    let ok = run(
        source,
        &Config {
            preamble: Some("enable wgpu_binding_array;\nconst SCALE: f32 = 2.0;".to_string()),
            ..Default::default()
        },
    )
    .expect("a preamble that declares it minifies");
    assert!(
        !ok.source.contains("enable wgpu_binding_array;"),
        "the preamble owns the directive: {}",
        ok.source
    );
}

#[test]
fn binding_array_minifies_under_preamble_without_naga_only_enable() {
    let preamble = "const SCALE: f32 = 2.0;";
    let source = "\
            @group(0) @binding(0) var tex: binding_array<texture_2d<f32>, 4>;\n\
            @fragment fn m() -> @location(0) vec4f {\n\
                return textureLoad(tex[0], vec2i(0), 0) * SCALE;\n\
            }";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let output = run(source, &config)
        .expect("binding_array + preamble must minify, not hard-error on the self-check");
    assert!(
        !output.source.contains("enable wgpu_binding_array;"),
        "shipped body must not carry the naga-only enable: {}",
        output.source
    );
    assert!(
        output.source.contains("binding_array<"),
        "the binding_array type must survive: {}",
        output.source
    );
    // naga needs the enable, so prepend it for the round-trip.
    let shipped = format!("enable wgpu_binding_array;\n{preamble}\n{}", output.source);
    io::validate_wgsl_text(&shipped).expect("[preamble, body] must round-trip through naga");
}

// MARK: Splat elision

fn minify_and_validate(src: &str) -> String {
    let config = Config {
        profile: config::Profile::Max,
        mangle: Some(true),
        ..Default::default()
    };
    let output = run(src, &config).unwrap();
    io::validate_wgsl_text(&output.source)
        .unwrap_or_else(|e| panic!("output is invalid WGSL: {e}\n{}", output.source));
    output.source
}

#[test]
fn run_never_ships_invalid_wgsl_when_fallback_is_also_invalid() {
    let inputs = [
        // naga keeps `f32(<f64 literal>)` unfolded and rejects it on re-parse.
        "@group(0) @binding(0) var<storage, read_write> s: f32;\n\
             @compute @workgroup_size(1) fn m() { let a: f64 = 0.5lf; s = f32(a); }",
        // An f16 cast whose `enable f16;` naga's backend drops.
        "enable f16;\n\
             @fragment fn m() -> @location(0) vec4f { let h: f16 = 1.0h; return vec4f(f32(h)); }",
    ];
    for src in inputs {
        if let Ok(output) = run(src, &Config::default()) {
            io::validate_wgsl_text(&output.source).unwrap_or_else(|e| {
                panic!(
                    "run() shipped invalid WGSL (it should have errored): {e}\n{}",
                    output.source
                )
            });
        }
    }
}

#[test]
fn folds_f64_literal_narrowing_cast_to_valid_literal() {
    for (decl, stmt) in [
        ("var<storage, read_write> s: f32;", "s = f32(a);"),
        ("var<storage, read_write> s: i32;", "s = i32(a);"),
        ("var<storage, read_write> s: u32;", "s = u32(a);"),
    ] {
        let src = format!(
            "@group(0) @binding(0) {decl}\n\
                 @compute @workgroup_size(1) fn m() {{ let a: f64 = 2.5lf; {stmt} }}"
        );
        let output = run(&src, &Config::default())
            .unwrap_or_else(|e| panic!("f64 narrowing cast must minify, got error: {e}"));
        io::validate_wgsl_text(&output.source)
            .unwrap_or_else(|e| panic!("output is invalid WGSL: {e}\n{}", output.source));
        assert!(
            !output.source.contains("lf)"),
            "f64 cast literal should be folded, not emitted as a cast: {}",
            output.source
        );
    }
}

#[test]
fn folds_f64_vector_narrowing_cast_to_valid_constructor() {
    for (store_ty, decl_a, cast) in [
        ("vec2<f32>", "vec2<f64>(0.5lf, 1.5lf)", "vec2<f32>(a)"),
        (
            "vec3<f32>",
            "vec3<f64>(0.5lf, 1.5lf, 2.5lf)",
            "vec3<f32>(a)",
        ),
        ("vec2<i32>", "vec2<f64>(2.5lf, 3.5lf)", "vec2<i32>(a)"),
    ] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: {store_ty};\n\
                 @compute @workgroup_size(1) fn m() {{ let a = {decl_a}; o = {cast}; }}"
        );
        let output = run(&src, &Config::default()).unwrap_or_else(|e| {
            panic!("f64 vector narrowing cast must minify, got error: {e}\nsrc:{src}")
        });
        io::validate_wgsl_text(&output.source)
            .unwrap_or_else(|e| panic!("output is invalid WGSL: {e}\n{}", output.source));
        assert!(
            !output.source.contains("lf)"),
            "f64 vector cast should be folded, not emitted: {}",
            output.source
        );
    }
}

#[test]
fn folds_int64_narrowing_cast_to_valid_literal() {
    let cases = [
        ("let a: u64 = 107lu;", "o = u32(a);", "107"),
        ("let a: u64 = 4294967296lu;", "o = u32(a);", "0"), // 2^32 wraps to 0
        ("let a: i64 = -1li;", "o = u32(a);", "4294967295"), // wrap, not clamp
        (
            "let a = vec2<u64>(107lu, 4294967296lu);",
            "o = vec2<u32>(a);",
            "vec2u(107,0)",
        ),
    ];
    for (decl, cast, expect) in cases {
        let store_ty = if cast.contains("vec2") {
            "vec2<u32>"
        } else {
            "u32"
        };
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: {store_ty};\n\
                 @compute @workgroup_size(1) fn m() {{ {decl} {cast} }}"
        );
        let output = run(&src, &Config::default()).unwrap_or_else(|e| {
            panic!("int64 narrowing cast must minify, got error: {e}\nsrc:{src}")
        });
        io::validate_wgsl_text(&output.source)
            .unwrap_or_else(|e| panic!("output is invalid WGSL: {e}\n{}", output.source));
        assert!(
            !output.source.contains("lu)") && !output.source.contains("li)"),
            "int64 cast should be folded, not emitted: {}",
            output.source
        );
        assert!(
            output.source.contains(expect),
            "expected wrapped value {expect:?} in output: {}",
            output.source
        );
    }
}

#[test]
fn splat_elision_add_vec3f() {
    let src = r#"
            @fragment fn main() -> @location(0) vec4f {
                var c = vec3f(0.5, 0.6, 0.7);
                c = vec3f(1.0) + c;
                return vec4f(c, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        !out.contains("vec3f(1)") && !out.contains("vec3<f32>(1"),
        "splat should be elided in addition: {out}"
    );
}

#[test]
fn splat_elision_subtract_vec2f() {
    let src = r#"
            @fragment fn main() -> @location(0) vec4f {
                var uv = vec2f(0.3, 0.7);
                uv = uv - vec2f(0.5);
                return vec4f(uv, 0.0, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        !out.contains("vec2f(.5)") && !out.contains("vec2<f32>(.5"),
        "splat should be elided in subtraction: {out}"
    );
}

#[test]
fn splat_elision_multiply_vec4f() {
    let src = r#"
            @fragment fn main() -> @location(0) vec4f {
                var c = vec4f(0.1, 0.2, 0.3, 0.4);
                c = vec4f(2.0) * c;
                return c;
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        !out.contains("vec4f(2") && !out.contains("vec4<f32>(2"),
        "splat should be elided in multiplication: {out}"
    );
}

#[test]
fn splat_elision_divide_by_splat() {
    let src = r#"
            fn helper(v: vec3f) -> vec3f {
                return v / vec3f(dot(v, v));
            }
            @fragment fn main() -> @location(0) vec4f {
                return vec4f(helper(vec3f(1.0, 2.0, 3.0)), 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        !out.contains("vec3f(dot") && !out.contains("vec3<f32>(dot"),
        "splat wrapping dot() should be elided in division: {out}"
    );
}

#[test]
fn splat_elision_compound_assign() {
    let src = r#"
            @fragment fn main() -> @location(0) vec4f {
                var uv = vec2f(1.0, 1.0);
                uv -= vec2f(0.5);
                return vec4f(uv, 0.0, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        !out.contains("vec2f(.5)") && !out.contains("vec2<f32>(.5"),
        "splat should be elided in compound assignment: {out}"
    );
}

#[test]
fn splat_elision_no_double_elide() {
    let src = r#"
            @fragment fn main() -> @location(0) vec4f {
                let a = 1.0;
                let b = 2.0;
                let c = vec3f(a) + vec3f(b);
                return vec4f(c, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(!out.is_empty());
}

#[test]
fn splat_elision_skipped_when_other_is_scalar() {
    let src = r#"
            struct S { b: f32 }
            @group(0) @binding(0) var<uniform> u: S;
            @vertex fn main() -> @builtin(position) vec4f {
                return vec4f(1.0) * u.b;
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        out.contains("vec4"),
        "splat must not be elided when other operand is scalar: {out}"
    );
}

#[test]
fn splat_elision_skipped_when_other_is_scalar_rhs() {
    let src = r#"
            struct S { b: f32 }
            @group(0) @binding(0) var<uniform> u: S;
            @vertex fn main() -> @builtin(position) vec4f {
                return u.b * vec4f(1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        out.contains("vec4"),
        "splat must not be elided when other operand is scalar (RHS): {out}"
    );
}

#[test]
fn splat_elision_non_arithmetic_unchanged() {
    let src = r#"
            @fragment fn main() -> @location(0) vec4f {
                let v = vec3f(1.0, 2.0, 3.0);
                let mask = v > vec3f(1.5);
                return select(vec4f(0), vec4f(1), mask.x);
            }
        "#;
    minify_and_validate(src);
}

// MARK: Last-store inlining

#[test]
fn last_store_inlined_when_earlier_loads_keep_var_alive() {
    let src = r#"
            fn helper(v: vec3<f32>) -> vec3<f32> { return v; }
            @fragment fn main() -> @location(0) vec4f {
                var m = vec3f(0.0);
                let pre = m;           // load before store - keeps m alive
                m = helper(pre);       // store complex expr
                let post = m;          // load after store - should be inlined
                return vec4f(post, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(!out.is_empty(), "output should not be empty");
}

#[test]
fn last_store_not_inlined_when_escaped() {
    let src = r#"
            fn consume(p: ptr<function, vec3f>) -> vec3f { return *p; }
            @fragment fn main() -> @location(0) vec4f {
                var m = vec3f(0.0);
                let pre = m;
                m = pre + vec3f(1.0);
                let post = consume(&m);
                return vec4f(post, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(!out.is_empty(), "output should not be empty");
}

#[test]
fn last_store_not_inlined_with_partial_stores() {
    let src = r#"
            @fragment fn main() -> @location(0) vec4f {
                var v = vec3f(1.0, 2.0, 3.0);
                let pre = v;
                v = pre + vec3f(1.0);
                v.x = 0.0;             // partial store - depends on full v
                let post = v;
                return vec4f(post, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(!out.is_empty(), "output should not be empty");
}

#[test]
fn last_store_preserves_other_stores_to_same_var() {
    let src = r#"
            fn heavy(a: vec3f, b: vec3f) -> vec3f { return a + b; }
            struct U { v: f32 }
            @group(0) @binding(0) var<uniform> u: U;
            @fragment fn main() -> @location(0) vec4f {
                var m = vec3f(0.0);
                let ray = vec3f(1.0, 2.0, 3.0);
                if u.v >= 0.0 {
                    m = heavy(ray, vec3f(0.5));
                }
                m = 0.5 * log(1.0 + m);
                return vec4f(m, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        out.contains("if"),
        "conditional branch must be preserved (store to m is live): {out}"
    );
}

#[test]
fn last_store_init_preserved_when_loop_reads_var() {
    let src = r#"
            fn transform(v: vec3f) -> vec3f { return abs(v) - vec3f(0.7); }
            @fragment fn main() -> @location(0) vec4f {
                var p = vec3f(1.0, 2.0, 3.0);
                let ip = p;  // seeded load from init Store, gets forwarded
                for (var i = 0u; i < 4u; i++) {
                    p = transform(p);  // loop body reads p (needs init on 1st iter)
                }
                return vec4f(p + ip, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        out.contains("abs"),
        "loop body with transform must be preserved: {out}"
    );
}

#[test]
fn last_store_in_loop_not_removed() {
    let src = r#"
            fn complexSquare(a: vec2f) -> vec2f {
                return vec2f(a.x * a.x - a.y * a.y, 2.0 * a.x * a.y);
            }
            @fragment fn main() -> @location(0) vec4f {
                var p = vec3f(1.0, 2.0, 3.0);
                for (var i = 0u; i < 10u; i++) {
                    p = 0.7 * abs(p) / dot(p, p) - vec3f(0.7);
                    p = vec3f(p.x, complexSquare(p.yz)).zxy;
                }
                return vec4f(p, 1.0);
            }
        "#;
    let out = minify_and_validate(src);
    assert!(
        out.contains(".zxy"),
        "second store in loop (with .zxy swizzle) must be preserved: {out}"
    );
}

// MARK: Name map

#[test]
fn name_map_maps_originals_to_shipped_names() {
    let src = "struct Params { scale_factor: f32, offset_amount: f32, }\n\
               @group(0) @binding(0) var<uniform> long_params: Params;\n\
               fn compute_value(x: f32) -> f32 { return x * long_params.scale_factor + long_params.offset_amount; }\n\
               @fragment fn fs_main() -> @location(0) vec4f {\n\
                 return vec4f(compute_value(1.0));\n\
               }";
    let output = run(src, &Config::default()).expect("valid shader minifies");
    let map = output.name_map.as_ref().expect("pipeline runs carry a map");

    let global = map.globals.get("long_params").expect("binding is mapped");
    assert!(
        output.source.contains(global.as_str()),
        "mapped global name {global} must appear in the output: {}",
        output.source
    );
    assert_ne!(global, "long_params", "max profile mangles the binding");

    assert_eq!(
        map.entry_points.get("fs_main").map(String::as_str),
        Some("fs_main"),
        "entry points are identity"
    );

    match map.functions.get("compute_value") {
        Some(new) => assert!(output.source.contains(new.as_str())),
        None => assert!(!output.source.contains("compute_value")),
    }

    let params = map.structs.get("Params").expect("uniform struct is mapped");
    assert!(output.source.contains(params.name.as_str()));
    let member = params
        .members
        .get("scale_factor")
        .expect("member is mapped");
    assert!(
        output.source.contains(member.as_str()),
        "mapped member {member} must appear in the output: {}",
        output.source
    );
}

#[test]
fn name_map_preserved_symbols_are_identity() {
    let src = "@group(0) @binding(0) var<uniform> kept_name: f32;\n\
               @fragment fn fs_main() -> @location(0) vec4f { return vec4f(kept_name); }";
    let config = Config {
        preserve_symbols: vec!["kept_name".to_string()],
        ..Default::default()
    };
    let output = run(src, &config).expect("valid shader minifies");
    let map = output.name_map.as_ref().expect("map present");
    assert_eq!(
        map.globals.get("kept_name").map(String::as_str),
        Some("kept_name")
    );
}

#[test]
fn name_map_omits_eliminated_declarations() {
    let src = "fn never_called() -> f32 { return 1.0; }\n\
               @fragment fn fs_main() -> @location(0) vec4f { return vec4f(0.0); }";
    let output = run(src, &Config::default()).expect("valid shader minifies");
    let map = output.name_map.as_ref().expect("map present");
    assert!(
        !map.functions.contains_key("never_called"),
        "dead function must be absent from the map"
    );
}

#[test]
fn name_map_keys_no_hoisted_constant() {
    let src = "const _hoist1 = vec2f(3.0, 4.0);\n\
               @group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\n\
               @group(0) @binding(1) var<storage, read_write> p: array<vec2f>;\n\
               @compute @workgroup_size(1) fn main() {\n\
                 o[0] = vec4f(0.2126, 0.7152, 0.0722, 0.5) * o[1];\n\
                 o[2] = vec4f(0.2126, 0.7152, 0.0722, 0.5) + o[3];\n\
                 o[4] = vec4f(0.2126, 0.7152, 0.0722, 0.5) - o[5];\n\
                 p[0] = _hoist1 * p[1]; p[2] = _hoist1 + p[3]; p[4] = _hoist1 - p[5]; }";
    let output = run(src, &Config::default()).expect("valid shader minifies");
    let map = output.name_map.as_ref().expect("map present");
    assert_eq!(map.constants.len(), 1, "{:?}", map.constants);
    let user = &map.constants["_hoist1"];
    assert!(
        output.source.contains(&format!("const {user}=vec2f(3,4);")),
        "{user}: {}",
        output.source
    );
}

#[test]
fn dropped_abstract_constants_are_reported_where_they_are_contract() {
    let library = "const TWO_PI = 6.2831853;\n\
                   const SEGMENTS = 16;\n\
                   const TINT: vec3f = vec3f(1.0, 0.5, 0.25);\n\
                   fn angle(i: u32) -> f32 { return TWO_PI * f32(i) / f32(SEGMENTS); }";
    let output = run(library, &Config::default()).expect("library minifies");
    assert_eq!(output.report.dropped_constants, ["TWO_PI", "SEGMENTS"]);

    let shader = "const K = 3;\n\
                  const UNUSED = 2.5;\n\
                  @group(0) @binding(0) var<storage, read_write> o: array<i32>;\n\
                  @compute @workgroup_size(1) fn main() { o[0] = K; }";
    let output = run(shader, &Config::default()).expect("shader minifies");
    assert!(
        output.report.dropped_constants.is_empty(),
        "an unused declaration is no contract: {:?}",
        output.report.dropped_constants
    );
    let preserved = Config {
        preserve_symbols: vec!["UNUSED".to_owned()],
        ..Config::default()
    };
    let output = run(shader, &preserved).expect("shader minifies");
    assert_eq!(output.report.dropped_constants, ["UNUSED"]);

    let rejected = "const TWO_PI = 6.2831853;\n\
                    fn f() -> i32 { var x = 1; return x / 0; }";
    let output = run(rejected, &Config::default()).expect("bailout returns Ok");
    assert!(output.report.bailout.is_some(), "fixture must bail");
    assert!(output.source.contains("TWO_PI"), "{}", output.source);
    assert!(output.report.dropped_constants.is_empty());
}

#[test]
fn name_map_is_none_on_bailout() {
    let src = "@compute @workgroup_size(1) fn m() { var x = 1; let d = x / 0; }";
    let output = run(src, &Config::default()).expect("bailout returns Ok");
    assert!(output.report.bailout.is_some(), "fixture must bail");
    assert!(output.name_map.is_none());
}

// MARK: Preamble, name map and interface

#[test]
fn preamble_declared_ptr_param_helper_runs_the_pipeline() {
    let preamble = "var<workgroup> sh: array<f32, 8>;\n\
                    fn touch(p: ptr<workgroup, array<f32, 8>>, i: u32) { (*p)[i] = 1.0; }";
    let src = "@compute @workgroup_size(8) fn m(@builtin(local_invocation_id) l: vec3u) {\n\
                 touch(&sh, l.x);\n\
               }";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let output = run(src, &config).expect("runs");
    assert!(
        output.report.bailout.is_none(),
        "{:?}",
        output.report.bailout
    );
    assert!(
        output.source.contains("touch(&sh,"),
        "the body keeps calling the preamble's helper by name: {}",
        output.source
    );
    assert!(
        !output.source.contains("fn touch("),
        "preamble-owned text is not re-emitted: {}",
        output.source
    );
}

#[test]
fn name_map_omits_constants_folded_out_of_the_text() {
    let src = "const MODULE_CONST: f32 = 3.25;\n\
               @fragment fn fs_main() -> @location(0) vec4f { return vec4f(MODULE_CONST); }";
    let output = run(src, &Config::default()).expect("valid shader minifies");
    let map = output.name_map.as_ref().expect("map present");
    for (orig, new) in &map.constants {
        assert!(
            output.source.contains(new.as_str()),
            "constants entry {orig}->{new} missing from output"
        );
    }
}

#[test]
fn name_map_omits_undeclared_structs() {
    let src = "struct Dead { x: f32, }\n\
               @fragment fn fs_main() -> @location(0) vec4f {\n\
                 let r = frexp(1.5);\n\
                 return vec4f(r.fract);\n\
               }";
    let output = run(src, &Config::default()).expect("valid shader minifies");
    let map = output.name_map.as_ref().expect("map present");
    assert!(
        !map.structs.contains_key("Dead"),
        "dead struct must be absent from the map"
    );
    assert!(
        !map.structs.keys().any(|k| k.starts_with("__")),
        "predeclared result types must be absent, got {:?}",
        map.structs.keys().collect::<Vec<_>>()
    );
}

#[test]
fn name_map_covers_both_override_flavors() {
    let src = "@id(7) override numbered_override: f32 = 1.0;\n\
               override named_override: f32 = 2.0;\n\
               @fragment fn fs_main() -> @location(0) vec4f {\n\
                 return vec4f(numbered_override + named_override);\n\
               }";
    let output = run(src, &Config::default()).expect("valid shader minifies");
    let map = output.name_map.as_ref().expect("map present");
    let numbered = map
        .overrides
        .get("numbered_override")
        .expect("@id override mapped");
    assert!(output.source.contains(numbered.as_str()));
    assert_eq!(
        map.overrides.get("named_override").map(String::as_str),
        Some("named_override"),
        "@id-less override is the host's pipeline-constant key and must be identity"
    );
}

#[test]
fn an_extracted_literal_never_takes_a_preserved_name() {
    let preamble = "var<private> A: f32;\n\
                    @group(0) @binding(0) var<storage, read_write> Buf: array<f32>;";
    let src = "@compute @workgroup_size(1) fn main() {\n\
                 Buf[0] = 1234.5678; Buf[1] = 1234.5678; Buf[2] = 1234.5678;\n\
                 Buf[3] = 1234.5678; Buf[4] = 1234.5678;\n\
               }";
    let output = run(
        src,
        &Config {
            preamble: Some(preamble.to_string()),
            ..Default::default()
        },
    )
    .expect("a pruned preamble binding must not block minification");
    assert!(
        !output.source.contains("const A="),
        "the minted constant must avoid the preamble name: {}",
        output.source
    );
    io::validate_wgsl_text(&format!("{preamble}\n{}", output.source))
        .expect("the shipped concatenation must be valid");
}

#[test]
fn preamble_member_names_do_not_hide_user_declarations() {
    let preamble = "struct Inputs { main: f32, size: vec2f }\n\
                    @group(0) @binding(0) var<uniform> inputs: Inputs;";
    let source = "@fragment fn main() -> @location(0) vec4f { \
                  return vec4f(inputs.main, inputs.size, 1.0); }";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Default::default()
    };
    let output = run(source, &config).unwrap();
    assert!(
        output.source.contains("fn main"),
        "the entry point must survive: {}",
        output.source
    );
}

#[test]
fn preamble_run_rejects_a_body_only_diagnostic_directive() {
    let decls = "@group(0) @binding(0) var t: texture_2d<f32>;\n\
                 @group(0) @binding(1) var s: sampler;";
    let body = "@fragment fn main(@location(0) uv: vec2f, @location(1) k: f32) -> @location(0) vec4f {\n\
                  if (k > 0.5) { return textureSample(t, s, uv); }\n  return vec4f(0.0);\n}";
    let directive = "diagnostic(off, derivative_uniformity);";
    let config = |preamble: String| Config {
        preamble: Some(preamble),
        ..Default::default()
    };
    let err = run(&format!("{directive}\n{body}"), &config(decls.to_string()))
        .err()
        .expect("a body-only directive must be refused");
    assert!(err.to_string().contains("diagnostic("), "{err}");
    let output = run(body, &config(format!("{directive}\n{decls}"))).unwrap();
    assert!(
        !output.source.contains("diagnostic("),
        "the preamble's directive is not re-emitted: {}",
        output.source
    );
}

#[test]
fn a_preamble_owns_a_body_diagnostic_by_filter_not_spelling() {
    let decls = "@group(0) @binding(0) var t: texture_2d<f32>;\n\
                 @group(0) @binding(1) var s: sampler;";
    let body = "diagnostic(off, derivative_uniformity);\n\
                @fragment fn main(@location(0) uv: vec2f, @location(1) k: f32) -> @location(0) vec4f {\n\
                  if (k > 0.5) { return textureSample(t, s, uv); }\n  return vec4f(0.0);\n}";
    let config = Config {
        preamble: Some(format!("diagnostic(off, derivative_uniformity,);\n{decls}")),
        ..Default::default()
    };
    let output = run(body, &config).expect("the preamble owns the filter");
    assert!(
        output.report.bailout.is_none() && !output.source.contains("diagnostic("),
        "{:?}: {}",
        output.report.bailout,
        output.source
    );
}

#[test]
fn preserved_resources_and_named_overrides_survive_dce() {
    let source = "@group(0) @binding(0) var<storage, read_write> a: array<u32>;\n\
                  @group(0) @binding(1) var<storage, read> b: array<u32>;\n\
                  override unused_ov: f32 = 1.0;\n\
                  @compute @workgroup_size(1) fn main() { let x = b[0]; a[0] = 1u; }";
    let config = Config {
        preserve_symbols: vec!["b".to_string()],
        ..Default::default()
    };
    let output = run(source, &config).unwrap();
    assert!(
        output.source.contains("b:array<u32>")
            && output.source.contains("{_=&b;")
            && output.source.contains("override unused_ov"),
        "{}",
        output.source
    );
    let output = run(source, &Config::default()).unwrap();
    assert!(
        output.source.contains("binding(1)")
            && output.source.contains("{_=&")
            && output.source.contains("override unused_ov"),
        "{}",
        output.source
    );
}

#[test]
fn phony_assignments_keep_their_bindings() {
    let source = "@group(0) @binding(0) var t: texture_2d<f32>;
        @group(0) @binding(1) var s: sampler;
        @group(0) @binding(2) var<uniform> u: vec4f;
        @group(0) @binding(3) var<storage, read_write> big: array<u32>;
        @group(0) @binding(4) var<storage, read_write> counter: atomic<u32>;
        @fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
            _ = t; _ = s; _ = u; _ = &big; _ = &counter;
            return vec4f(uv, 0.0, 1.0);
        }";
    let output = run(source, &Config::default()).unwrap();
    assert!(output.report.fallback.is_none() && output.report.bailout.is_none());
    for binding in 0..5 {
        assert!(
            output.source.contains(&format!("binding({binding})")),
            "{}",
            output.source
        );
    }
    assert_eq!(output.source.matches("_=").count(), 5, "{}", output.source);
    assert_eq!(output.source.matches("_=&").count(), 3, "{}", output.source);
    let again = run(&output.source, &Config::default()).unwrap();
    assert_eq!(again.source, output.source);
}

#[test]
fn a_dead_read_keeps_the_binding_accessed_per_entry_point() {
    let source = "struct Inputs { a: f32, b: f32, c: f32 }
        @group(0) @binding(0) var<uniform> inputs: Inputs;
        @group(0) @binding(1) var<storage, read_write> o: array<f32>;
        @compute @workgroup_size(1) fn dead() { let x = inputs.a; let y = inputs.b; o[0] = 1.0; }
        @compute @workgroup_size(1) fn live() { o[1] = inputs.c; }
        @compute @workgroup_size(1) fn none() { o[2] = 2.0; }";
    let output = run(source, &Config::default()).unwrap();
    assert!(output.report.fallback.is_none() && output.report.bailout.is_none());
    assert!(output.source.contains("binding(0)"), "{}", output.source);
    assert_eq!(output.source.matches("_=").count(), 1, "{}", output.source);
    let dead = output.source.split("fn dead(").nth(1).unwrap();
    assert!(dead.starts_with(")"), "{}", output.source);
    assert!(
        dead.split('}').next().unwrap().contains("{_=&"),
        "{}",
        output.source
    );
}

#[test]
fn an_unreferenced_binding_goes_and_a_redundant_phony_goes() {
    let unreferenced = "@group(0) @binding(0) var<uniform> u: vec4f;
        @group(0) @binding(1) var<storage, read_write> o: vec4f;
        @compute @workgroup_size(1) fn main() { o = vec4f(1.0); }";
    let output = run(unreferenced, &Config::default()).unwrap();
    assert!(
        !output.source.contains("binding(0)") && !output.source.contains("_="),
        "{}",
        output.source
    );
    let redundant = "@group(0) @binding(0) var t: texture_2d<f32>;
        @group(0) @binding(1) var s: sampler;
        @fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
            _ = t;
            return textureSample(t, s, uv);
        }";
    let output = run(redundant, &Config::default()).unwrap();
    assert!(!output.source.contains("_="), "{}", output.source);
    assert!(output.source.len() < redundant.len());
}

#[test]
fn an_unread_pointer_argument_keeps_its_global_accessed() {
    for (space, decl, arg) in [
        (
            "storage",
            "@group(0) @binding(0) var<storage, read_write> buf: array<u32>;",
            "ptr<storage, array<u32>, read_write>",
        ),
        (
            "uniform",
            "@group(0) @binding(0) var<uniform> buf: mat4x4f;",
            "ptr<uniform, mat4x4f>",
        ),
        (
            "immediate",
            "var<immediate> buf: u32;",
            "ptr<immediate, u32>",
        ),
    ] {
        let source = format!(
            "{decl}\
             @group(0) @binding(1) var<storage, read_write> out: array<u32>;\
             fn f(p: {arg}, i: u32) -> u32 {{ return i * 2u; }}\
             @compute @workgroup_size(1) fn main() {{ out[0] = f(&buf, 3u); }}"
        );
        let output = run(&source, &Config::default()).unwrap();
        assert!(
            output.report.fallback.is_none()
                && output.report.bailout.is_none()
                && output.source.contains(&format!("var<{space}"))
                && output.source.contains("{_="),
            "{space}: {}",
            output.source
        );
    }
}

#[test]
fn a_dead_branch_keeps_its_binding_accessed() {
    let source = "const DEBUG = false;
        @group(0) @binding(0) var<storage, read> probe: array<u32, 4>;
        @group(0) @binding(1) var<storage, read_write> o: array<u32>;
        @compute @workgroup_size(1) fn main() {
            var x = 1u;
            if DEBUG { x = probe[0]; }
            o[0] = x;
        }";
    let output = run(source, &Config::default()).unwrap();
    assert!(output.report.fallback.is_none() && output.report.bailout.is_none());
    assert!(!output.source.contains("if"), "{}", output.source);
    assert!(
        output.source.contains("binding(0)") && output.source.contains("{_=&"),
        "{}",
        output.source
    );
}

#[test]
fn a_helper_pins_for_its_callers() {
    let source = "@group(0) @binding(0) var<uniform> u: vec4f;
        @group(0) @binding(1) var<storage, read_write> o: array<vec4f>;
        fn helper(i: u32) -> vec4f { let dead = u; return vec4f(f32(i)); }
        @compute @workgroup_size(1) fn a() { o[0] = helper(0u); }
        @compute @workgroup_size(1) fn b() { o[1] = helper(1u); }
        @compute @workgroup_size(1) fn c() { o[2] = helper(2u); }";
    let config = Config {
        // The helper stays a function.
        preserve_symbols: vec!["helper".to_string()],
        ..Default::default()
    };
    let output = run(source, &config).unwrap();
    assert!(output.report.fallback.is_none() && output.report.bailout.is_none());
    assert_eq!(output.source.matches("_=").count(), 1, "{}", output.source);
    assert!(
        output
            .source
            .split("fn helper(")
            .nth(1)
            .unwrap()
            .contains("{_="),
        "{}",
        output.source
    );
}

#[test]
fn a_library_function_keeps_its_accesses() {
    let source = "@group(0) @binding(0) var t: texture_2d<f32>;
        @group(0) @binding(1) var<uniform> u: vec4f;
        fn leaf() -> f32 { _ = t; return 1.0; }
        fn root(x: f32) -> f32 { let dead = u.x; return leaf() + x; }";
    let output = run(source, &Config::default()).unwrap();
    assert!(
        output.report.fallback.is_none() && output.report.bailout.is_none(),
        "{:?}",
        output.report
    );
    assert_eq!(output.source.matches("_=").count(), 2, "{}", output.source);
}

#[test]
fn a_binding_array_pins_by_its_first_element() {
    let source = "@group(0) @binding(0) var textures: binding_array<texture_2d<f32>, 4>;
        @fragment fn fs() { let dead = textureLoad(textures[0], vec2(0, 0), 0); }";
    let output = run(source, &Config::default()).unwrap();
    assert!(output.report.fallback.is_none() && output.report.bailout.is_none());
    assert!(
        output.source.contains("{_=") && output.source.contains("[0];}"),
        "{}",
        output.source
    );
    let again = run(&output.source, &Config::default()).unwrap();
    assert_eq!(again.source, output.source);
}

#[test]
fn an_immediate_pins_as_its_load() {
    let source = "var<immediate> a: i32;
        var<immediate> b: i32;
        var<immediate> c: i32;
        fn uses_a() { let foo = a; }
        fn uses_uses_a() { uses_a(); }
        fn uses_b() { let foo = b; }
        @compute @workgroup_size(1) fn main1() { uses_a(); }
        @compute @workgroup_size(1) fn main2() { uses_uses_a(); }
        @compute @workgroup_size(1) fn main3() { uses_b(); }
        @compute @workgroup_size(1) fn main4() { }";
    let output = run(source, &Config::default()).unwrap();
    assert!(
        output.report.fallback.is_none() && output.report.bailout.is_none(),
        "{:?}",
        output.report
    );
    assert_eq!(output.source.matches("_=").count(), 2, "{}", output.source);
    assert_eq!(
        output.source.matches("var<immediate>").count(),
        2,
        "{}",
        output.source
    );
    let again = run(&output.source, &Config::default()).unwrap();
    assert_eq!(again.source, output.source);
}

#[test]
fn an_identity_store_the_emitter_drops_keeps_the_binding_accessed() {
    let source = "struct S { m: mat2x2<f32> }
        @group(0) @binding(0) var<storage, read_write> ssbo: S;
        @compute @workgroup_size(1) fn f() { let v = ssbo.m; ssbo.m = v; }";
    let output = run(source, &Config::default()).unwrap();
    assert!(
        output.report.fallback.is_none() && output.report.bailout.is_none(),
        "{:?}",
        output.report
    );
    assert!(
        output.source.contains("binding(0)") && output.source.ends_with("fn f(){_=&A;}"),
        "{}",
        output.source
    );
}

#[test]
fn run_module_keeps_a_dead_read_accessed() {
    let source = "@group(0) @binding(0) var<uniform> u: vec4f;
        @group(0) @binding(1) var<storage, read_write> o: vec4f;
        @compute @workgroup_size(1) fn main() { let dead = u; o = vec4f(1.0); }";
    let mut module = io::parse_wgsl(source).unwrap();
    run_module(&mut module, &Config::default()).unwrap();
    assert_eq!(module.global_variables.len(), 2);
    let pins = crate::pins::of(&module.global_variables, &module.entry_points[0].function);
    assert_eq!(pins.len(), 2);
}

/// A mesh stage, which the generator refuses: the fixture for naga's fallback rung.
const MESH_FALLBACK_SRC: &str = "enable wgpu_mesh_shader;\n\
    @group(0) @binding(0) var<uniform> tint: vec4f;\n\
    struct V { @builtin(position) p: vec4f, @location(0) c: vec3f }\n\
    struct P { @builtin(point_index) i: u32 }\n\
    struct M { @builtin(vertices) v: array<V, 1>, @builtin(primitives) q: array<P, 1>, \
    @builtin(vertex_count) nv: u32, @builtin(primitive_count) np: u32 }\n\
    var<workgroup> mo: M;\n\
    @mesh(mo) @workgroup_size(1) fn ms() { mo.v[0] = V(tint, tint.xyz); mo.nv = 1u; mo.np = 1u; }\n";

#[test]
fn naga_fallback_reports_itself_and_keeps_the_name_map() {
    let src = MESH_FALLBACK_SRC;
    let out = run(src, &Config::default()).expect("the module minifies via the fallback");
    assert!(out.report.fallback.is_some(), "the fallback is reported");
    let gen_report = out
        .report
        .pass_reports
        .iter()
        .find(|p| p.pass_name == "generator_emit")
        .expect("generator_emit pass must exist");
    assert!(gen_report.rolled_back, "the fallback shipped");
    assert_ne!(out.source, src, "the fallback text carries the renames");
    assert!(
        gen_report.changed,
        "changed reports the output differing from the input on the fallback arm too"
    );
    let map = out.name_map.expect("the fallback text carries the renames");
    let renamed = map.globals.get("tint").expect("the resource is mapped");
    assert!(
        out.source.contains(&format!("{renamed}:vec4<f32>")),
        "the map names the declaration in the shipped text: {renamed} in {}",
        out.source
    );
    assert_eq!(
        map.structs.get("V").map(|s| s.name.as_str()),
        Some("V"),
        "the surviving struct has its entry"
    );
}

#[test]
fn a_failing_writer_on_the_fallback_rung_keeps_the_generators_diagnosis() {
    let writer_fails = || Err(Error::Emit("writer: no arm for this expression".into()));
    let not_blocked = || None;
    let self_check = |text: &str| io::validate_wgsl_text(text);
    let outcome = resolve_generator_output(
        Err(Error::Emit("unsupported image class".into())),
        &writer_fails,
        None,
        None,
        "fn f() {}",
        false,
        &not_blocked,
        &self_check,
    )
    .expect("the compacted input ships");
    let text = outcome.untextable_reason.expect("a bailout");
    assert!(
        text.contains("generator: unsupported image class")
            && text.contains("writer: no arm for this expression"),
        "{text}"
    );
}

#[test]
fn naga_fallback_never_respells_the_interface() {
    for (src, name) in [
        (MESH_FALLBACK_SRC.replace("fn ms()", "fn ms1()"), "ms1"),
        (
            MESH_FALLBACK_SRC
                .replace("V(tint,", "V(tint * o1,")
                .replace("@group(0)", "override o1: f32 = 1.0;\n@group(0)"),
            "o1",
        ),
    ] {
        let out = run(&src, &Config::default()).expect("the compacted input ships");
        assert!(
            out.report
                .bailout
                .as_deref()
                .is_some_and(|b| b.contains(&format!("`{name}` as `{name}_`")))
                && !out.source.contains(&format!("{name}_")),
            "{:?}: {}",
            out.report.bailout,
            out.source
        );
    }
}

#[test]
fn per_vertex_interpolation_keeps_its_enable() {
    let src = "enable wgpu_per_vertex;\n\
               @group(0) @binding(0) var<uniform> tint: vec4f;\n\
               struct V { @builtin(position) p: vec4f, @location(0) @interpolate(per_vertex) c: array<vec3f, 3> }\n\
               @fragment fn fs(v: V) -> @location(0) vec4f { return vec4f(v.c[0], 1.0) * tint; }\n";
    let out = run(src, &Config::default()).expect("run failed");
    assert!(
        out.report.fallback.is_none(),
        "generator text stands: {}",
        out.source
    );
    assert!(
        out.source.starts_with("enable wgpu_per_vertex;")
            && out.source.contains("@interpolate(per_vertex)"),
        "{}",
        out.source
    );
}

#[test]
fn preamble_member_names_do_not_freeze_body_functions() {
    let preamble = "struct Params { bump: f32, k: u32 }\n\
                    @group(0) @binding(1) var<uniform> params: Params;\n";
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n\
               fn bump(q: ptr<storage, array<u32>, read_write>, k: u32) { (*q)[0] = k + params.k; }\n\
               @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3u) { bump(&out, g.x); }\n";
    let config = Config {
        preamble: Some(preamble.to_string()),
        ..Config::default()
    };
    let out = run(src, &config).expect("run failed");
    assert!(
        !out.source.contains("fn bump(") && !out.source.contains("ptr<storage"),
        "the body function is renamed and specialized: {}",
        out.source
    );
    assert!(
        out.source.contains("params.k"),
        "the preamble member keeps its name: {}",
        out.source
    );
}

#[test]
fn parse_error_location_is_in_the_callers_coordinates() {
    let Err(err) = run("fn bad { }", &Config::default()) else {
        panic!("syntax error must fail");
    };
    let loc = err.location().expect("labelled");
    assert_eq!((loc.line_number, loc.line_position), (1, 8), "{err}");

    let config = Config {
        preamble: Some("struct P { t: f32 }\n@group(0) @binding(0) var<uniform> p: P;\n".into()),
        ..Config::default()
    };
    let src = "fn g() -> f16 { return 1h; }\n@compute @workgroup_size(1) fn m() {\n  let x = ;\n}";
    let Err(err) = run(src, &config) else {
        panic!("syntax error must fail");
    };
    let loc = err.location().expect("labelled");
    assert_eq!((loc.line_number, loc.line_position), (3, 11), "{err}");

    let config = Config {
        preamble: Some("struct P { t: f32 \n".into()),
        ..Config::default()
    };
    let Err(err) = run("fn m() {}", &config) else {
        panic!("preamble syntax error must fail");
    };
    assert!(err.to_string().contains("<preamble>"), "{err}");
    assert!(err.location().is_some(), "{err}");
}

#[test]
fn preserve_interface_keeps_host_visible_names_only() {
    let src = "struct Light { color: vec3f, radius: f32 }\n\
        struct Camera { view: mat4x4f, lights: array<Light, 2> }\n\
        struct Local { scratch: f32 }\n\
        @group(0) @binding(0) var<uniform> camera: Camera;\n\
        override BIAS: f32 = 1.0;\n\
        @id(3) override SCALE: f32 = 2.0;\n\
        var<private> counter: f32;\n\
        fn helper(p: vec3f) -> f32 { var l: Local; l.scratch = p.x; counter += l.scratch; return counter; }\n\
        @fragment fn main() -> @location(0) vec4f {\n\
            let c = camera.lights[1].color * camera.lights[0].radius + BIAS * SCALE;\n\
            return camera.view * vec4f(c, helper(c));\n\
        }";
    let plain = run(src, &Config::default()).expect("minifies").source;
    // An `@id`-less override is kept by role (`BIAS`); the rest renames by default.
    for name in ["camera", "Camera", "lights", "SCALE"] {
        assert!(
            !plain.contains(name),
            "{name} is renamed by default: {plain}"
        );
    }
    assert!(plain.contains("override BIAS"), "{plain}");
    let config = Config {
        preserve_interface: true,
        ..Config::default()
    };
    let kept = run(src, &config).expect("minifies").source;
    for name in [
        "var<uniform>camera:Camera",
        "struct Camera{view:",
        "lights:array<Light,2>",
        "struct Light{color:",
        "radius:f32",
        "override BIAS",
        "override SCALE",
    ] {
        assert!(kept.contains(name), "{name} must be preserved: {kept}");
    }
    for name in ["helper", "counter", "Local", "scratch"] {
        assert!(!kept.contains(name), "{name} is not interface: {kept}");
    }
}

// MARK: Pass order and driver

#[test]
fn dead_branch_sizes_its_index_bounds_after_the_resugar() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        @group(0) @binding(1) var<storage, read> inp: array<u32>;\
        @compute @workgroup_size(1) fn main() {\
          var unused: u32 = 5u;\
          var i: i32; i = 4;\
          let a = array<u32, 4>(1u, 2u, 3u, 4u);\
          if (inp[0] > 1u && inp[1] > 2u) { out[0] = a[i + 1]; }\
        }";
    let output = run(src, &Config::default()).expect("minifies");
    assert!(
        output.report.pass_reports.iter().all(|p| !p.rolled_back),
        "no pass run may roll back: {}",
        output.source
    );
}

#[test]
fn an_index_slot_with_a_runtime_leaf_folds_its_zero_local() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\
        @group(0) @binding(1) var<storage, read> inp: array<u32>;\
        @compute @workgroup_size(1) fn main() {\
          var z: u32; var y: u32;\
          let a = array<u32, 4>(1u, 2u, 3u, 4u);\
          out[0] = a[select(z + 4u, 0u, inp[0] > 3u)];\
          out[1] = a[(y + 4u) & inp[1]];\
        }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(
        first.contains("select(4u,0u,") && first.contains("[4&"),
        "the zero locals fold: {first}"
    );
    let second = run(&first, &Config::default()).expect("minifies").source;
    assert_eq!(first, second, "idempotent");
}

#[test]
fn const_hoist_ignores_an_unreferenced_materialised_vector() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<f32>;\
        @group(0) @binding(1) var<storage, read> inp: array<u32>;\
        @compute @workgroup_size(1) fn main() {\
          let arr = array<vec4f, 2>(vec4f(1.0), vec4f(5.0, 6.0, 7.0, 8.0));\
          out[0] = arr[1].z; out[1] = arr[1].w; out[2] = arr[1].x;\
          out[3] = arr[inp[0]].y;\
        }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(!first.contains("const "), "nothing to hoist: {first}");
    let second = run(&first, &Config::default()).expect("minifies").source;
    assert_eq!(first, second, "idempotent");
}

#[test]
fn a_two_site_vector_constant_is_hoisted_when_the_output_shrinks() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
        fn f(v: vec4f) -> vec4f { return v * vec4f(7.25, 2.125, 9.5, 3.75); }\
        @compute @workgroup_size(1) fn main() {\
          o[0] = f(o[1]) + vec4f(7.25, 2.125, 9.5, 3.75);\
        }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(
        first.contains("const ") && first.matches("7.25").count() == 1,
        "the vector is declared once and referenced twice: {first}"
    );
    let second = run(&first, &Config::default()).expect("minifies").source;
    assert_eq!(first, second, "idempotent");
}

#[test]
fn repeated_zero_vectors_are_hoisted_to_one_constant() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
        fn a(i: u32) { o[i] = vec4f(); o[i + 1u] = vec4f(); }\
        fn b(i: u32) { o[i + 2u] = vec4f(); o[i + 3u] = vec4f(); }\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {\
          a(id.x); b(id.y); o[id.z + 4u] = vec4f(); o[id.z + 5u] = vec4f();\
        }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(
        first.contains("const ") && first.matches("vec4f()").count() == 1,
        "one declaration serves six zero vectors: {first}"
    );
    let second = run(&first, &Config::default()).expect("minifies").source;
    assert_eq!(first, second, "idempotent");
}

#[test]
fn a_zero_vector_bound_in_the_source_is_hoisted() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec2f>;\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {\
          let z = vec2f();\
          o[id.x] = z; o[id.y] = z; o[id.z] = z; o[id.x + 1u] = z; o[id.y + 1u] = z;\
        }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(
        first.contains("const ") && first.matches("vec2f()").count() == 1,
        "one declaration serves the five uses: {first}"
    );
    let second = run(&first, &Config::default()).expect("minifies").source;
    assert_eq!(first, second, "idempotent");
}

#[test]
fn a_zero_vector_spelled_with_lanes_hoists_alike() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec2f>;\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {\
          let z = vec2f(0.0, 0.0);\
          o[id.x] = z; o[id.y] = z; o[id.z] = z; o[id.x + 1u] = z; o[id.y + 1u] = z;\
        }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(
        first.contains("const ") && first.matches("vec2f()").count() == 1,
        "one declaration serves the five uses: {first}"
    );
    let second = run(&first, &Config::default()).expect("minifies").source;
    assert_eq!(first, second, "idempotent");
}

#[test]
fn two_zero_vectors_stay_inline() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec4f>;\
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {\
          o[id.x] = vec4f(); o[id.y] = vec4f();\
        }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(!first.contains("const "), "nothing pays: {first}");
}

#[test]
fn a_two_site_hoist_that_cannot_pay_is_declined() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<vec2f>;\
        fn f(v: vec2f) -> vec2f { return v * vec2f(1.0, 2.0); }\
        @compute @workgroup_size(1) fn main() { o[0] = f(o[1]) + vec2f(1.0, 2.0); }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert!(!first.contains("const "), "nothing pays: {first}");
}

#[test]
fn repeated_splat_values_and_nested_constant_constructors_are_hoisted_whole() {
    let splat = "@group(0) @binding(0) var<storage, read_write> o: array<vec3f>;\
        fn f(v: vec3f) -> vec3f { return select(v, vec3f(0.125), v.x > 1.0); }\
        @compute @workgroup_size(1) fn main() {\
          o[0] = f(vec3f(0.125)); o[1] = f(vec3f(0.125)); o[2] = vec3f(0.125);\
        }";
    let first = run(splat, &Config::default()).expect("minifies").source;
    assert_eq!(
        first.matches(".125").count(),
        1,
        "one declaration serves the four splats: {first}"
    );
    assert_eq!(
        run(&first, &Config::default()).expect("minifies").source,
        first
    );

    let matrix = "@group(0) @binding(0) var<storage, read_write> o: array<vec2f>;\
        fn f(v: vec2f) -> vec2f { return mat2x2f(vec2f(1.5, 0.25), vec2f(0.75, 1.25)) * v; }\
        @compute @workgroup_size(1) fn main() {\
          o[0] = f(o[1]) + mat2x2f(vec2f(1.5, 0.25), vec2f(0.75, 1.25)) * o[2];\
        }";
    let first = run(matrix, &Config::default()).expect("minifies").source;
    assert_eq!(first.matches("const ").count(), 1, "one constant: {first}");
    assert_eq!(first.matches("1.5").count(), 1, "declared once: {first}");
    assert_eq!(
        run(&first, &Config::default()).expect("minifies").source,
        first
    );
}

#[test]
fn sites_of_a_declared_constant_reference_it_instead_of_a_twin() {
    let src = "const K = vec3f(1.5, 2.5, 3.5);\
        @group(0) @binding(0) var<storage, read_write> o: array<vec3f>;\
        fn f(v: vec3f) -> vec3f { return v * vec3f(1.5, 2.5, 3.5); }\
        @compute @workgroup_size(1) fn main() { o[0] = f(o[1]) + K; o[2] = vec3f(1.5, 2.5, 3.5); }";
    let first = run(src, &Config::default()).expect("minifies").source;
    assert_eq!(first.matches("const ").count(), 1, "one constant: {first}");
    assert_eq!(first.matches("1.5").count(), 1, "declared once: {first}");
    assert_eq!(
        run(&first, &Config::default()).expect("minifies").source,
        first
    );
}

#[test]
fn a_var_initialised_from_a_named_constant_elides_its_type() {
    let src = "const K = vec3f(1.5, 2.5, 3.5);\
        @group(0) @binding(0) var<storage, read_write> o: array<vec3f>;\
        @compute @workgroup_size(1) fn main() { var v = K; v.x += o[1].x; o[0] = v + K; }";
    let first = run(src, &Config::default()).expect("minifies").source;
    let var_decl = first
        .split(';')
        .find(|stmt| stmt.contains("var ") && !stmt.contains("var<"))
        .expect("the local survives");
    assert!(
        !var_decl.contains(':'),
        "the constant's type is concrete, so the var infers it: {first}"
    );
    assert_eq!(
        run(&first, &Config::default()).expect("minifies").source,
        first
    );
}

#[test]
fn a_module_diagnostic_directive_does_not_block_splicing() {
    let src = "diagnostic(off, derivative_uniformity);\
        @group(0) @binding(0) var<storage, read_write> out: array<f32>;\
        fn helper(x: f32) -> f32 { var t = x * 2.0; t += 1.0; return t; }\
        @compute @workgroup_size(1) fn main() { out[0] = helper(out[1]); }";
    let output = run(src, &Config::default()).expect("minifies").source;
    assert!(
        !output.contains("fn helper") && !output.contains("fn a("),
        "the helper is spliced: {output}"
    );
    assert_eq!(
        output.matches("fn ").count(),
        1,
        "only the entry point remains: {output}"
    );
}

#[test]
fn parse_locations_survive_a_trailing_label_and_lone_cr_endings() {
    let config = Config {
        preamble: Some("struct P { a: f32 }\n@group(0) @binding(0) var<uniform> u: P;\n".into()),
        ..Config::default()
    };
    let Err(err) = run("fn f() -> f32 { return u.a; ", &config) else {
        panic!("an unterminated body parses");
    };
    let loc = err.location().expect("a location in the user's text");
    assert_eq!((loc.line_number, loc.line_position), (1, 29));
    let Err(err) = run(
        "const x = 1;\rconst y = 2;\rlet z = ;\r",
        &Config::default(),
    ) else {
        panic!("a statement at module scope parses");
    };
    let loc = err.location().expect("a location");
    assert_eq!(loc.line_number, 3);
}

#[test]
fn a_bisect_cut_reports_not_converged() {
    let src = "@group(0) @binding(0) var<storage, read_write> out: array<f32>;\
        fn helper(x: f32) -> f32 { var t = x * 2.0; t += 1.0; return t; }\
        @compute @workgroup_size(1) fn main() { out[0] = helper(out[1]) + 0.0; }";
    let config = Config {
        trace: config::TraceConfig {
            opt_bisect_limit: Some(1),
            ..Default::default()
        },
        ..Config::default()
    };
    let output = run(src, &config).expect("minifies");
    assert!(!output.report.converged, "{:?}", output.report.sweeps);
}

#[test]
fn a_bisect_cut_between_forwarding_and_folding_keeps_a_builtin_typed() {
    // Forwarded, not yet folded: `reverseBits(1)` would be an i32 (-2^31 where the u32 is 2^31).
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\
        @compute @workgroup_size(1) fn main() { var v = 1u; o[0] = f32(reverseBits(v)); }";
    for limit in 0..6 {
        let config = Config {
            trace: config::TraceConfig {
                opt_bisect_limit: Some(limit),
                ..Default::default()
            },
            ..Config::default()
        };
        let out = run(src, &config).expect("minifies").source;
        assert!(!out.contains("reverseBits(1)"), "limit {limit}: {out}");
    }
}

/// naga is `no_std` and folds `f32` builtins through the `libm` crate; a dependency linking
/// `std` (`half` with default features) routes them to the platform's libm, whose `coshf(1)`
/// is a last ULP off on macOS, a parse-time fold the wasm build cannot follow.  `Cargo.toml`
/// keeps `half` at `default-features = false`.
#[test]
fn nagas_f32_builtins_fold_through_the_libm_crate() {
    let module = io::parse_wgsl(
        "@group(0) @binding(0) var<storage, read_write> o: vec4<f32>;\
         @compute @workgroup_size(1) fn m() { o = cosh(vec4<f32>(1f, 1f, 1f, 1f)); }",
    )
    .unwrap();
    let folded: Vec<u32> = module.entry_points[0]
        .function
        .expressions
        .iter()
        .filter_map(|(_, e)| match e {
            naga::Expression::Literal(naga::Literal::F32(v)) => Some(v.to_bits()),
            _ => None,
        })
        .collect();
    assert_eq!(
        folded, [0x3fc5_83aa; 4],
        "cosh(1f) must fold to 1.5430806 (libm), not the platform's 1.5430807"
    );
}

/// `A` leaves a payload pin in this thread's cached validator, so `B` takes the fresh retry.
#[test]
fn a_fresh_validator_retry_keeps_the_static_error_check() {
    const A: &str = r#"
enable wgpu_ray_tracing_pipeline;
struct HitCounters { hit_num: u32, selected_hit: u32 }
var<ray_payload> hit_num: HitCounters;
@group(0) @binding(0) var acc_struct: acceleration_structure;
@ray_generation fn ray_gen_main(@builtin(ray_invocation_id) id: vec3<u32>) {
    hit_num = HitCounters();
    traceRay(acc_struct, RayDesc(RAY_FLAG_NONE, 0xff, 0.01, 100.0, vec3(0.0), vec3(f32(id.x))), &hit_num);
}
"#;
    const B: &str = r#"
enable wgpu_ray_tracing_pipeline;
struct Pad { a: vec4<f32>, b: vec2<i32> }
@group(0) @binding(1) var<uniform> pad: Pad;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
struct HitCounters { hit_num: u32, selected_hit: u32 }
var<ray_payload> hit_num: HitCounters;
@group(0) @binding(0) var acc_struct: acceleration_structure;
@ray_generation fn ray_gen_main(@builtin(ray_invocation_id) id: vec3<u32>) {
    hit_num = HitCounters();
    let x = pad.b + vec2<i32>(i32(id.x), 1);
    let z = vec2<i32>();
    out[1] = u32((x / z).y);
    traceRay(acc_struct, RayDesc(RAY_FLAG_NONE, 0xff, 0.01, 100.0, vec3(0.0), pad.a.xyz), &hit_num);
}
"#;
    let alone = std::thread::spawn(|| run(B, &Config::default()).map(|o| o.report.bailout))
        .join()
        .expect("the run returns");
    assert!(matches!(alone, Ok(Some(_))), "{alone:?}");
    run(A, &Config::default()).expect("A minifies");
    let after = run(B, &Config::default()).expect("B bails out after A too");
    assert!(after.report.bailout.is_some());
}

/// `test` on the stack the library runs on (the wasm build's 16 MB; the CLI's worker has more):
/// a debug build's frames overflow a test thread's 2 MB on a nest past tint's depth.
fn on_a_deep_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(test)
        .expect("spawns")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

/// A store at each level keeps the nest past tint's statement depth unmerged.
#[test]
fn a_doubly_failing_run_names_both_failures() {
    on_a_deep_stack(|| {
        let levels = 70;
        let nested: String = (0..levels)
            .map(|i| format!("if o[{i}] > 0u {{ o[{}] = 1u; ", i + 100))
            .collect();
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             @compute @workgroup_size(1) fn main() {{ {nested}o[0] = 2u;{} }}",
            " }".repeat(levels)
        );
        let out = run(&src, &Config::default()).expect("the compacted input ships");
        let bailout = out.report.bailout.unwrap_or_default();
        assert!(
            bailout.contains("generator output fails the self-check: statement nesting depth")
                && bailout.contains("; naga's text fails it too: statement nesting depth"),
            "{bailout}"
        );
    });
}

/// The never-grow guard ships the input only where tint takes it: 127 nested calls pass naga but
/// not tint's parser, so the larger generator text (depth 66) ships.
#[test]
fn a_larger_output_ships_over_an_input_past_tint_depth() {
    on_a_deep_stack(|| {
        let src = format!(
            "@group(0)@binding(0)var<storage,read_write>o:array<f32>;\
             @compute@workgroup_size(1)fn main(){{o[0]={}o[1]{};}}",
            "sin(".repeat(127),
            ")".repeat(127)
        );
        assert!(text::parse_depth(&src) > text::TINT_MAX_PARSE_DEPTH);
        let out = run(&src, &Config::default()).expect("run failed");
        assert_ne!(out.source, src);
        assert!(text::parse_depth(&out.source) <= text::TINT_MAX_PARSE_DEPTH);
    });
}

#[test]
fn a_verbatim_ship_keeps_the_generator_failure() {
    let failure = "generator output fails the self-check: statement nesting depth 161 exceeds tint's limit \
         of 127";
    let fallback = || Some(failure.to_string());
    let mut report = Report::new(10);
    assert_eq!(
        settle_fallback(fallback(), false, &mut report).as_deref(),
        Some(failure)
    );
    assert!(report.bailout.is_none());
    assert_eq!(settle_fallback(fallback(), true, &mut report), None);
    assert!(
        report.bailout.as_deref().is_some_and(
            |b| b.starts_with(&format!("{failure};")) && b.ends_with("larger than the input")
        ),
        "{:?}",
        report.bailout
    );
    let mut clean = Report::new(10);
    assert_eq!(settle_fallback(None, true, &mut clean), None);
    assert!(
        clean.bailout.is_none(),
        "a clean verbatim ship stays silent"
    );
}

/// The generator cannot spell `i16`, and naga's writer would respell `val_i16_2` as `val_i16_2_`.
#[test]
fn a_blocked_naga_rung_falls_to_the_compacted_input() {
    let src = "enable wgpu_int16;\n\
               struct S { val_i16_2: vec2<i16>, other: u32 }\n\
               @group(0) @binding(0) var<storage, read_write> buf: S;\n\
               @compute @workgroup_size(1) fn main() { buf.other = u32(buf.val_i16_2.x) + 1u; }";
    let config = Config {
        preserve_interface: true,
        ..Config::default()
    };
    let out = run(src, &config).expect("a valid input ships");
    assert!(
        out.report
            .bailout
            .as_deref()
            .is_some_and(|b| b.contains("cannot stand in"))
            && out.source.contains("val_i16_2:"),
        "{:?}: {}",
        out.report.bailout,
        out.source
    );
}

#[test]
fn the_compacted_input_takes_the_bailouts_preamble_rule() {
    let body = "struct S { val_i16_2: vec2<i16>, other: u32 }\n\
                @group(0) @binding(0) var<storage, read_write> buf: S;\n\
                @compute @workgroup_size(1) fn main() { buf.other = u32(buf.val_i16_2.x) + 1u; }";
    let config = |preamble: &str| Config {
        preserve_interface: true,
        preamble: Some(preamble.to_string()),
        ..Config::default()
    };
    let directives_only = config("enable wgpu_int16; // the preamble's\n");
    let out = run(body, &directives_only).expect("a body without directives ships");
    assert!(
        out.report
            .bailout
            .as_deref()
            .is_some_and(|b| b.contains("cannot stand in"))
            && out.source.contains("val_i16_2:")
            && !out.source.contains("enable"),
        "{:?}: {}",
        out.report.bailout,
        out.source
    );
    let with_directive = format!("enable wgpu_int16;\n{body}");
    let out = run(&with_directive, &directives_only).expect("its directives follow directives");
    assert!(
        out.report.bailout.is_some() && out.source.starts_with("enable wgpu_int16;"),
        "{:?}: {}",
        out.report.bailout,
        out.source
    );
    match run(
        &with_directive,
        &config("enable wgpu_int16;\nconst K = 1u;"),
    ) {
        Err(err) => assert!(err.to_string().contains("cannot stand in"), "{err}"),
        Ok(out) => panic!("a body directive ships after the preamble: {}", out.source),
    }
}

#[test]
fn an_f16_literal_after_a_trailing_dot_is_seen() {
    // (naga rejects a hex f16 literal whatever the enable.)
    for lit in ["1.h", "1.e4h"] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<f16>;\
             @compute @workgroup_size(1) fn main() {{ let a = {lit}; o[0] = a * o[1]; }}"
        );
        let out = run(&src, &Config::default()).unwrap_or_else(|e| panic!("{lit}: {e}"));
        assert!(
            out.source.starts_with("enable f16;") && out.report.bailout.is_none(),
            "{lit}: {}",
            out.source
        );
    }
}

#[test]
fn a_64_bit_shift_by_a_literal_past_32_runs_the_pipeline() {
    let src = "@group(0) @binding(0) var<storage, read_write> sb: array<i64, 4>;\n\
               @compute @workgroup_size(1) fn main() {\n\
                 var one = 1li; var k = 40u; sb[0] = one << 40u; sb[1] = one << k; sb[2] = sb[0] + sb[1]; }";
    let out = run(src, &Config::default()).expect("run failed");
    assert!(
        out.report.bailout.is_none() && out.source.contains("=1099511627776;"),
        "{:?} {}",
        out.report.bailout,
        out.source
    );
}

#[test]
fn a_bodys_directives_ship_under_a_preamble_that_declares_nothing() {
    let config = |preamble: &str| Config {
        preamble: Some(preamble.to_string()),
        ..Config::default()
    };
    let f16 = "enable f16;\n@group(0) @binding(0) var<storage, read_write> o: array<f16>;\n\
               @compute @workgroup_size(1) fn main() { o[0] = o[1] * 2.0h; }";
    for preamble in [
        "diagnostic(off, derivative_uniformity);\n",
        "// a comment\n",
    ] {
        let out = run(f16, &config(preamble)).expect("the body's own enable is valid here");
        assert!(
            out.report.bailout.is_none()
                && out.report.fallback.is_none()
                && out.source.starts_with("enable f16;")
                && !out.source.contains("diagnostic"),
            "{preamble:?}: {:?} {}",
            out.report.bailout,
            out.source
        );
    }
    let diag = "diagnostic(off, derivative_uniformity);\n\
                @group(0) @binding(1) var t: texture_2d<f32>; @group(0) @binding(2) var s: sampler;\n\
                @fragment fn fs(@location(0) uv: vec2f, @location(1) k: f32) -> @location(0) vec4f {\n\
                  var c = vec4f(0.0); if (uv.x > k) { c = textureSample(t, s, uv); } return c; }";
    let out = run(diag, &config("enable f16;\n")).expect("the body's own diagnostic is valid here");
    assert!(
        out.report.bailout.is_none()
            && out.report.fallback.is_none()
            && out
                .source
                .starts_with("diagnostic(off,derivative_uniformity);")
            && !out.source.contains("enable"),
        "{:?} {}",
        out.report.bailout,
        out.source
    );
    // The compacted rung: naga rejects the body, which ships with its enable.
    let rejected = "enable f16;\n@group(0) @binding(0) var<storage, read_write> o: array<i32>;\n\
                    var<private> h: f16;\n\
                    @compute @workgroup_size(1) fn main() { var x = o[0]; let z = 0; o[1] = x / z + i32(h); }";
    let out = run(
        rejected,
        &config("diagnostic(off, derivative_uniformity);\n"),
    )
    .expect("the compacted body keeps its enable");
    assert!(
        out.report.bailout.is_some() && out.source.starts_with("enable f16;"),
        "{:?} {}",
        out.report.bailout,
        out.source
    );
    for src in [f16, rejected] {
        let err = match run(src, &config("const K = 1u;")) {
            Err(err) => err,
            Ok(out) => panic!("a declaring preamble owns them: {}", out.source),
        };
        assert!(err.to_string().contains("preamble"), "{err}");
    }
}

#[test]
fn the_compacted_input_needs_the_preamble_to_enable_its_extensions() {
    let body = "struct V { @builtin(position) p: vec4f }\n\
                struct P { @builtin(point_index) i: u32 }\n\
                struct M { @builtin(vertices) v: array<V, 1>, @builtin(primitives) q: array<P, 1>, \
                @builtin(vertex_count) nv: u32, @builtin(primitive_count) np: u32 }\n\
                var<workgroup> mo: M;\n\
                var<workgroup> h: f16;\n\
                @mesh(mo) @workgroup_size(1) fn ms() {\
                  h = f16(t.x); mo.v[0] = V(t * f32(h)); mo.nv = 1u; mo.np = 1u; }";
    let config = |preamble: String| Config {
        preamble: Some(preamble),
        ..Config::default()
    };
    let pre = "enable wgpu_mesh_shader;\n@group(0) @binding(0) var<uniform> t: vec4f;";
    match run(body, &config(pre.to_string())) {
        Err(err) => assert!(
            err.to_string().contains("the preamble lacks `enable f16;`"),
            "{err}"
        ),
        Ok(out) => panic!("an f16 body ships without `enable f16;`: {}", out.source),
    }
    let out = run(body, &config(format!("enable f16;\n{pre}"))).expect("the preamble enables f16");
    assert!(
        out.report.bailout.is_some() && out.source.contains("h:f16"),
        "{:?}: {}",
        out.report.bailout,
        out.source
    );
}

/// naga requires `enable wgpu_f64;`, which sources written for its older versions lack: one
/// still minifies, and the directive ships wherever the output keeps an f64.
#[test]
fn f64_without_the_enable_minifies_and_ships_the_directive() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<f64>;\n\
               @compute @workgroup_size(1) fn main() { o[0] = o[1] * 2.5lf; }";
    let output = run(src, &Config::default()).expect("run should succeed");
    assert!(
        output.report.bailout.is_none(),
        "{:?}",
        output.report.bailout
    );
    assert!(
        output.source.contains("enable wgpu_f64;"),
        "{}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must re-parse");
}

/// An `lf` literal left in a dead expression pins no device feature on text without an f64.
#[test]
fn dead_f64_ships_no_f64_enable() {
    let src = "enable wgpu_f64;\nconst k: f64 = 2.0lf;\n\
               fn f(x: f64) -> f64 { return x + k; }\n\
               @compute @workgroup_size(1) fn main() { _ = f(6.0lf); }";
    let output = run(src, &Config::default()).expect("run should succeed");
    assert!(!output.source.contains("wgpu_f64"), "{}", output.source);
    io::validate_wgsl_text(&output.source).expect("output must re-parse");
}

const RAY_QUERY_HEADER: &str = "enable wgpu_ray_query;\n\
    @group(0) @binding(0) var acc: acceleration_structure;\n\
    @group(0) @binding(1) var<storage, read_write> o: array<f32>;\n";

fn resets_a_ray_query(module: &naga::Module) -> bool {
    ir::visit::all_functions(module).any(|f| {
        ir::visit::any_statement(&f.body, &mut |s| {
            matches!(
                s,
                naga::Statement::RayQuery {
                    fun: naga::RayQueryFunction::Begin,
                    ..
                }
            )
        })
    })
}

/// A query declared in a loop resets every iteration, which WGSL spells only as that
/// declaration: it stays in the loop, where the re-parse reads the reset again.
#[test]
fn a_ray_query_declared_in_a_loop_is_declared_there() {
    let src = format!(
        "{RAY_QUERY_HEADER}@compute @workgroup_size(1) fn main() {{\n\
           var total = 0.0;\n\
           for (var i = 0u; i < 4u; i++) {{\n\
             var rq: ray_query;\n\
             rayQueryInitialize(&rq, acc,\n\
               RayDesc(0u, 255u, 0.1, 9.0, vec3f(f32(i)), vec3f(1.0)));\n\
             rayQueryProceed(&rq);\n\
             total += rayQueryGetCommittedIntersection(&rq).t;\n\
           }}\n\
           o[0] = total;\n\
         }}"
    );
    let output = run(&src, &Config::default()).expect("run should succeed");
    assert!(
        output.report.bailout.is_none(),
        "{:?}",
        output.report.bailout
    );
    let opened = output.source.find("for(").expect("the loop");
    let declared = output.source.find(":ray_query;").expect("the query");
    assert!(opened < declared, "{}", output.source);
    let reparsed = io::parse_wgsl(&output.source).expect("output must re-parse");
    assert!(resets_a_ray_query(&reparsed), "{}", output.source);
}

/// A helper's query, spliced into the caller's loop, resets as naga lowers one declared there,
/// once: no pass leaves a store naga rejects, nor a second reset beside the helper's own.
#[test]
fn a_ray_query_helper_inlines_into_a_loop() {
    let trace = "var rq: ray_query;\n\
                 rayQueryInitialize(&rq, acc, RayDesc(0u, 255u, 0.1, 9.0, origin, vec3f(1.0)));\n\
                 rayQueryProceed(&rq);\n\
                 t += rayQueryGetCommittedIntersection(&rq).t;";
    for body in [
        trace.to_owned(),
        format!("for (var k = 0u; k < 2u; k++) {{ {trace} }}"),
    ] {
        let src = format!(
            "{RAY_QUERY_HEADER}fn trace(origin: vec3f) -> f32 {{ var t = 0.0; {body} return t; }}\n\
             @compute @workgroup_size(1) fn main() {{\n\
               var total = 0.0;\n\
               for (var i = 0u; i < 4u; i++) {{ total += trace(vec3f(f32(i))); }}\n\
               o[0] = total;\n\
             }}"
        );
        let output = run(&src, &Config::default()).expect("run should succeed");
        assert!(
            output.report.bailout.is_none(),
            "{:?}",
            output.report.bailout
        );
        assert!(
            output.report.pass_reports.iter().all(|p| !p.rolled_back),
            "{:?}",
            output.report.pass_reports
        );
        assert_eq!(output.source.matches("fn ").count(), 1, "{}", output.source);
        assert_eq!(
            output.source.matches(":ray_query;").count(),
            1,
            "{}",
            output.source
        );
        let reparsed = io::parse_wgsl(&output.source).expect("output must re-parse");
        assert!(resets_a_ray_query(&reparsed), "{}", output.source);
    }
}

/// A reset in a loop's `continuing`, written there or spliced in from a helper the `for` update
/// calls, declares its query in that block, which holds its every reference.
#[test]
fn a_ray_query_reset_in_a_continuing_declares_there() {
    let trace = "var rq: ray_query;\n\
                 rayQueryInitialize(&rq, acc, RayDesc(0u, 255u, 0.1, 9.0, origin, vec3f(1.0)));\n\
                 rayQueryProceed(&rq);";
    let main = "@compute @workgroup_size(1) fn main() {\n  var i = 0u;\n";
    for src in [
        format!(
            "{RAY_QUERY_HEADER}fn trace(origin: vec3f) -> u32 {{\n\
               {trace}\n\
               return u32(rayQueryGetCommittedIntersection(&rq).t);\n\
             }}\n\
             {main}\
               for (; i < 4u; i += trace(vec3f(f32(i))) + 1u) {{ o[i] = 1.0; }}\n\
             }}"
        ),
        format!(
            "{RAY_QUERY_HEADER}{main}\
               loop {{\n\
                 if i >= 4u {{ break; }}\n\
                 continuing {{\n\
                   let origin = vec3f(f32(i));\n\
                   {trace}\n\
                   o[i] = rayQueryGetCommittedIntersection(&rq).t;\n\
                   i++;\n\
                 }}\n\
               }}\n\
             }}"
        ),
    ] {
        let output = run(&src, &Config::default()).expect("run should succeed");
        assert!(
            output.report.bailout.is_none(),
            "{:?}",
            output.report.bailout
        );
        assert_eq!(output.source.matches("fn ").count(), 1, "{}", output.source);
        let continuing = output.source.find("continuing{").expect("the block");
        let declared = output.source.find(":ray_query;").expect("the query");
        assert!(continuing < declared, "{}", output.source);
        let reparsed = io::parse_wgsl(&output.source).expect("output must re-parse");
        assert!(resets_a_ray_query(&reparsed), "{}", output.source);
    }
}

/// A reset whose query the loop's `continuing` also reaches, by a statement or by a read, has no
/// declaration to defer to: the input ships compacted.
#[test]
fn a_ray_query_reset_without_a_declaration_site_ships_the_input() {
    for continuing in [
        "rayQueryTerminate(&rq); i++;",
        "o[0] = rayQueryGetCommittedIntersection(&rq).t; i++;",
    ] {
        let src = format!(
            "{RAY_QUERY_HEADER}@compute @workgroup_size(1) fn main() {{\n\
               var i = 0u;\n\
               loop {{\n\
                 if i >= 4u {{ break; }}\n\
                 var rq: ray_query;\n\
                 rayQueryInitialize(&rq, acc,\n\
                   RayDesc(0u, 255u, 0.1, 9.0, vec3f(f32(i)), vec3f(1.0)));\n\
                 rayQueryProceed(&rq);\n\
                 continuing {{ {continuing} }}\n\
               }}\n\
             }}"
        );
        let output = run(&src, &Config::default()).expect("run should succeed");
        let reason = output.report.bailout.as_deref().unwrap_or_default();
        assert!(reason.contains("ray-query reset"), "{reason:?}");
        io::validate_wgsl_text(&output.source).expect("the compacted input must re-parse");
    }
}

/// naga's experimental wgpu-only constructs reach no pass: the input ships compacted, or as it
/// stands around a `debugPrintf` format, whose blanks and slashes are content.
#[test]
fn experimental_wgpu_constructs_ship_the_input() {
    const REORDER: &str =
        "enable wgpu_ray_tracing_pipeline;\nenable wgpu_ray_tracing_invocation_reorder;\n";
    let printf = "enable wgpu_debug_printf;\n@compute @workgroup_size(1) fn main() {\n  \
                  let x = 1.0; // one\n  debugPrintf(\"x = %f // not a comment\", x);\n}";
    let cases = [
        (printf.to_owned(), "debugPrintf", printf),
        (
            format!("{REORDER}@ray_generation fn main() {{ var h: hit_object; }}"),
            "hit object",
            "var h:hit_object;",
        ),
        (
            format!("{REORDER}@ray_generation fn main() {{ reorderThread(1u, 2u); }}"),
            "reorderThread",
            "reorderThread(1u,2u)",
        ),
    ];
    for (src, construct, kept) in cases {
        let output = run(&src, &Config::default()).expect("run should succeed");
        let reason = output.report.bailout.as_deref().unwrap_or_default();
        assert!(reason.contains(construct), "{reason:?}");
        assert!(output.report.pass_reports.is_empty(), "{reason:?}");
        assert!(output.source.contains(kept), "{}", output.source);
        io::validate_wgsl_text(&output.source).expect("the shipped input must re-parse");
    }
}

/// naga folds these builtins through a `let`, so a zero one spliced into a divisor slot would
/// fail the re-parse: the call stays, and the module still minifies.
#[test]
fn a_builtin_naga_folds_stays_out_of_a_divisor_slot() {
    for divisor in [
        "extractBits(a, 0u, 8u)",
        "insertBits(a, 0u, 0u, 8u)",
        "u32(reflect(vec3f(f32(a)), vec3f(0.0, 1.0, 0.0)).x)",
        "u32(faceForward(vec3f(f32(a)), vec3f(0.0, 1.0, 0.0), vec3f(1.0)).x)",
        "u32(refract(vec3f(f32(a)), vec3f(0.0, 1.0, 0.0), 0.5).x)",
    ] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
             fn f(a: u32, x: u32) -> u32 {{ return x / {divisor}; }}\n\
             @compute @workgroup_size(1) fn main() {{ o[0] = f(0u, o[1]); }}"
        );
        let output = run(&src, &Config::default()).expect("run should succeed");
        assert!(
            output.report.bailout.is_none(),
            "{divisor}: {:?}",
            output.report.bailout
        );
        assert_eq!(output.source.matches("fn ").count(), 2, "{}", output.source);
    }
}

/// A `bitcast` is the one mention of its target type: the enable that type needs still ships,
/// from a function body and from an override initializer alike.
#[test]
fn a_bitcast_target_ships_its_enable() {
    let head = "enable f16;\n@group(0) @binding(0) var<storage, read_write> o: array<f32>;\n";
    for rest in [
        "@compute @workgroup_size(1) fn main() { \
         o[0] = f32(bitcast<vec2<f16>>(bitcast<u32>(o[1])).x); }",
        "override k: u32 = 0x3c003c00u;\noverride p: f32 = f32(bitcast<vec2<f16>>(k).x);\n\
         @compute @workgroup_size(1) fn main() { o[0] = p; }",
    ] {
        let output = run(&format!("{head}{rest}"), &Config::default()).expect("run should succeed");
        assert!(
            output.report.bailout.is_none(),
            "{:?}",
            output.report.bailout
        );
        assert!(
            output.source.starts_with("enable f16;"),
            "{}",
            output.source
        );
    }
}

/// A declaring preamble owns the document's directives: an f64 body needs it to enable the
/// extension naga requires.
#[test]
fn an_f64_body_needs_the_preamble_to_enable_wgpu_f64() {
    let body = "@group(0) @binding(1) var<storage, read_write> o: array<f64>;\n\
                @compute @workgroup_size(1) fn main() { o[0] = o[1] * 3.0lf + f64(p.a); }";
    let pre = "struct P { a: f32 }\n@group(0) @binding(0) var<uniform> p: P;";
    let config = |preamble: String| Config {
        preamble: Some(preamble),
        ..Config::default()
    };
    match run(body, &config(pre.to_owned())) {
        Err(err) => assert!(
            err.to_string()
                .contains("the preamble lacks `enable wgpu_f64;`"),
            "{err}"
        ),
        Ok(out) => panic!("an f64 body ships without its enable: {}", out.source),
    }
    let out =
        run(body, &config(format!("enable wgpu_f64;\n{pre}"))).expect("the preamble enables f64");
    assert!(
        out.report.bailout.is_none() && !out.source.contains("enable"),
        "{:?}: {}",
        out.report.bailout,
        out.source
    );
}

/// naga folds no `bitcast`, so a vector one the evaluator cannot compute crosses into a divisor
/// slot as a scalar one does: the generator's binding keeps it runtime.
#[test]
fn a_vector_bitcast_argument_inlines_into_a_divisor_slot_bound() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
               fn h(d: u32) -> u32 { return o[1] / d + o[2] % d; }\n\
               @compute @workgroup_size(1) fn main() {\n\
                 o[0] = h(bitcast<vec2<u32>>(vec2<f32>(1.0, 2.0)).x | 1u);\n\
               }";
    let output = run(src, &Config::default()).expect("run should succeed");
    assert_eq!(output.source.matches("fn ").count(), 1, "{}", output.source);
    assert!(
        output.source.contains("=bitcast<vec2u>(vec2f(1,2)).x|1;"),
        "{}",
        output.source
    );
}

/// naga gives an abstract integer under an unsigned `bitcast` the target's type where tint
/// reinterprets its i32, and a negative value takes no unsigned type: a signed cone that would
/// print abstract spells its own type.
#[test]
fn an_unsigned_bitcast_takes_no_abstract_integer() {
    let src = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
               fn h(a: vec2i) -> vec2u { return bitcast<vec2u>(-a); }\n\
               @compute @workgroup_size(1) fn main() { let w = h(vec2i(1, 2)); o[0] = w.x + w.y; }";
    let output = run(src, &Config::default()).expect("run should succeed");
    assert!(
        output.report.fallback.is_none(),
        "{:?}",
        output.report.fallback
    );
    assert!(
        output.source.contains("bitcast<vec2u>(vec2i(-vec2(1,2)))"),
        "{}",
        output.source
    );
}

/// A `debugPrintf` format is no code: a word in it asks the preamble for no extension.
#[test]
fn a_format_string_is_not_read_as_code() {
    let src = "enable wgpu_debug_printf;\n@compute @workgroup_size(1) fn main() { \
               debugPrintf(\"f16 path took %f at 2h, see a//b\", 1.0); }";
    let config = Config {
        preamble: Some("diagnostic(off, derivative_uniformity);".to_owned()),
        ..Config::default()
    };
    let output = run(src, &config).expect("the string enables nothing");
    assert_eq!(output.source, src);
}

/// A packing `bitcast` keeps its typed operand: `0x3c003c00u` is two `1h` lanes, not an `f32`.
#[test]
fn f16_packing_bitcast_ships_its_operand() {
    let src = "enable f16;\n@group(0) @binding(0) var<storage, read_write> o: vec2<f16>;\n\
               @compute @workgroup_size(1) fn main() { o = bitcast<vec2<f16>>(0x3c003c00u); }";
    let output = run(src, &Config::default()).expect("run should succeed");
    assert!(
        output.source.contains("bitcast<vec2h>(1006648320u)"),
        "{}",
        output.source
    );
    io::validate_wgsl_text(&output.source).expect("output must re-parse");
}

/// A stripped lone directive takes the blank line that closed the beautified directive block.
#[test]
fn stripped_lone_directive_leaves_no_leading_blank_line() {
    let src = "enable wgpu_f64;\nconst k: f64 = 2.0lf;\n\
               @compute @workgroup_size(1) fn main() { _ = k; }";
    let config = Config {
        beautify: true,
        ..Config::default()
    };
    let output = run(src, &config).expect("run should succeed");
    assert!(!output.source.contains("wgpu_f64"), "{}", output.source);
    assert!(!output.source.starts_with('\n'), "{:?}", output.source);
}
