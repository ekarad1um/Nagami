use super::*;

#[test]
fn compact_wgsl_text_is_token_safe_and_idempotent() {
    let src = "enable f16;  // trailing comment\n\
                   /* block */ fn  m ( a : f32 , p : ptr<function, f32> ) {\n\
                     let b = a - -a;\n\
                     let c = b / *p;\n\
                   }";
    let compacted = compact_wgsl_text(src);
    assert_eq!(
        compacted,
        "enable f16;fn m(a:f32,p:ptr<function,f32>){let b=a- -a;let c=b/ *p;}"
    );
    assert!(!compacted.contains("--") && !compacted.contains("/*"));
    assert_eq!(compact_wgsl_text(&compacted), compacted);
}

#[test]
fn split_directives_extracts_leading_enables() {
    let src = "enable f16;\nenable subgroups;\nstruct S { x: f32 }\nfn f() {}\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "enable f16;\nenable subgroups;\n");
    assert_eq!(rest, "struct S { x: f32 }\nfn f() {}\n");
}

#[test]
fn split_directives_handles_comments_and_blanks() {
    let src = "// header\n\nenable f16;\n\nstruct S { x: f32 }\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "// header\n\nenable f16;\n\n");
    assert_eq!(rest, "struct S { x: f32 }\n");
}

#[test]
fn split_directives_terminator_scan_ignores_semicolon_in_block_comment() {
    let src = "diagnostic /* a;b */ (off, derivative_uniformity);\n\
                   @fragment fn main() -> @location(0) vec4f { return vec4f(0.); }\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "diagnostic /* a;b */ (off, derivative_uniformity);\n");
    assert!(
        rest.starts_with("@fragment"),
        "body must start at the real declaration, not inside the comment: {rest:?}"
    );
}

#[test]
fn split_directives_terminator_scan_ignores_semicolon_in_line_comment() {
    let src = "enable f16; // trailing ; comment\nstruct S { x: f16 }\n";
    let (dirs, rest) = split_directives(src);
    assert!(dirs.starts_with("enable f16;"));
    assert!(rest.contains("struct S"));
}

#[test]
fn split_directives_no_directives() {
    let src = "struct S { x: f32 }\nfn f() {}\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "");
    assert_eq!(rest, src);
}

#[test]
fn split_directives_diagnostic() {
    let src = "diagnostic(off, derivative_uniformity);\nfn f() {}\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "diagnostic(off, derivative_uniformity);\n");
    assert_eq!(rest, "fn f() {}\n");
}

#[test]
fn split_directives_line_comment_ends_at_vertical_tab() {
    for brk in ["\u{0b}", "\r", "\u{0c}"] {
        let src = format!("//x{brk}diagnostic(off, derivative_uniformity);\nfn f() {{}}\n");
        let (dirs, rest) = split_directives(&src);
        assert!(
            dirs.contains("diagnostic(off, derivative_uniformity);"),
            "directive after a line comment ended by {brk:?} must be hoisted: {dirs:?}"
        );
        assert_eq!(rest, "fn f() {}\n");
    }
}

#[test]
fn has_enable_directive_accepts_line_break_after_keyword() {
    assert!(has_enable_directive("enable\nf16;", "f16"));
    assert!(has_enable_directive("enable\r\nf16;", "f16"));
    assert!(has_enable_directive("enable f16;", "f16"));
    assert!(!has_enable_directive("enablef16;", "f16"));
}

#[test]
fn join_with_newline_inserts_separator_between_fragments() {
    let joined = join_with_newline(&["enable f16;", "enable subgroups;\n", "fn body() {}\n"]);
    assert_eq!(joined, "enable f16;\nenable subgroups;\nfn body() {}\n");
}

#[test]
fn join_with_newline_skips_empty_fragments() {
    let joined = join_with_newline(&["enable f16;\n", "", "fn body() {}\n"]);
    assert_eq!(joined, "enable f16;\nfn body() {}\n");
}

#[test]
fn join_with_newline_keeps_existing_trailing_newline() {
    let joined = join_with_newline(&["enable f16;\n", "fn body() {}\n"]);
    assert_eq!(joined, "enable f16;\nfn body() {}\n");
}

#[test]
fn join_with_newline_preserves_crlf_fragments() {
    let joined = join_with_newline(&["enable f16;\r\n", "fn body() {}\r\n"]);
    assert_eq!(joined, "enable f16;\r\nfn body() {}\r\n");
}

#[test]
fn split_directives_requires() {
    let src = "requires readonly_and_readwrite_storage_textures;\nfn f() {}\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "requires readonly_and_readwrite_storage_textures;\n");
    assert_eq!(rest, "fn f() {}\n");
}

#[test]
fn split_directives_crlf_line_endings() {
    let src = "enable f16;\r\nstruct S { x: f32 }\r\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "enable f16;\r\n");
    assert_eq!(rest, "struct S { x: f32 }\r\n");
}

#[test]
fn split_directives_no_trailing_newline() {
    let src = "enable f16;";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, "enable f16;");
    assert_eq!(rest, "");
}

#[test]
fn split_directives_all_directives() {
    let src = "enable f16;\nrequires something;\n";
    let (dirs, rest) = split_directives(src);
    assert_eq!(dirs, src);
    assert_eq!(rest, "");
}

#[test]
fn split_directives_empty_source() {
    let (dirs, rest) = split_directives("");
    assert_eq!(dirs, "");
    assert_eq!(rest, "");
}

#[test]
fn split_directives_compact_single_line() {
    let src = "enable f16;@group(0)@binding(0)var<storage,read_write>A:f16;\
                   @compute @workgroup_size(1) fn m(){A=1h;}";
    let (dirs, body) = split_directives(src);
    assert_eq!(dirs, "enable f16;");
    assert_eq!(
        body,
        "@group(0)@binding(0)var<storage,read_write>A:f16;\
             @compute @workgroup_size(1) fn m(){A=1h;}"
    );
    let (dirs, body) =
        split_directives("enable f16;enable dual_source_blending;@fragment fn m(){}");
    assert_eq!(dirs, "enable f16;enable dual_source_blending;");
    assert_eq!(body, "@fragment fn m(){}");
}

#[test]
fn split_directives_word_boundary_single_line() {
    assert_eq!(
        split_directives("enablef16;fn m(){}"),
        ("", "enablef16;fn m(){}")
    );
    assert_eq!(
        split_directives("requires_foo();fn m(){}"),
        ("", "requires_foo();fn m(){}")
    );
    assert_eq!(
        split_directives("enable f16;diagnostic_counter_thing fn m(){}"),
        ("enable f16;", "diagnostic_counter_thing fn m(){}")
    );
}

#[test]
fn split_directives_keyword_ends_at_a_comment() {
    assert_eq!(
        split_directives("enable/* c */f16;fn m(){}"),
        ("enable/* c */f16;", "fn m(){}")
    );
    assert_eq!(
        split_directives("diagnostic/**/(off, derivative_uniformity);fn m(){}"),
        ("diagnostic/**/(off, derivative_uniformity);", "fn m(){}")
    );
}

/// Rust's `trim` keeps LRM and RLM, which WGSL counts as blankspace.
#[test]
fn has_enable_directive_trims_wgsl_blankspace() {
    assert!(has_enable_directive("enable\u{200E}f16;", "f16"));
    assert!(has_enable_directive(
        "enable f16,\u{200F}clip_distances\u{200E};",
        "clip_distances"
    ));
}

#[test]
fn token_scans_read_wgsl_identifiers() {
    assert!(!references_f16_token("var<private> éf16: f32;"));
    assert!(!references_f16_token("var<private> f16é: f32;"));
    assert!(references_f16_token("var<private> x: f16\u{200E}= 1h;"));
    assert!(!cleaned_references_whole_token(
        "var<private> ébinding_array: u32;",
        "binding_array"
    ));
    assert!(cleaned_references_whole_token(
        "var t: binding_array<texture_2d<f32>, 2>;",
        "binding_array"
    ));
}

#[test]
fn references_f16_token_ignores_identifiers() {
    assert!(!references_f16_token("var myf16var: i32;"));
    assert!(!references_f16_token("fn f16_test() {}"));
    assert!(references_f16_token("let a = 1.h;"));
    assert!(references_f16_token("let a = 1.e4h;"));
    assert!(references_f16_token("let a = 0x1.p2h;"));
    assert!(!references_f16_token(
        "let a = x.h; let b = a[1].h; let c = s.f1.h;"
    ));
    assert!(!references_f16_token("let x = ff16;"));
}

#[test]
fn references_f16_token_detects_real_use() {
    assert!(references_f16_token("var x: f16 = 1.0h;"));
    assert!(references_f16_token("let v = vec3<f16>(0h);"));
    assert!(references_f16_token("fn f() -> f16 { return 0h; }"));
}

#[test]
fn references_f16_token_detects_aliases_and_suffix() {
    assert!(references_f16_token("var v: vec2h = vec2h(1.0h, 2.0h);"));
    assert!(references_f16_token("let v = vec3h(0h);"));
    assert!(references_f16_token("var m: mat4x4h;"));
    assert!(references_f16_token("let m = mat2x3h();"));
    assert!(references_f16_token("let x = 1.0h + 2.0h;"));
    assert!(references_f16_token("let x = 0h;"));
    assert!(references_f16_token("let x = 1.5e2h;"));
    assert!(references_f16_token("let x = 1.0e-3h;"));
    assert!(references_f16_token("let x = 0x1p2h;"));
    assert!(!references_f16_token("var width: f32; var height: f32;"));
    assert!(!references_f16_token("let mesh = 1.0;"));
    assert!(!references_f16_token("var vec2hh: i32;"));
    assert!(!references_f16_token("let x = 1.0f + 2u + 3;"));
    assert!(!references_f16_token("let x = 1.0e-3;"));
    assert!(!references_f16_token("fn vec2h_helper() {}"));
}

#[test]
fn references_f16_token_ignores_comments() {
    assert!(!references_f16_token("// uses f16 later\nvar x: i32;"));
    assert!(!references_f16_token("/* f16 */ var x: i32;"));
    assert!(!references_f16_token(
        "/* multiline\n   f16\n */\nvar x: i32;"
    ));
}

#[test]
fn references_f16_token_ignores_nested_block_comments() {
    assert!(!references_f16_token(
        "/* outer /* inner */ f16 still in outer */ var x: i32;"
    ));
    assert!(!references_f16_token(
        "/* /* /* deeply nested */ */ f16 inside */ var x: i32;"
    ));
    assert!(references_f16_token(
        "/* nest /* inner */ done */ var x: f16 = 0h;"
    ));
}

#[test]
fn float_types_referenced_finds_both_types_in_either_order() {
    let scan = |cleaned: &str| {
        let found = float_types_referenced(cleaned);
        (found.f16, found.f64)
    };
    assert_eq!(scan("var a: f64; var b: f16;"), (true, true));
    assert_eq!(scan("var b: f16; var a: f64;"), (true, true));
    assert_eq!(scan("let a = 1.0lf; let b = 2h;"), (true, true));
    assert_eq!(scan("let a = 0x1p2lf;"), (false, true));
    assert_eq!(scan("let a = 1.e4lf;"), (false, true));
    assert_eq!(scan("let a = 2lf;"), (false, true));
    assert_eq!(scan("var v: vec2h;"), (true, false));
    // `lf` and `h` end identifiers too; only a numeric literal's suffix counts.
    assert_eq!(
        scan("let self_lf = halfVec.x; let shelf = 2.0; var myf64: i32;"),
        (false, false)
    );
}

#[test]
fn strip_wgsl_comments_blanks_a_string_literals_content() {
    assert_eq!(
        strip_wgsl_comments("f(\"a // b \\\" /* c\", 1); // d"),
        "f(\"              \", 1);     "
    );
    // Unclosed, it runs to the end, as an unclosed block comment does.
    assert_eq!(strip_wgsl_comments("f(\"a\nb"), "f(\" \n ");
    // A quote inside a comment opens no string.
    assert_eq!(strip_wgsl_comments("a // \"\nb \"c\""), "a     \nb \" \"");
}

#[test]
fn compact_wgsl_text_leaves_text_with_a_string_literal_as_it_stands() {
    let src = "fn f() {\n  debugPrintf(\"a  //  b\", 1); // c\n}";
    assert_eq!(compact_wgsl_text(src), src);
    // A quote inside a comment opens no string.
    assert_eq!(
        compact_wgsl_text("fn f() { } // a \"quoted\" word"),
        "fn f(){}"
    );
}

#[test]
fn normalize_line_endings_handles_lone_cr() {
    assert_eq!(normalize_line_endings("a\rb\rc"), "a\nb\nc");
    assert_eq!(normalize_line_endings("a\r\nb\r\nc"), "a\r\nb\r\nc");
    assert_eq!(normalize_line_endings("a\rb\r\nc\nd"), "a\nb\r\nc\nd");
    assert_eq!(normalize_line_endings("a\nb\nc"), "a\nb\nc");
    assert_eq!(normalize_line_endings("α\rβ\r\nγ"), "α\nβ\r\nγ");
}

#[test]
fn has_enable_f16_directive_matches_canonical() {
    assert!(has_enable_f16_directive("enable f16;\n"));
    assert!(has_enable_f16_directive("enable f16;"));
}

#[test]
fn has_enable_f16_directive_matches_extra_whitespace() {
    assert!(has_enable_f16_directive("enable  f16;\n"));
    assert!(has_enable_f16_directive("enable\tf16;\n"));
    assert!(has_enable_f16_directive("enable f16 ;\n"));
}

#[test]
fn has_enable_f16_directive_rejects_commented_out() {
    assert!(!has_enable_f16_directive("// enable f16;"));
    assert!(!has_enable_f16_directive("/* enable f16; */"));
}

#[test]
fn has_enable_f16_directive_rejects_non_directive() {
    assert!(!has_enable_f16_directive("var enable_f16: bool;"));
    assert!(!has_enable_f16_directive("fn enable() {} // f16"));
}

#[test]
fn has_enable_f16_directive_matches_comma_separated_list() {
    assert!(has_enable_f16_directive("enable f16, clip_distances;\n"));
    assert!(has_enable_f16_directive("enable clip_distances, f16;\n"));
    assert!(has_enable_f16_directive(
        "enable dual_source_blending , f16 ;"
    ));
    assert!(!has_enable_f16_directive(
        "enable clip_distances, dual_source_blending;"
    ));
}

#[test]
fn has_enable_f16_directive_matches_second_directive_on_same_line() {
    assert!(has_enable_f16_directive(
        "enable dual_source_blending; enable f16;"
    ));
    assert!(has_enable_f16_directive(
        "enable clip_distances; enable f16, subgroups;"
    ));
    assert!(has_enable_f16_directive(
        "enable dual_source_blending;\nenable f16;\nstruct S { x: f32 }"
    ));
    assert!(!has_enable_f16_directive(
        "enable dual_source_blending; enable clip_distances;"
    ));
}

#[test]
fn split_directives_recognizes_paren_diagnostic() {
    let source = "diagnostic(off, derivative_uniformity);\nfn main(){}\n";
    let (dirs, body) = split_directives(source);
    assert_eq!(dirs, "diagnostic(off, derivative_uniformity);\n");
    assert_eq!(body, "fn main(){}\n");
}

#[test]
fn split_directives_recognizes_space_diagnostic() {
    let source = "diagnostic (off, derivative_uniformity);\nfn main(){}\n";
    let (dirs, body) = split_directives(source);
    assert_eq!(dirs, "diagnostic (off, derivative_uniformity);\n");
    assert_eq!(body, "fn main(){}\n");
}

#[test]
fn split_directives_does_not_capture_diagnostic_prefixed_identifier() {
    let source = "diagnostic_counter_alias\nfn main(){}\n";
    let (dirs, body) = split_directives(source);
    assert_eq!(
        dirs, "",
        "identifier starting with 'diagnostic' must not be treated as a directive"
    );
    assert_eq!(body, source);
}

#[test]
fn requires_entry_spans_blank_the_directive_or_one_entry() {
    let ext = "unrestricted_pointer_parameters";
    let blank = |src: &str| -> String {
        let mut out = src.to_string();
        for span in requires_entry_spans(src, &|e| e == ext) {
            out.replace_range(span.clone(), &" ".repeat(span.len()));
        }
        out
    };
    // Sole entry: the whole directive goes, `;` and a trailing comma included.
    assert_eq!(
        blank("requires unrestricted_pointer_parameters;\nfn f() {}\n"),
        format!("{}\nfn f() {{}}\n", " ".repeat(41))
    );
    assert_eq!(
        blank("requires unrestricted_pointer_parameters,;"),
        " ".repeat(42)
    );
    // Listed with others: through to the next entry, or from the previous one to the `;`.
    assert_eq!(
        blank("requires unrestricted_pointer_parameters, pointer_composite_access;"),
        format!("requires {}pointer_composite_access;", " ".repeat(33))
    );
    assert_eq!(
        blank("requires pointer_composite_access, unrestricted_pointer_parameters;"),
        format!("requires pointer_composite_access{};", " ".repeat(33))
    );
    assert_eq!(
        blank("requires pointer_composite_access, unrestricted_pointer_parameters,;"),
        format!("requires pointer_composite_access{};", " ".repeat(34))
    );
    assert!(
        requires_entry_spans("requires unrestricted_pointer_parameters_v2;", &|e| e
            == ext)
        .is_empty()
    );
    assert!(
        requires_entry_spans(
            "fn f() {}\nrequires unrestricted_pointer_parameters;",
            &|e| { e == ext }
        )
        .is_empty()
    );
}

#[test]
fn vertical_tab_separates_a_directive_keyword() {
    for sep in ['\u{0B}', '\u{0C}', ' ', '\t', '\n'] {
        let src = format!("enable{sep}f16;");
        assert!(
            cleaned_has_enable_directive(&src, "f16"),
            "separator {:?} must delimit the keyword",
            sep
        );
        assert_eq!(
            split_directives(&src).0,
            src,
            "separator {:?} must keep the directive in the prefix",
            sep
        );
    }
    assert!(!cleaned_has_enable_directive("enablef16;", "f16"));
}

#[test]
fn vertical_tab_separates_a_requires_entry() {
    let src = "requires\u{0B}unrestricted_pointer_parameters;";
    assert_eq!(
        requires_entry_spans(src, &|e| e == "unrestricted_pointer_parameters").len(),
        1
    );
}

#[test]
fn split_directives_skips_non_ascii_blankspace() {
    let src = "\u{2028}enable f16;\nfn f() {}\n";
    let (dirs, rest) = split_directives(src);
    assert!(dirs.contains("enable f16;"), "{dirs:?}");
    assert_eq!(rest, "fn f() {}\n");
}

/// Each depth checked against tint's accept / reject boundary on its shape.
#[test]
fn statement_depth_counts_as_tint_does() {
    for (body, depth) in [
        ("x = 1;", 2),
        ("if c { x = 1; }", 4),
        ("if a {} else if b { x = 1; }", 5),
        ("if a {} else { if b { x = 1; } }", 6),
        ("if a {} else if b {} else if c {} else { x = 1; }", 6),
        ("loop { x = 1; continuing { break if c; } }", 5),
        ("for (var i = 0; i < 2; i++) { x = 1; }", 4),
        ("while c { x = 1; }", 4),
        ("switch x { case 1: { y = 1; } default {} }", 5),
        ("{ { x = 1; } }", 4),
        ("/* { { { */ x = 1; // }\n", 2),
    ] {
        let src = format!("struct S {{ a: f32 }} fn f() {{ {body} }}");
        assert_eq!(statement_depth(&src), depth, "{body}");
    }
    let nested = |n: usize| {
        format!(
            "fn f() {{ {}x = 1;{} }}",
            "if c { ".repeat(n),
            " }".repeat(n)
        )
    };
    // tint accepts 62 nested `if`s and rejects 63.
    assert!(statement_depth(&nested(62)) <= TINT_MAX_STATEMENT_DEPTH);
    assert!(statement_depth(&nested(63)) > TINT_MAX_STATEMENT_DEPTH);
}

#[test]
fn a_break_if_opens_no_body() {
    let nested = |n: usize| {
        let mut body = String::from("x = 1;");
        for _ in 0..n {
            body = format!("loop {{ {body} continuing {{ break if c; }} }}");
        }
        format!("fn f() {{ {body} }}")
    };
    // Each loop adds its statement and its body; the innermost `break if`
    // sits one below the innermost body's statements.
    assert_eq!(statement_depth(&nested(1)), 5);
    assert_eq!(statement_depth(&nested(40)), 2 + 2 * 40 + 1);
    for tail in ["if a { x = 1; }", "if a {} else if b { x = 1; }"] {
        let src = format!("fn f() {{ loop {{ continuing {{ break if c; }} }} {tail} }}");
        assert_eq!(statement_depth(&src), 5, "{tail}");
    }
    let src = "fn f() { loop { continuing { break if c; } } } struct S { a: f32 }";
    assert_eq!(statement_depth(src), 5);
}

#[test]
fn statement_depth_reads_identifiers_and_blankspace_as_wgsl_does() {
    assert_eq!(statement_depth("fn f() { let éif = 1; { } }"), 2);
    assert_eq!(statement_depth("fn f() { let ifé = 1; { } }"), 2);
    for sep in ["\u{0B}", "\u{85}", "\u{2028}"] {
        let src = format!("fn f() {{ if a {{}}{sep}else{sep}if b {{ x = 1; }} }}");
        assert_eq!(statement_depth(&src), 5, "{sep:?}");
    }
}

/// Each depth checked against the `tint` binary's accept / reject boundary on its shape.
#[test]
fn parse_depth_counts_as_tint_does() {
    for (body, depth) in [
        ("x = 1;", 2),
        ("o[1] = sin(sin(x));", 4),
        ("o[1] = -(-x);", 5),
        ("return -x;", 3),
        ("x = a - -b;", 3),
        ("o[1] = f32(a && !b);", 4),
        ("let c = a < b && c > d;", 2),
        ("let v = bitcast<vec4<f32>>(x);", 4),
        ("*p = 1;", 3),
        ("{ { x = 1; } } /* ( ( ( */", 4),
        ("if !c { { x = 1; } }", 4),
        (
            "if u.texture_scale < x { x = 1; } if u.texture_scale < x { x = 1; }",
            3,
        ),
        ("if u.vec2 < x { if u.vec2 < x { x = 1; } }", 4),
        ("let t = texture_scale < 1; let n = 1 > x;", 2),
    ] {
        let src = format!("fn f() {{ {body} }}");
        assert_eq!(parse_depth(&src), depth, "{body}");
    }
    let nested = |blocks: usize, calls: usize, negations: usize| {
        format!(
            "fn f() {{ {}o[1] = {}{}x{};{} }}",
            "{ ".repeat(blocks),
            "sin(".repeat(calls),
            "-".repeat(negations),
            ")".repeat(calls),
            " }".repeat(blocks)
        )
    };
    // tint accepts 26 nested calls inside 100 blocks and rejects 27, and a
    // statement of 126 negations but not 127.
    assert!(parse_depth(&nested(100, 26, 0)) <= TINT_MAX_PARSE_DEPTH);
    assert!(parse_depth(&nested(100, 27, 0)) > TINT_MAX_PARSE_DEPTH);
    assert!(parse_depth(&nested(0, 0, 126)) <= TINT_MAX_PARSE_DEPTH);
    assert!(parse_depth(&nested(0, 0, 127)) > TINT_MAX_PARSE_DEPTH);
}

#[test]
fn module_const_names_reads_the_module_scope_only() {
    let src = "const A = 1.0; // const NOT_A = 2;\n\
               /* const NOT_B = 3; /* nested */ */\n\
               const B: f32 = 2.0;\n\
               struct S { a: f32 }\n\
               const_assert A < 2.0;\n\
               fn f() -> f32 { const LOCAL = 3.0; return LOCAL + A; }\n\
               const\u{2028}Ñame = vec3(1.0);\n";
    assert_eq!(module_const_names(src), ["A", "B", "Ñame"]);
}
