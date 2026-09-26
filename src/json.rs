//! The JSON documents the CLI prints and the wasm binding parses, one schema for both (its wasm
//! TypeScript declarations document it).  Hand-rolled: the shapes are small and fixed.

use std::collections::BTreeMap;
use std::fmt::{Display, Write};

use crate::Output;
use crate::name_map::NameMap;

/// `{"source","report","nameMap"}`; `nameMap` is `null` iff
/// [`Output::name_map`] is `None`.
pub fn render_output(output: &Output) -> String {
    let report = &output.report;
    let mut out = String::with_capacity(output.source.len() + 1024);
    out.push_str("{\"source\":");
    push_string(&output.source, &mut out);
    let _ = write!(
        out,
        ",\"report\":{{\"inputBytes\":{},\"outputBytes\":{},\"converged\":{},\"sweeps\":{},\"bailout\":",
        report.input_bytes, report.output_bytes, report.converged, report.sweeps
    );
    match &report.bailout {
        None => out.push_str("null"),
        Some(reason) => push_string(reason, &mut out),
    }
    out.push_str(",\"fallback\":");
    match &report.fallback {
        None => out.push_str("null"),
        Some(reason) => push_string(reason, &mut out),
    }
    out.push_str(",\"droppedConstants\":[");
    for (i, name) in report.dropped_constants.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_string(name, &mut out);
    }
    out.push_str("],\"passReports\":[");
    for (i, p) in report.pass_reports.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"passName\":");
        push_string(&p.pass_name, &mut out);
        let _ = write!(
            out,
            ",\"beforeBytes\":{},\"afterBytes\":{},\"changed\":{},\"durationUs\":{},\
             \"validationOk\":{},\"textValidationOk\":{},\"rolledBack\":{}}}",
            opt(p.before_bytes),
            opt(p.after_bytes),
            p.changed,
            p.duration_us,
            p.validation_ok,
            opt(p.text_validation_ok),
            p.rolled_back
        );
    }
    out.push_str("]},\"nameMap\":");
    push_name_map(output.name_map.as_ref(), &mut out);
    out.push('}');
    out
}

/// `{"error":{code,message,line,column}}`, the CLI's `--format json` failure document: `code` is
/// [`crate::error::Error::kind`], `message` the prefix-free [`crate::error::Error::message`] (the
/// wasm binding throws the `Display` text), `line` / `column` `null` without a parse label.
pub fn render_error(err: &crate::error::Error) -> String {
    let mut out = String::from("{\"error\":{\"code\":");
    push_string(err.kind(), &mut out);
    out.push_str(",\"message\":");
    push_string(err.message(), &mut out);
    let loc = err.location();
    let _ = write!(
        out,
        ",\"line\":{},\"column\":{}}}}}",
        opt(loc.map(|l| l.line_number)),
        opt(loc.map(|l| l.line_position))
    );
    out
}

/// The `NameMap` object, or `null`.
pub fn render_name_map(map: Option<&NameMap>) -> String {
    let mut out = String::new();
    push_name_map(map, &mut out);
    out
}

fn push_name_map(map: Option<&NameMap>, out: &mut String) {
    let Some(m) = map else {
        out.push_str("null");
        return;
    };
    out.push('{');
    push_string_map("entryPoints", &m.entry_points, out);
    out.push(',');
    push_string_map("globals", &m.globals, out);
    out.push(',');
    push_string_map("functions", &m.functions, out);
    out.push(',');
    push_string_map("constants", &m.constants, out);
    out.push(',');
    push_string_map("overrides", &m.overrides, out);
    out.push_str(",\"structs\":{");
    for (i, (orig, sr)) in m.structs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_string(orig, out);
        out.push_str(":{\"name\":");
        push_string(&sr.name, out);
        out.push(',');
        push_string_map("members", &sr.members, out);
        out.push('}');
    }
    out.push_str("}}");
}

fn opt<T: Display>(v: Option<T>) -> String {
    v.map_or_else(|| "null".to_string(), |x| x.to_string())
}

fn push_string_map(key: &str, entries: &BTreeMap<String, String>, out: &mut String) {
    push_string(key, out);
    out.push_str(":{");
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_string(k, out);
        out.push(':');
        push_string(v, out);
    }
    out.push('}');
}

/// Escapes only `"`, `\` and control chars (as `\uXXXX`); the rest, non-ASCII included, is
/// copied by span.
fn push_string(s: &str, out: &mut String) {
    out.push('"');
    let mut plain = 0;
    for (i, b) in s.bytes().enumerate() {
        if b >= 0x20 && b != b'"' && b != b'\\' {
            continue;
        }
        out.push_str(&s[plain..i]);
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            _ => {
                let _ = write!(out, "\\u{b:04x}");
            }
        }
        plain = i + 1;
    }
    out.push_str(&s[plain..]);
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn error_document_carries_code_and_position() {
        let Err(err) = crate::run("fn bad { }", &crate::config::Config::default()) else {
            panic!("syntax error must fail");
        };
        let doc = render_error(&err);
        assert!(
            doc.starts_with("{\"error\":{\"code\":\"parse\",\"message\":\""),
            "{doc}"
        );
        assert!(doc.ends_with(",\"line\":1,\"column\":8}}"), "{doc}");
        let doc = render_error(&crate::error::Error::Io("gone".into()));
        assert_eq!(
            doc,
            "{\"error\":{\"code\":\"io\",\"message\":\"gone\",\"line\":null,\"column\":null}}"
        );
    }

    #[test]
    fn strings_escape_quotes_backslashes_and_controls() {
        let mut out = String::new();
        push_string("a\"b\\c\n\t\u{1}\u{2028}", &mut out);
        assert_eq!(out, "\"a\\\"b\\\\c\\u000a\\u0009\\u0001\u{2028}\"");
    }

    #[test]
    fn output_document_has_the_wasm_shape() {
        let output = crate::run(
            "@group(0) @binding(0) var<storage, read_write> data: f32;\n\
             @compute @workgroup_size(1) fn m() { data = 2.0 * 3.0; }",
            &Config::default(),
        )
        .expect("minifies");
        let doc = render_output(&output);
        assert!(doc.starts_with("{\"source\":\""), "{doc}");
        assert!(
            doc.contains(",\"report\":{\"inputBytes\":")
                && doc.contains(
                    ",\"bailout\":null,\"fallback\":null,\"droppedConstants\":[],\
                     \"passReports\":[{\"passName\":\""
                ),
            "{doc}"
        );
        assert!(
            doc.contains("\"nameMap\":{\"entryPoints\":{\"m\":\"m\"},\"globals\":{\"data\":\"")
                && doc.ends_with("}}}"),
            "{doc}"
        );
    }

    #[test]
    fn bailout_document_carries_the_reason_and_no_map() {
        let output = crate::run(
            "@compute @workgroup_size(1) fn m() { var x = 1; let d = x / 0; }",
            &Config::default(),
        )
        .expect("bails out, not Err");
        let doc = render_output(&output);
        assert!(
            doc.contains(",\"bailout\":\"naga rejects the input: "),
            "{doc}"
        );
        assert!(
            doc.ends_with(",\"passReports\":[]},\"nameMap\":null}"),
            "{doc}"
        );
        assert_eq!(render_name_map(None), "null");
    }
}
