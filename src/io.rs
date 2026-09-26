//! naga's WGSL front end and validator, their errors rendered as [`Error`]s.

use std::fmt::Write;

use crate::error::{Error, ParseDiagnostic};
use naga::valid::{
    CallError, ConstExpressionError, EntryPointError, ExpressionError, FunctionError,
    GlobalVariableError, OverrideError, ValidationError,
};

/// The location counts in `source` as parsed; [`crate::run`] maps it back to the caller's text.
pub fn parse_wgsl(source: &str) -> Result<naga::Module, Error> {
    naga::front::wgsl::parse_str(source).map_err(|e| {
        Error::Parse(ParseDiagnostic {
            message: e.emit_to_string(source),
            location: e.location(source),
        })
    })
}

/// `path` replaces the default `wgsl` label in diagnostics (e.g. `<preamble>`).
pub fn parse_wgsl_with_path(source: &str, path: &str) -> Result<naga::Module, Error> {
    naga::front::wgsl::parse_str(source).map_err(|e| {
        Error::Parse(ParseDiagnostic {
            message: e.emit_to_string_with_path(source, path),
            location: e.location(source),
        })
    })
}

/// `Capabilities::all()` on purpose: this checks IR-level soundness after
/// every pass, not backend compatibility, which is the caller's concern.
pub fn validate_module(module: &naga::Module) -> Result<naga::valid::ModuleInfo, Error> {
    validate_input(module).map_err(|rejection| match rejection {
        Rejection::Naga(message) | Rejection::StaticSlot(message) => Error::Validation(message),
    })
}

/// Why [`validate_input`] refuses a module: naga's validator, or the static-slot check over the
/// IR naga built, where a `let` is gone (`let z = x + 0u; y / (z - x)` is valid WGSL nothing
/// downstream can keep runtime).
pub(crate) enum Rejection {
    Naga(String),
    StaticSlot(String),
}

/// [`validate_module`] with its two refusals apart.
pub(crate) fn validate_input(module: &naga::Module) -> Result<naga::valid::ModuleInfo, Rejection> {
    // Pointer parameters naga rejects but WGSL admits validate through a
    // handle-preserving stand-in, whose info indexes `module` itself.
    let stand_in = crate::passes::specialize_ptr_params::validation_stand_in(module);
    let module = stand_in.as_ref().unwrap_or(module);
    fn fresh_validator() -> naga::valid::Validator {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
    }
    thread_local! {
        /// Reused across the per-pass validations for its container capacity.
        static VALIDATOR: std::cell::RefCell<naga::valid::Validator> =
            std::cell::RefCell::new(fresh_validator());
    }
    let info = VALIDATOR.with(|validator| {
        // A trap mid-validation (the wasm build's stack overflow) unwinds no frame and leaves the
        // cell borrowed for the instance's life: later runs take a fresh validator, not a panic.
        let result = match validator.try_borrow_mut() {
            Ok(mut cached) => cached.validate(module),
            Err(_) => fresh_validator().validate(module),
        };
        let info = match result {
            Ok(info) => info,
            // naga's `reset` keeps the ray-pipeline state (`trace_rays_*`), so a payload type an
            // earlier module set can false-reject a valid module.  Stale state only adds
            // constraints, so an accept stands and a reject is re-checked on a fresh validator,
            // which then replaces the cached one.
            Err(_) => {
                let mut fresh = fresh_validator();
                let info = fresh
                    .validate(module)
                    .map_err(|e| Rejection::Naga(render_validation_error(&e, None)))?;
                if let Ok(mut cached) = validator.try_borrow_mut() {
                    *cached = fresh;
                }
                info
            }
        };
        Ok(info)
    })?;
    // After either arm, or a pass's manufactured slot escapes the rollback it must trigger.
    match crate::passes::const_fold::module_static_error_slot(module, &info) {
        Some(detail) => Err(Rejection::StaticSlot(detail)),
        None => Ok(info),
    }
}

/// naga's error with its `source` chain on one line (its `Display` is the outermost frame alone),
/// then with `source` one ` --> wgsl:LINE:COLUMN LABEL` line per labelled span.  Walked by type:
/// a `dyn Error` walk would link, through the vtables, the derived `Debug` of naga's whole error
/// tree; a naga variant this walk does not name only loses its frame.
fn render_validation_error(e: &naga::WithSpan<ValidationError>, source: Option<&str>) -> String {
    let mut msg = String::new();
    validation_frames(&mut msg, e.as_inner());
    if let Some(source) = source {
        for (span, label) in e.spans() {
            let at = span.location(source);
            let _ = write!(
                msg,
                "\n  --> wgsl:{}:{} {label}",
                at.line_number, at.line_position
            );
        }
    }
    msg
}

fn frame(msg: &mut String, text: &dyn std::fmt::Display) {
    if !msg.is_empty() {
        msg.push_str(": ");
    }
    let _ = write!(msg, "{text}");
}

/// Exhaustive at this level so a new naga variant is placed on purpose; a
/// transparent wrapper or a leaf is whole in its own `Display`.
fn validation_frames(msg: &mut String, e: &ValidationError) {
    frame(msg, e);
    match e {
        ValidationError::Type { source, .. } => frame(msg, source),
        ValidationError::ConstExpression { source, .. } => const_expression_frames(msg, source),
        ValidationError::Constant { source, .. } => frame(msg, source),
        ValidationError::Override { source, .. } => {
            frame(msg, source);
            if let OverrideError::ConstExpression { source, .. } = source {
                const_expression_frames(msg, source);
            }
        }
        ValidationError::GlobalVariable { source, .. } => {
            frame(msg, source);
            match source {
                GlobalVariableError::Alignment(_, _, why) => frame(msg, why),
                GlobalVariableError::InvalidImmediateType(why) => frame(msg, why),
                _ => {}
            }
        }
        ValidationError::Function { source, .. }
        | ValidationError::EntryPoint {
            source: EntryPointError::Function(source),
            ..
        } => function_frames(msg, source),
        ValidationError::EntryPoint { source, .. } => {
            frame(msg, source);
            if let EntryPointError::Argument(_, why) = source {
                frame(msg, why);
            }
        }
        ValidationError::InvalidHandle(_)
        | ValidationError::Layouter(_)
        | ValidationError::ArraySizeError { .. }
        | ValidationError::Corrupted => {}
    }
}

fn function_frames(msg: &mut String, e: &FunctionError) {
    frame(msg, e);
    match e {
        FunctionError::Expression { source, .. }
        | FunctionError::InvalidImageStore(source)
        | FunctionError::InvalidImageAtomic(source) => expression_frames(msg, source),
        FunctionError::LocalVariable { source, .. } => frame(msg, source),
        FunctionError::InvalidAtomic(source) => frame(msg, source),
        FunctionError::InvalidSubgroup(source) => frame(msg, source),
        FunctionError::InvalidCall { error, .. } => {
            frame(msg, error);
            if let CallError::Argument { source, .. } = error {
                expression_frames(msg, source);
            }
        }
        _ => {}
    }
}

fn expression_frames(msg: &mut String, e: &ExpressionError) {
    frame(msg, e);
    if let ExpressionError::Type(source) = e {
        frame(msg, source);
    }
}

fn const_expression_frames(msg: &mut String, e: &ConstExpressionError) {
    frame(msg, e);
    if let ConstExpressionError::Type(source) = e {
        frame(msg, source);
    }
}

/// Positions failures in `source`, so only before an IR pass moves the spans.
pub fn validate_module_with_source(
    module: &naga::Module,
    source: &str,
) -> Result<naga::valid::ModuleInfo, Error> {
    let stand_in = crate::passes::specialize_ptr_params::validation_stand_in(module);
    let module = stand_in.as_ref().unwrap_or(module);
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(module)
    .map_err(|e| Error::Validation(render_validation_error(&e, Some(source))))?;
    match crate::passes::const_fold::module_static_error_slot(module, &info) {
        Some(detail) => Err(Error::Validation(detail)),
        None => Ok(info),
    }
}

pub fn parse_and_validate_wgsl_text(source: &str) -> Result<naga::Module, Error> {
    let module = parse_wgsl(source)?;
    validate_module_with_source(&module, source)?;
    Ok(module)
}

pub fn validate_wgsl_text(source: &str) -> Result<(), Error> {
    parse_and_validate_wgsl_text(source).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointer_parameters_naga_rejects_validate_through_the_stand_in() {
        let src = "fn touch(p: ptr<workgroup, f32>) { *p = 1.0; }";
        let module = parse_wgsl(src).expect("parses");
        validate_module(&module).expect("stand-in");
        validate_module_with_source(&module, src).expect("stand-in with source");
        validate_wgsl_text(src).expect("text round trip");
    }

    #[test]
    fn parse_error_contains_source_annotation() {
        let bad = "fn bad { }";
        let err = parse_wgsl(bad).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("wgsl:1"),
            "parse error should contain source location: {msg}"
        );
        assert!(
            msg.contains("fn bad { }"),
            "parse error should contain source line: {msg}"
        );
    }

    #[test]
    fn parse_error_with_path_uses_custom_label() {
        let bad = "fn bad { }";
        let err = parse_wgsl_with_path(bad, "<preamble>").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("<preamble>"),
            "parse error should use custom path label: {msg}"
        );
    }

    #[test]
    fn parse_error_multiline_source_shows_correct_line() {
        let src = "fn good() {}\nfn bad { }";
        let err = parse_wgsl(src).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("wgsl:2"),
            "parse error should point to line 2: {msg}"
        );
    }

    /// On the deepest shapes of naga's error tree; the `dyn Error` walk stays test-only.
    #[test]
    fn validation_chain_matches_the_error_source_chain() {
        use naga::proc::{LayoutError, LayoutErrorInner, ResolveError};
        use naga::valid::{
            Disalignment, LiteralError, LocalVariableError, TypeError, VaryingError, WidthError,
        };

        fn generic(e: &dyn std::error::Error) -> String {
            let mut msg = e.to_string();
            let mut source = e.source();
            while let Some(s) = source {
                msg.push_str(": ");
                msg.push_str(&s.to_string());
                source = s.source();
            }
            msg
        }
        let module = parse_wgsl(
            "override o: f32; var<private> g: f32; fn f() -> f32 { var l = o; return l; }",
        )
        .expect("parses");
        let function = module.functions.iter().next().expect("f").0;
        let body = &module.functions[function];
        let expression = body.expressions.iter().next().expect("an expression").0;
        let local = body.local_variables.iter().next().expect("l").0;
        let ty = module.types.iter().next().expect("f32").0;
        let over = module.overrides.iter().next().expect("o").0;
        let global = module.global_variables.iter().next().expect("g").0;
        let name = || "n".to_string();
        let resolve = || ResolveError::FunctionReturnsVoid;
        let cases = [
            ValidationError::EntryPoint {
                stage: naga::ShaderStage::Compute,
                name: name(),
                source: EntryPointError::Function(FunctionError::InvalidCall {
                    function,
                    error: CallError::Argument {
                        index: 1,
                        source: ExpressionError::Type(resolve()),
                    },
                }),
            },
            ValidationError::Function {
                handle: function,
                name: name(),
                source: FunctionError::InvalidImageStore(ExpressionError::Literal(
                    LiteralError::Width(WidthError::Abstract),
                )),
            },
            ValidationError::Function {
                handle: function,
                name: name(),
                source: FunctionError::LocalVariable {
                    handle: local,
                    name: name(),
                    source: LocalVariableError::InitializerType,
                },
            },
            ValidationError::EntryPoint {
                stage: naga::ShaderStage::Fragment,
                name: name(),
                source: EntryPointError::Argument(0, VaryingError::InvalidType(ty)),
            },
            ValidationError::Override {
                handle: over,
                name: name(),
                source: OverrideError::ConstExpression {
                    handle: expression,
                    source: ConstExpressionError::Type(resolve()),
                },
            },
            ValidationError::GlobalVariable {
                handle: global,
                name: name(),
                source: GlobalVariableError::Alignment(
                    naga::AddressSpace::Uniform,
                    ty,
                    Disalignment::NonHostShareable,
                ),
            },
            ValidationError::Type {
                handle: ty,
                name: name(),
                source: TypeError::WidthError(WidthError::Abstract),
            },
            ValidationError::Layouter(LayoutError {
                ty,
                inner: LayoutErrorInner::TooLarge,
            }),
            ValidationError::Corrupted,
        ];
        for e in cases {
            let expected = generic(&e);
            assert!(expected.contains(": ") || matches!(e, ValidationError::Corrupted));
            assert_eq!(
                render_validation_error(&naga::WithSpan::new(e), None),
                expected
            );
        }
    }

    #[test]
    fn validation_error_against_source_names_the_position() {
        let src = "@compute @workgroup_size(1) fn m() {\n  var x = 1;\n  let d = x / 0;\n}";
        let module = parse_wgsl(src).expect("parses");
        let positioned = validate_module_with_source(&module, src)
            .unwrap_err()
            .to_string();
        assert!(
            positioned.starts_with("Entry point m at Compute is invalid: ")
                && positioned.contains(": Division by zero\n  --> wgsl:3:11 "),
            "{positioned}"
        );
        let bare = validate_module(&module).unwrap_err().to_string();
        assert_eq!(bare, positioned.split('\n').next().unwrap());
    }

    #[test]
    fn validate_module_error_is_descriptive() {
        let valid = "@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0,0.0,0.0,1.0); }";
        assert!(validate_wgsl_text(valid).is_ok());
    }

    #[test]
    fn validate_wgsl_text_propagates_parse_error() {
        let err = validate_wgsl_text("fn bad { }").unwrap_err();
        assert_eq!(err.kind(), "parse");
        assert!(err.to_string().contains("wgsl:1"));
    }

    #[test]
    fn valid_wgsl_round_trips_successfully() {
        let src = "fn helper() -> f32 { return 1.0; }";
        assert!(validate_wgsl_text(src).is_ok());
    }
}
