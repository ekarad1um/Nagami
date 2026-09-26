//! The error type of [`crate::run`] and [`crate::run_module`].

use std::fmt::{Display, Formatter};

/// A minification failure.  [`Display`] is stable public surface, parsed verbatim downstream:
/// `Parse` and `Validation` print their message bare, `Emit` and `Io` as `emit error: {msg}` and
/// `I/O error: {msg}`.
#[derive(Debug)]
pub enum Error {
    /// naga could not parse the source or the preamble.
    Parse(ParseDiagnostic),
    /// A module failed validation or a check, or a pass broke it.  A naga validation error is its
    /// chain on one line, then, where a text was checked, one ` --> wgsl:LINE:COLUMN LABEL` line
    /// per labelled span.
    Validation(String),
    /// No valid text could be written: a writer failed, or the preamble cannot take the body.
    Emit(String),
    /// A filesystem or I/O operation failed.
    Io(String),
}

/// A parse failure.
#[derive(Debug)]
pub struct ParseDiagnostic {
    /// naga's codespan rendering (`error: ...`, the source quoted) of the text it parsed, whose
    /// line numbers count the lines [`crate::run`] adds (injected directives, a preamble): show
    /// `location` instead.
    pub message: String,
    /// 1-based line and byte column of the first label in the text passed to [`crate::run`];
    /// `None` without a label or for one in injected or preamble text.  A preamble failing on its
    /// own (labelled `<preamble>`) counts in the preamble as preprocessed, injected lines included.
    pub location: Option<naga::SourceLocation>,
}

impl Error {
    /// A parse error's [`ParseDiagnostic::location`].
    pub fn location(&self) -> Option<naga::SourceLocation> {
        match self {
            Error::Parse(d) => d.location,
            _ => None,
        }
    }

    /// Stable category label: `parse`, `validation`, `emit` or `io`.
    pub fn kind(&self) -> &'static str {
        match self {
            Error::Parse(_) => "parse",
            Error::Validation(_) => "validation",
            Error::Emit(_) => "emit",
            Error::Io(_) => "io",
        }
    }

    /// Inner message without the category prefix that [`Display`] may add.
    pub fn message(&self) -> &str {
        match self {
            Error::Parse(d) => &d.message,
            Error::Validation(m) | Error::Emit(m) | Error::Io(m) => m,
        }
    }
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Parse(d) => f.write_str(&d.message),
            Error::Validation(msg) => f.write_str(msg),
            Error::Emit(msg) => write!(f, "emit error: {msg}"),
            Error::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_and_kind_snapshot() {
        let cases = [
            (
                Error::Parse(ParseDiagnostic {
                    message: "X".into(),
                    location: None,
                }),
                "X",
                "parse",
            ),
            (Error::Validation("X".into()), "X", "validation"),
            (Error::Emit("X".into()), "emit error: X", "emit"),
            (Error::Io("X".into()), "I/O error: X", "io"),
        ];
        for (err, display, kind) in cases {
            assert_eq!(err.to_string(), display);
            assert_eq!(err.kind(), kind);
            assert_eq!(err.message(), "X");
        }
    }

    #[test]
    fn from_io_error() {
        let e = Error::from(std::io::Error::new(std::io::ErrorKind::NotFound, "gone"));
        assert_eq!(e.kind(), "io");
        assert!(e.message().contains("gone"));
        let _: &dyn std::error::Error = &e;
    }
}
