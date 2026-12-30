//! Typed compile and render errors for the template engine.

use std::fmt;

/// 1-based source location (byte offset, line, and column) for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    /// 0-based byte offset in the template source.
    pub offset: usize,
    /// 1-based line number.
    pub line: usize,
    /// 1-based column number (in Unicode scalar values).
    pub column: usize,
}

impl Span {
    /// Create a source span from a 0-based byte offset and 1-based line/column.
    #[must_use]
    pub const fn new(offset: usize, line: usize, column: usize) -> Self {
        Self {
            offset,
            line,
            column,
        }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

/// Classification of a template compile or render failure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Lexer or parser syntax error.
    Syntax,
    /// Reference to an undefined variable, attribute, or item where forbidden.
    Undefined,
    /// Operation applied to an incompatible value type.
    Type,
    /// Division or modulo by zero.
    ZeroDivision,
    /// Sequence index out of range.
    Index,
    /// Missing mapping key.
    Key,
    /// Invalid runtime operation or argument.
    InvalidOperation,
    /// Explicit error raised by `raise_exception(message)`.
    Raised(String),
    /// Template source exceeds `Limits::max_template_bytes`.
    TemplateTooLarge,
    /// Render execution exhausted `Limits::max_fuel`.
    OutOfFuel,
    /// AST, call frame, or value nesting exceeded configured depth limits.
    MaxDepthExceeded,
    /// Rendered output exceeded `Limits::max_output_bytes`.
    OutputLimitExceeded,
    /// Another configured resource budget was exceeded.
    LimitExceeded,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax => f.write_str("syntax error"),
            Self::Undefined => f.write_str("undefined value"),
            Self::Type => f.write_str("type error"),
            Self::ZeroDivision => f.write_str("division by zero"),
            Self::Index => f.write_str("index out of range"),
            Self::Key => f.write_str("missing key"),
            Self::InvalidOperation => f.write_str("invalid operation"),
            Self::Raised(msg) => write!(f, "raised exception: {msg}"),
            Self::TemplateTooLarge => f.write_str("template exceeds size limit"),
            Self::OutOfFuel => f.write_str("template render ran out of fuel"),
            Self::MaxDepthExceeded => f.write_str("maximum nesting depth exceeded"),
            Self::OutputLimitExceeded => f.write_str("rendered output exceeds size limit"),
            Self::LimitExceeded => f.write_str("resource limit exceeded"),
        }
    }
}

/// Error returned when compiling or rendering a template fails.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
    message: String,
    span: Option<Span>,
    source: Option<Box<dyn std::error::Error + Send + Sync + 'static>>,
}

impl Error {
    /// Create a new error with the given [`ErrorKind`] and human-readable message.
    #[must_use]
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            span: None,
            source: None,
        }
    }

    /// Create an [`ErrorKind::Raised`] error from a template `raise_exception` call.
    #[must_use]
    pub fn raised(message: impl Into<String>) -> Self {
        let message = message.into();
        Self {
            kind: ErrorKind::Raised(message.clone()),
            message,
            span: None,
            source: None,
        }
    }

    /// Attach a source [`Span`] to this error if one is not already set.
    #[must_use]
    pub fn with_span(mut self, span: Span) -> Self {
        if self.span.is_none() {
            self.span = Some(span);
        }
        self
    }

    /// Attach an underlying causal error.
    #[must_use]
    pub fn with_source<E>(mut self, source: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        self.source = Some(Box::new(source));
        self
    }

    /// Classification of this error.
    #[must_use]
    pub const fn kind(&self) -> &ErrorKind {
        &self.kind
    }

    /// Human-readable error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Optional template source location where the error occurred.
    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        self.span
    }

    /// Return the raised message if this error is [`ErrorKind::Raised`].
    #[must_use]
    pub fn raised_message(&self) -> Option<&str> {
        match &self.kind {
            ErrorKind::Raised(msg) => Some(msg.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() {
            fmt::Display::fmt(&self.kind, f)?;
        } else {
            f.write_str(&self.message)?;
        }
        if let Some(span) = self.span {
            write!(f, " (at {span})")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|err| err as &(dyn std::error::Error + 'static))
    }
}

impl From<fmt::Error> for Error {
    fn from(err: fmt::Error) -> Self {
        Self::new(ErrorKind::InvalidOperation, "formatting failed").with_source(err)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use super::*;

    #[test]
    fn error_displays_message_and_span() {
        let err = Error::new(ErrorKind::Syntax, "unexpected token").with_span(Span::new(12, 3, 5));
        assert_eq!(err.kind(), &ErrorKind::Syntax);
        assert_eq!(err.message(), "unexpected token");
        assert_eq!(err.span(), Some(Span::new(12, 3, 5)));
        assert_eq!(err.to_string(), "unexpected token (at 3:5)");
        assert!(err.source().is_none());
    }

    #[test]
    fn with_span_preserves_first_attached_location() {
        let first = Span::new(4, 1, 5);
        let second = Span::new(20, 2, 10);
        let err = Error::new(ErrorKind::Type, "bad operand")
            .with_span(first)
            .with_span(second);
        assert_eq!(err.span(), Some(first));
    }

    #[test]
    fn raised_error_exposes_message_and_kind() {
        let err = Error::raised("tools must have names");
        assert_eq!(
            err.kind(),
            &ErrorKind::Raised("tools must have names".to_owned())
        );
        assert_eq!(err.raised_message(), Some("tools must have names"));
        assert_eq!(err.to_string(), "tools must have names");
    }

    #[test]
    fn error_keeps_causal_source() {
        let err = Error::from(fmt::Error);
        assert_eq!(err.kind(), &ErrorKind::InvalidOperation);
        assert!(err.source().is_some());
    }

    #[test]
    fn empty_message_falls_back_to_kind_display() {
        let err = Error::new(ErrorKind::OutOfFuel, "");
        assert_eq!(err.to_string(), "template render ran out of fuel");
    }
}
