//! Compile-time and render-time resource budgets for untrusted templates.

use crate::error::{
    Error,
    ErrorKind,
};

/// Default maximum template source size in bytes (`256 KiB`).
pub const DEFAULT_MAX_TEMPLATE_BYTES: usize = 256 * 1024;

/// Default per-render VM instruction fuel budget (`100_000_000`).
pub const DEFAULT_MAX_FUEL: u64 = 100_000_000;

/// Default maximum parser AST nesting depth.
pub const DEFAULT_MAX_AST_DEPTH: usize = 128;

/// Default maximum runtime call and frame nesting depth.
pub const DEFAULT_MAX_CALL_DEPTH: usize = 128;

/// Default maximum value nesting depth for formatting and JSON serialization.
pub const DEFAULT_MAX_NESTING_DEPTH: usize = 128;

/// Default maximum rendered output buffer size in bytes (`100_000_000`).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 100_000_000;

/// Default maximum pad width or indentation parameter for helpers (`1024`).
pub const DEFAULT_MAX_WIDTH: usize = 1024;

/// Default maximum sum of decimal digit runs in a `str.format` / `| format` string (`1 << 20`).
pub const DEFAULT_MAX_FORMAT_NUMBER_SUM: usize = 1 << 20;

/// Default maximum numeric precision allowed in a format specifier (`u16::MAX - 3`).
pub const DEFAULT_MAX_FORMAT_PRECISION: usize = u16::MAX as usize - 3;

/// Default maximum size in bytes produced by string or sequence repetition (`100_000_000`).
pub const DEFAULT_MAX_REPEATED_BYTES: usize = 100_000_000;

/// Compile-time and render-time resource budgets protecting against adversarial templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum template source length in bytes.
    pub max_template_bytes: usize,
    /// Maximum VM instructions executed in a single render.
    pub max_fuel: u64,
    /// Maximum AST nesting depth during parsing.
    pub max_ast_depth: usize,
    /// Maximum runtime call, macro, and loop-frame nesting depth.
    pub max_call_depth: usize,
    /// Maximum container nesting depth during formatting and serialization.
    pub max_nesting_depth: usize,
    /// Maximum rendered output buffer size in bytes.
    pub max_output_bytes: usize,
    /// Maximum pad width, indentation, or chunk count for helper filters/functions.
    pub max_width: usize,
    /// Maximum sum of decimal digit runs allowed in a format string.
    pub max_format_number_sum: usize,
    /// Maximum numeric precision allowed in a format specifier.
    pub max_format_precision: usize,
    /// Maximum size in bytes produced by string or sequence repetition (`*`).
    pub max_repeated_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_template_bytes: DEFAULT_MAX_TEMPLATE_BYTES,
            max_fuel: DEFAULT_MAX_FUEL,
            max_ast_depth: DEFAULT_MAX_AST_DEPTH,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            max_nesting_depth: DEFAULT_MAX_NESTING_DEPTH,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_width: DEFAULT_MAX_WIDTH,
            max_format_number_sum: DEFAULT_MAX_FORMAT_NUMBER_SUM,
            max_format_precision: DEFAULT_MAX_FORMAT_PRECISION,
            max_repeated_bytes: DEFAULT_MAX_REPEATED_BYTES,
        }
    }
}

impl Limits {
    /// Reject a template source whose byte length exceeds [`Self::max_template_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::TemplateTooLarge`] if `bytes > self.max_template_bytes`.
    pub fn check_template_bytes(&self, bytes: usize) -> Result<(), Error> {
        if bytes > self.max_template_bytes {
            return Err(Error::new(
                ErrorKind::TemplateTooLarge,
                format!(
                    "template is {bytes} bytes; the limit is {} bytes",
                    self.max_template_bytes
                ),
            ));
        }
        Ok(())
    }

    /// Reject an AST depth that reaches or exceeds [`Self::max_ast_depth`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`] if `depth >= self.max_ast_depth`.
    pub fn check_ast_depth(&self, depth: usize) -> Result<(), Error> {
        if depth >= self.max_ast_depth {
            return Err(Error::new(
                ErrorKind::MaxDepthExceeded,
                format!(
                    "template AST depth {depth} exceeds the limit of {}",
                    self.max_ast_depth
                ),
            ));
        }
        Ok(())
    }

    /// Reject a runtime call depth that reaches or exceeds [`Self::max_call_depth`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`] if `depth >= self.max_call_depth`.
    pub fn check_call_depth(&self, depth: usize) -> Result<(), Error> {
        if depth >= self.max_call_depth {
            return Err(Error::new(
                ErrorKind::MaxDepthExceeded,
                format!(
                    "call depth {depth} exceeds the limit of {}",
                    self.max_call_depth
                ),
            ));
        }
        Ok(())
    }

    /// Reject a value nesting depth that reaches or exceeds [`Self::max_nesting_depth`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`] if `depth >= self.max_nesting_depth`.
    pub fn check_nesting_depth(&self, depth: usize) -> Result<(), Error> {
        if depth >= self.max_nesting_depth {
            return Err(Error::new(
                ErrorKind::MaxDepthExceeded,
                format!(
                    "value is nested more than {} levels deep",
                    self.max_nesting_depth
                ),
            ));
        }
        Ok(())
    }

    /// Reject a rendered output byte length exceeding [`Self::max_output_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::OutputLimitExceeded`] if `bytes > self.max_output_bytes`.
    pub fn check_output_bytes(&self, bytes: usize) -> Result<(), Error> {
        if bytes > self.max_output_bytes {
            return Err(Error::new(
                ErrorKind::OutputLimitExceeded,
                format!(
                    "rendered output of {bytes} bytes exceeds the limit of {} bytes",
                    self.max_output_bytes
                ),
            ));
        }
        Ok(())
    }

    /// Reject a helper width or count exceeding [`Self::max_width`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::LimitExceeded`] if `width > self.max_width`.
    pub fn check_width(&self, context: &str, width: usize) -> Result<(), Error> {
        if width > self.max_width {
            return Err(Error::new(
                ErrorKind::LimitExceeded,
                format!("{context}: {width} exceeds the limit of {}", self.max_width),
            ));
        }
        Ok(())
    }

    /// Reject a format-string digit-run sum exceeding [`Self::max_format_number_sum`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::LimitExceeded`] if `sum > self.max_format_number_sum`.
    pub fn check_format_number_sum(&self, context: &str, sum: usize) -> Result<(), Error> {
        if sum > self.max_format_number_sum {
            return Err(Error::new(
                ErrorKind::LimitExceeded,
                format!(
                    "{context}: format width sum {sum} exceeds the limit of {}",
                    self.max_format_number_sum
                ),
            ));
        }
        Ok(())
    }

    /// Reject a numeric precision exceeding [`Self::max_format_precision`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::LimitExceeded`] if `precision > self.max_format_precision`.
    pub fn check_format_precision(&self, context: &str, precision: usize) -> Result<(), Error> {
        if precision > self.max_format_precision {
            return Err(Error::new(
                ErrorKind::LimitExceeded,
                format!(
                    "{context}: precision {precision} exceeds the limit of {}",
                    self.max_format_precision
                ),
            ));
        }
        Ok(())
    }

    /// Reject a repetition size exceeding [`Self::max_repeated_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::LimitExceeded`] if `bytes > self.max_repeated_bytes`.
    pub fn check_repeated_bytes(&self, bytes: usize) -> Result<(), Error> {
        if bytes > self.max_repeated_bytes {
            return Err(Error::new(
                ErrorKind::LimitExceeded,
                format!(
                    "repetition of {bytes} bytes exceeds the limit of {} bytes",
                    self.max_repeated_bytes
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_limits_match_expected_budgets() {
        let limits = Limits::default();
        assert_eq!(limits.max_template_bytes, 256 * 1024);
        assert_eq!(limits.max_fuel, 100_000_000);
        assert_eq!(limits.max_ast_depth, 128);
        assert_eq!(limits.max_call_depth, 128);
        assert_eq!(limits.max_nesting_depth, 128);
        assert_eq!(limits.max_output_bytes, 100_000_000);
        assert_eq!(limits.max_width, 1024);
        assert_eq!(limits.max_format_number_sum, 1 << 20);
        assert_eq!(limits.max_format_precision, u16::MAX as usize - 3);
        assert_eq!(limits.max_repeated_bytes, 100_000_000);
    }

    #[test]
    fn limit_checks_allow_boundary_and_reject_overflow() {
        let limits = Limits::default();

        assert!(
            limits
                .check_template_bytes(limits.max_template_bytes)
                .is_ok()
        );
        assert_eq!(
            limits
                .check_template_bytes(limits.max_template_bytes + 1)
                .unwrap_err()
                .kind(),
            &ErrorKind::TemplateTooLarge
        );

        assert!(limits.check_ast_depth(limits.max_ast_depth - 1).is_ok());
        assert_eq!(
            limits
                .check_ast_depth(limits.max_ast_depth)
                .unwrap_err()
                .kind(),
            &ErrorKind::MaxDepthExceeded
        );

        assert!(limits.check_call_depth(limits.max_call_depth - 1).is_ok());
        assert_eq!(
            limits
                .check_call_depth(limits.max_call_depth)
                .unwrap_err()
                .kind(),
            &ErrorKind::MaxDepthExceeded
        );

        assert!(
            limits
                .check_nesting_depth(limits.max_nesting_depth - 1)
                .is_ok()
        );
        assert_eq!(
            limits
                .check_nesting_depth(limits.max_nesting_depth)
                .unwrap_err()
                .kind(),
            &ErrorKind::MaxDepthExceeded
        );

        assert!(limits.check_output_bytes(limits.max_output_bytes).is_ok());
        assert_eq!(
            limits
                .check_output_bytes(limits.max_output_bytes + 1)
                .unwrap_err()
                .kind(),
            &ErrorKind::OutputLimitExceeded
        );

        assert!(limits.check_width("center", limits.max_width).is_ok());
        assert_eq!(
            limits
                .check_width("center", limits.max_width + 1)
                .unwrap_err()
                .kind(),
            &ErrorKind::LimitExceeded
        );

        assert!(
            limits
                .check_format_number_sum("format", limits.max_format_number_sum)
                .is_ok()
        );
        assert_eq!(
            limits
                .check_format_number_sum("format", limits.max_format_number_sum + 1)
                .unwrap_err()
                .kind(),
            &ErrorKind::LimitExceeded
        );

        assert!(
            limits
                .check_format_precision("format", limits.max_format_precision)
                .is_ok()
        );
        assert_eq!(
            limits
                .check_format_precision("format", limits.max_format_precision + 1)
                .unwrap_err()
                .kind(),
            &ErrorKind::LimitExceeded
        );

        assert!(
            limits
                .check_repeated_bytes(limits.max_repeated_bytes)
                .is_ok()
        );
        assert_eq!(
            limits
                .check_repeated_bytes(limits.max_repeated_bytes + 1)
                .unwrap_err()
                .kind(),
            &ErrorKind::LimitExceeded
        );
    }
}
