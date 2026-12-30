//! Python 3 string formatting (`str.format`, printf `%` operator, and Jinja2
//! `| format` filter).

pub mod printf;
pub mod str_format;

use std::fmt::Write;

pub use printf::{
    filter_format,
    format_printf,
};
pub use str_format::format_str;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::pystr::{
    float_repr,
    py_repr_with_limit,
};
use crate::value::Value;

/// Python `ascii(value)`: `repr(value)` with every non-ASCII code point escaped
/// using `\xXX`, `\uXXXX`, or `\UXXXXXXXX`.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if container nesting reaches
/// `max_nesting_depth`.
pub(crate) fn py_ascii_with_limit(
    value: &Value,
    max_nesting_depth: usize,
) -> Result<String, Error> {
    let repr = py_repr_with_limit(value, max_nesting_depth)?;
    if repr.is_ascii() {
        return Ok(repr);
    }
    let mut out = String::with_capacity(repr.len());
    for c in repr.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let n = u32::from(c);
            if n <= 0xff {
                write!(out, "\\x{n:02x}")
            } else if n <= 0xffff {
                write!(out, "\\u{n:04x}")
            } else {
                write!(out, "\\U{n:08x}")
            }
            .expect("writing to a String cannot fail");
        }
    }
    Ok(out)
}

/// Reject format strings whose sum of decimal digit runs exceeds
/// `limits.max_format_number_sum`.
pub(crate) fn check_format_digit_sum(
    context: &str,
    fmt: &str,
    limits: &Limits,
) -> Result<(), Error> {
    let mut sum: usize = 0;
    let mut current: usize = 0;
    let mut in_run = false;

    for b in fmt.bytes() {
        if b.is_ascii_digit() {
            in_run = true;
            let digit = usize::from(b - b'0');
            current = current.saturating_mul(10).saturating_add(digit);
            if sum.saturating_add(current) > limits.max_format_number_sum {
                return limits.check_format_number_sum(context, sum.saturating_add(current));
            }
        } else if in_run {
            sum = sum.saturating_add(current);
            limits.check_format_number_sum(context, sum)?;
            current = 0;
            in_run = false;
        }
    }
    if in_run {
        sum = sum.saturating_add(current);
        limits.check_format_number_sum(context, sum)?;
    }
    Ok(())
}

/// Append `piece` to `out` while enforcing `limits.max_repeated_bytes`.
pub(crate) fn push_checked(out: &mut String, piece: &str, limits: &Limits) -> Result<(), Error> {
    let next_len = out
        .len()
        .checked_add(piece.len())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "formatted string size overflow"))?;
    limits.check_repeated_bytes(next_len)?;
    out.push_str(piece);
    Ok(())
}

/// Append `count` copies of `ch` to `out` while enforcing `limits.max_repeated_bytes`.
pub(crate) fn push_repeat_checked(
    out: &mut String,
    ch: char,
    count: usize,
    limits: &Limits,
) -> Result<(), Error> {
    if count == 0 {
        return Ok(());
    }
    let added = count
        .checked_mul(ch.len_utf8())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "formatted string size overflow"))?;
    let next_len = out
        .len()
        .checked_add(added)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "formatted string size overflow"))?;
    limits.check_repeated_bytes(next_len)?;
    out.reserve(added);
    for _ in 0..count {
        out.push(ch);
    }
    Ok(())
}

/// Insert `sep` every `group_size` digits from the right into an ASCII digit string.
pub(crate) fn group_digits(digits: &str, sep: char, group_size: usize) -> String {
    if digits.len() <= group_size {
        return digits.to_owned();
    }
    let mut out = String::with_capacity(digits.len() + digits.len() / group_size);
    let rem = digits.len() % group_size;
    let first = if rem == 0 { group_size } else { rem };
    out.push_str(&digits[..first]);
    let mut pos = first;
    while pos < digits.len() {
        out.push(sep);
        out.push_str(&digits[pos..pos + group_size]);
        pos += group_size;
    }
    out
}

/// Zero-pad `digits` (with optional grouping separator) so that
/// `prefix_len + result.len() >= width`, matching Python's `0`-flag behavior
/// (never placing a separator at index 0).
pub(crate) fn zero_pad_grouped(
    digits: &str,
    prefix_len: usize,
    width: usize,
    grouping: Option<(char, usize)>,
) -> String {
    let Some((sep, group_size)) = grouping else {
        let cur_len = prefix_len + digits.len();
        if cur_len >= width {
            return digits.to_owned();
        }
        let pad = width - cur_len;
        let mut out = String::with_capacity(pad + digits.len());
        for _ in 0..pad {
            out.push('0');
        }
        out.push_str(digits);
        return out;
    };

    let grouped = group_digits(digits, sep, group_size);
    if prefix_len + grouped.len() >= width {
        return grouped;
    }

    let target_len = width - prefix_len;
    let mut rev = Vec::with_capacity(target_len + 1);
    let mut digit_count = 0_usize;
    for b in digits.bytes().rev() {
        if digit_count > 0 && digit_count % group_size == 0 {
            rev.push(sep as u8);
        }
        rev.push(b);
        digit_count += 1;
    }
    while rev.len() < target_len {
        if digit_count > 0 && digit_count % group_size == 0 {
            if rev.len() + 1 == target_len {
                // Python does not start a zero-padded grouped number with a separator;
                // it inserts an extra leading '0' before the separator instead.
                rev.push(sep as u8);
                rev.push(b'0');
                break;
            }
            rev.push(sep as u8);
        }
        rev.push(b'0');
        digit_count += 1;
    }
    rev.reverse();
    String::from_utf8(rev).expect("digits and ASCII separators are valid UTF-8")
}

/// Format an unsigned 128-bit integer in binary, octal, decimal, or hex.
pub(crate) fn format_u128_radix(val: u128, radix: u32, uppercase: bool) -> String {
    match radix {
        2 => format!("{val:b}"),
        8 => format!("{val:o}"),
        10 => format!("{val}"),
        16 => {
            if uppercase {
                format!("{val:X}")
            } else {
                format!("{val:x}")
            }
        }
        _ => unreachable!("only bases 2, 8, 10, 16 are supported"),
    }
}

/// Format a non-negative finite `f64` in fixed-point notation (`f`/`F`).
pub(crate) fn format_float_fixed(abs_val: f64, precision: usize, alt: bool) -> String {
    let mut out = format!("{abs_val:.precision$}");
    if alt && precision == 0 && !out.contains('.') {
        out.push('.');
    }
    out
}

/// Format a non-negative finite `f64` in scientific notation (`e`/`E`) with
/// Python's signed, at least 2-digit exponent (`e+00`, `E-05`).
pub(crate) fn format_float_scientific(
    abs_val: f64,
    precision: usize,
    uppercase: bool,
    alt: bool,
) -> String {
    let raw = format!("{abs_val:.precision$e}");
    let Some((mantissa, exp_str)) = raw.split_once('e') else {
        return raw;
    };
    let exp: i32 = exp_str.parse().unwrap_or(0);
    let mut out = String::with_capacity(raw.len() + 4);
    out.push_str(mantissa);
    if alt && precision == 0 && !mantissa.contains('.') {
        out.push('.');
    }
    out.push(if uppercase { 'E' } else { 'e' });
    if exp < 0 {
        out.push('-');
        write!(out, "{:02}", exp.unsigned_abs()).expect("writing to String");
    } else {
        out.push('+');
        write!(out, "{exp:02}").expect("writing to String");
    }
    out
}

/// Format a non-negative finite `f64` in general notation (`g`/`G`).
pub(crate) fn format_float_general(
    abs_val: f64,
    precision: usize,
    uppercase: bool,
    alt: bool,
) -> String {
    let sig = precision.max(1);
    let sci_prec = sig - 1;
    let raw_sci = format!("{abs_val:.sci_prec$e}");
    let Some((mantissa, exp_str)) = raw_sci.split_once('e') else {
        return raw_sci;
    };
    let exp: i32 = exp_str.parse().unwrap_or(0);

    if exp >= -4 && exp < sig as i32 {
        let fixed_prec = (sig as i32 - 1 - exp).max(0) as usize;
        let mut s = format!("{abs_val:.fixed_prec$}");
        if alt {
            if !s.contains('.') {
                s.push('.');
            }
        } else if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    } else {
        let mut mant = mantissa.to_owned();
        if alt {
            if !mant.contains('.') {
                mant.push('.');
            }
        } else if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        mant.push(if uppercase { 'E' } else { 'e' });
        if exp < 0 {
            mant.push('-');
            write!(mant, "{:02}", exp.unsigned_abs()).expect("writing to String");
        } else {
            mant.push('+');
            write!(mant, "{exp:02}").expect("writing to String");
        }
        mant
    }
}

/// Format a non-negative finite `f64` for `str.format`'s default (unspecified)
/// presentation type.
pub(crate) fn format_float_default(abs_val: f64, precision: Option<usize>, alt: bool) -> String {
    let Some(prec) = precision else {
        let mut s = float_repr(abs_val);
        if alt && !s.contains('.') {
            if let Some(pos) = s.find(['e', 'E']) {
                s.insert(pos, '.');
            } else {
                s.push('.');
            }
        }
        return s;
    };

    // Python's default float format with explicit precision uses fixed-point
    // when `-4 <= exp < max(prec, 1) - 1` and preserves a trailing `.0` in
    // fixed-point mode when all fractional digits are zero.
    let sig = prec.max(1);
    let sci_prec = sig - 1;
    let raw_sci = format!("{abs_val:.sci_prec$e}");
    let Some((mantissa, exp_str)) = raw_sci.split_once('e') else {
        return raw_sci;
    };
    let exp: i32 = exp_str.parse().unwrap_or(0);

    if exp >= -4 && exp < (sig as i32) - 1 {
        let fixed_prec = (sig as i32 - 1 - exp).max(0) as usize;
        let mut s = format!("{abs_val:.fixed_prec$}");
        if !alt && s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.push('0');
            }
        }
        s
    } else {
        let mut mant = mantissa.to_owned();
        if alt {
            if !mant.contains('.') {
                mant.push('.');
            }
        } else if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        mant.push('e');
        if exp < 0 {
            mant.push('-');
            write!(mant, "{:02}", exp.unsigned_abs()).expect("writing to String");
        } else {
            mant.push('+');
            write!(mant, "{exp:02}").expect("writing to String");
        }
        mant
    }
}

/// Return true if a formatted numeric body (without sign) represents zero
/// (used by the `z` flag to coerce `-0.0` to `0.0`).
pub(crate) fn is_formatted_zero(body: &str) -> bool {
    let mantissa = body.split(['e', 'E']).next().unwrap_or(body);
    let mut saw_digit = false;
    for b in mantissa.bytes() {
        if b.is_ascii_digit() {
            saw_digit = true;
            if b != b'0' {
                return false;
            }
        }
    }
    saw_digit
}

/// Apply optional grouping to the integer part of a formatted float string
/// (before `.`, `e`, `E`, or `%`).
pub(crate) fn group_float_body(body: &str, sep: char) -> String {
    let int_end = body.find(['.', 'e', 'E', '%']).unwrap_or(body.len());
    let (int_part, rest) = body.split_at(int_end);
    if int_part.len() <= 3 {
        return body.to_owned();
    }
    let grouped = group_digits(int_part, sep, 3);
    let mut out = String::with_capacity(grouped.len() + rest.len());
    out.push_str(&grouped);
    out.push_str(rest);
    out
}

/// Zero-pad a formatted float body (with optional grouping) so that
/// `sign_len + result.len() >= width`.
pub(crate) fn zero_pad_float_body(
    body: &str,
    sign_len: usize,
    width: usize,
    grouping: Option<char>,
) -> String {
    let int_end = body.find(['.', 'e', 'E', '%']).unwrap_or(body.len());
    let (int_part, rest) = body.split_at(int_end);
    let rest_len = rest.len();
    let target_int_width = width.saturating_sub(sign_len + rest_len);
    let padded_int = zero_pad_grouped(int_part, 0, target_int_width, grouping.map(|c| (c, 3)));
    let mut out = String::with_capacity(padded_int.len() + rest_len);
    out.push_str(&padded_int);
    out.push_str(rest);
    out
}

/// Format non-finite floats (`nan`, `inf`) respecting uppercase flag.
pub(crate) fn format_non_finite(f: f64, uppercase: bool) -> &'static str {
    if f.is_nan() {
        if uppercase { "NAN" } else { "nan" }
    } else if uppercase {
        "INF"
    } else {
        "inf"
    }
}

/// Truncate `s` to at most `max_chars` Unicode scalar values.
pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}
