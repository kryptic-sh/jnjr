//! Python 3 printf-style `%` formatting and Jinja2 `| format` filter.

#[cfg(test)]
mod tests;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::format::{
    check_format_digit_sum,
    format_float_fixed,
    format_float_general,
    format_float_scientific,
    format_non_finite,
    format_u128_radix,
    push_checked,
    push_repeat_checked,
    py_ascii_with_limit,
    truncate_chars,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::pystr::{
    py_repr_with_limit,
    py_str_with_limit,
};
use crate::value::Value;

#[derive(Default)]
struct PrintfFlags {
    alt: bool,
    zero_pad: bool,
    left_align: bool,
    space_sign: bool,
    plus_sign: bool,
}

/// Built-in Jinja2 `| format(*args, **kwargs)` filter.
///
/// Mirrors Jinja2's `str(value) % (kwargs or args)`: positional and keyword
/// arguments cannot be combined, and positional arguments are passed as a
/// tuple so `"%s" | format((1, 2))` formats the tuple itself.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidOperation`], [`ErrorKind::Type`],
/// [`ErrorKind::Key`], [`ErrorKind::MaxDepthExceeded`], or
/// [`ErrorKind::LimitExceeded`] on invalid arguments, malformed format
/// strings, or resource-limit violations.
pub fn filter_format(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    if !args.is_empty() && !kwargs.is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "can't handle positional and keyword arguments at the same time",
        ));
    }
    let fmt_str = py_str_with_limit(&value, limits.max_nesting_depth)?;
    if !kwargs.is_empty() {
        format_printf(&fmt_str, &Value::map(kwargs.clone()), limits)
    } else {
        format_printf(&fmt_str, &Value::tuple(args.to_vec()), limits)
    }
}

/// Format `fmt` with `rhs` using Python 3's printf-style `%` operator.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidOperation`], [`ErrorKind::Type`],
/// [`ErrorKind::Key`], [`ErrorKind::MaxDepthExceeded`], or
/// [`ErrorKind::LimitExceeded`] on malformed format strings, argument count
/// mismatches, missing mapping keys, or resource-limit violations.
pub fn format_printf(fmt: &str, rhs: &Value, limits: &Limits) -> Result<Value, Error> {
    check_format_digit_sum("format", fmt, limits)?;

    let single_arg = [rhs.clone()];
    let pos_args: &[Value] = match rhs {
        Value::Tuple(_) | Value::GroupTuple(_) => rhs.as_tuple().unwrap_or(&[]),
        _ => &single_arg,
    };

    let mut out = String::new();
    let bytes = fmt.as_bytes();
    let mut i = 0;
    let mut pos_idx = 0_usize;
    let mut used_mapping = false;
    let mut used_positional = false;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            push_checked(&mut out, &fmt[start..i], limits)?;
            continue;
        }

        i += 1; // consume '%'
        if i >= bytes.len() {
            return Err(Error::new(ErrorKind::InvalidOperation, "incomplete format"));
        }

        // Fast path for literal `%%`.
        if bytes[i] == b'%' {
            push_checked(&mut out, "%", limits)?;
            i += 1;
            continue;
        }

        // Optional mapping key: `%(name)`
        let mut mapping_key: Option<&str> = None;
        if bytes[i] == b'(' {
            i += 1;
            let key_start = i;
            let mut paren_depth = 1_usize;
            while i < bytes.len() && paren_depth > 0 {
                match bytes[i] {
                    b'(' => paren_depth += 1,
                    b')' => paren_depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            if paren_depth != 0 {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "incomplete format key",
                ));
            }
            mapping_key = Some(&fmt[key_start..i - 1]);
            used_mapping = true;
            if used_positional {
                return Err(Error::new(
                    ErrorKind::Type,
                    "not enough arguments for format string",
                ));
            }
            if !matches!(rhs, Value::Map(_)) {
                return Err(Error::new(ErrorKind::Type, "format requires a mapping"));
            }
        }

        // Flags: #, 0, -, ' ', +
        let mut flags = PrintfFlags::default();
        while i < bytes.len() {
            match bytes[i] {
                b'#' => flags.alt = true,
                b'0' => flags.zero_pad = true,
                b'-' => flags.left_align = true,
                b' ' => flags.space_sign = true,
                b'+' => flags.plus_sign = true,
                _ => break,
            }
            i += 1;
        }

        // Width: '*' or digits
        let mut width: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            if used_mapping {
                return Err(Error::new(
                    ErrorKind::Type,
                    "not enough arguments for format string",
                ));
            }
            used_positional = true;
            let w_val = take_pos_arg(pos_args, &mut pos_idx)?;
            let w_int = require_printf_int(w_val, "* wants int")?;
            let w_abs = if w_int < 0 {
                flags.left_align = true;
                w_int.unsigned_abs()
            } else {
                w_int as u128
            };
            let w_usize = usize::try_from(w_abs).map_err(|_| {
                Error::new(
                    ErrorKind::LimitExceeded,
                    "format width exceeds platform limit",
                )
            })?;
            limits.check_width("format width", w_usize)?;
            width = Some(w_usize);
        } else if i < bytes.len() && bytes[i].is_ascii_digit() {
            let mut w = 0_usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                w = w
                    .saturating_mul(10)
                    .saturating_add((bytes[i] - b'0') as usize);
                i += 1;
            }
            limits.check_width("format width", w)?;
            width = Some(w);
        }

        // Precision: '.' followed by '*' or digits
        let mut precision: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                if used_mapping {
                    return Err(Error::new(
                        ErrorKind::Type,
                        "not enough arguments for format string",
                    ));
                }
                used_positional = true;
                let p_val = take_pos_arg(pos_args, &mut pos_idx)?;
                let p_int = require_printf_int(p_val, "* wants int")?;
                let p_usize = if p_int <= 0 {
                    0
                } else {
                    usize::try_from(p_int).map_err(|_| {
                        Error::new(
                            ErrorKind::LimitExceeded,
                            "format precision exceeds platform limit",
                        )
                    })?
                };
                precision = Some(p_usize);
            } else {
                let mut p = 0_usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add((bytes[i] - b'0') as usize);
                    i += 1;
                }
                precision = Some(p);
            }
        }

        // Optional length modifiers (ignored by Python): h, l, L
        while i < bytes.len() && matches!(bytes[i], b'h' | b'l' | b'L') {
            i += 1;
        }

        if i >= bytes.len() {
            return Err(Error::new(ErrorKind::InvalidOperation, "incomplete format"));
        }

        let conv = fmt[i..]
            .chars()
            .next()
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "incomplete format"))?;
        i += conv.len_utf8();

        if conv == '%' {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "unsupported format character '%' with modifiers",
            ));
        }

        let arg = if let Some(key) = mapping_key {
            let Value::Map(map) = rhs else {
                return Err(Error::new(ErrorKind::Type, "format requires a mapping"));
            };
            map.lock()
                .get_str(key)
                .cloned()
                .ok_or_else(|| Error::new(ErrorKind::Key, format!("'{key}'")))?
        } else {
            if used_mapping {
                return Err(Error::new(
                    ErrorKind::Type,
                    "not enough arguments for format string",
                ));
            }
            used_positional = true;
            take_pos_arg(pos_args, &mut pos_idx)?.clone()
        };

        let formatted = format_printf_directive(&arg, conv, &flags, width, precision, limits)?;
        push_checked(&mut out, &formatted, limits)?;
    }

    if !used_mapping && pos_idx < pos_args.len() {
        // Python permits `"hello" % {'a': 1}` (mapping rhs with 0 conversions).
        if !(pos_idx == 0 && matches!(rhs, Value::Map(_))) {
            return Err(Error::new(
                ErrorKind::Type,
                "not all arguments converted during string formatting",
            ));
        }
    }

    Ok(Value::str(out))
}

fn take_pos_arg<'a>(args: &'a [Value], idx: &mut usize) -> Result<&'a Value, Error> {
    let arg = args
        .get(*idx)
        .ok_or_else(|| Error::new(ErrorKind::Type, "not enough arguments for format string"))?;
    *idx += 1;
    Ok(arg)
}

fn require_printf_int(val: &Value, msg: &str) -> Result<i128, Error> {
    val.as_int_coerced()
        .ok_or_else(|| Error::new(ErrorKind::Type, msg))
}

fn coerce_printf_int(val: &Value) -> Result<i128, Error> {
    match val {
        Value::Int(i) => Ok(*i),
        Value::Bool(b) => Ok(i128::from(*b)),
        Value::Float(f) => {
            if !f.is_finite() {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "cannot convert float infinity or NaN to integer",
                ));
            }
            let min = i128::MIN as f64;
            let upper = -min;
            if *f < min || *f >= upper {
                return Err(Error::new(
                    ErrorKind::LimitExceeded,
                    "float out of 128-bit integer range",
                ));
            }
            Ok(f.trunc() as i128)
        }
        other => Err(Error::new(
            ErrorKind::Type,
            format!(
                "%d format: a real number is required, not {}",
                other.kind_name()
            ),
        )),
    }
}

fn format_printf_directive(
    arg: &Value,
    conv: char,
    flags: &PrintfFlags,
    width: Option<usize>,
    precision: Option<usize>,
    limits: &Limits,
) -> Result<String, Error> {
    match conv {
        's' | 'r' | 'a' => {
            let text = match conv {
                's' => py_str_with_limit(arg, limits.max_nesting_depth)?,
                'r' => py_repr_with_limit(arg, limits.max_nesting_depth)?,
                'a' => py_ascii_with_limit(arg, limits.max_nesting_depth)?,
                _ => unreachable!(),
            };
            let sliced = match precision {
                Some(max_chars) => truncate_chars(&text, max_chars),
                None => text.as_str(),
            };
            pad_printf("", sliced, width, flags.left_align, false, limits)
        }
        'd' | 'i' | 'u' => {
            let n = coerce_printf_int(arg)?;
            format_printf_int(n, 10, false, "", flags, width, precision, limits)
        }
        'o' | 'x' | 'X' => {
            let n = arg.as_int_coerced().ok_or_else(|| {
                Error::new(
                    ErrorKind::Type,
                    format!(
                        "%{conv} format: an integer is required, not {}",
                        arg.kind_name()
                    ),
                )
            })?;
            let (radix, uppercase, alt_prefix) = match conv {
                'o' => (8_u32, false, "0o"),
                'x' => (16_u32, false, "0x"),
                'X' => (16_u32, true, "0X"),
                _ => unreachable!(),
            };
            format_printf_int(
                n, radix, uppercase, alt_prefix, flags, width, precision, limits,
            )
        }
        'e' | 'E' | 'f' | 'F' | 'g' | 'G' => {
            let f = arg.as_float_coerced().ok_or_else(|| {
                Error::new(
                    ErrorKind::Type,
                    format!("must be real number, not {}", arg.kind_name()),
                )
            })?;
            format_printf_float(f, conv, flags, width, precision, limits)
        }
        'c' => {
            let ch = match arg {
                Value::Int(_) | Value::Bool(_) => {
                    let n = arg.as_int_coerced().unwrap_or(-1);
                    u32::try_from(n)
                        .ok()
                        .and_then(char::from_u32)
                        .ok_or_else(|| {
                            Error::new(ErrorKind::InvalidOperation, "%c arg not in range(0x110000)")
                        })?
                }
                Value::Str(s) => {
                    let mut chars = s.as_str().chars();
                    let Some(c) = chars.next() else {
                        return Err(Error::new(ErrorKind::Type, "%c requires int or char"));
                    };
                    if chars.next().is_some() {
                        return Err(Error::new(ErrorKind::Type, "%c requires int or char"));
                    }
                    c
                }
                _ => return Err(Error::new(ErrorKind::Type, "%c requires int or char")),
            };
            let mut buf = [0_u8; 4];
            let body = ch.encode_utf8(&mut buf);
            pad_printf("", body, width, flags.left_align, false, limits)
        }
        other => Err(Error::new(
            ErrorKind::InvalidOperation,
            format!(
                "unsupported format character '{other}' (0x{:x})",
                other as u32
            ),
        )),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "formats a printf integer conversion with radix, flags, width, precision, and limits"
)]
fn format_printf_int(
    n: i128,
    radix: u32,
    uppercase: bool,
    alt_prefix: &str,
    flags: &PrintfFlags,
    width: Option<usize>,
    precision: Option<usize>,
    limits: &Limits,
) -> Result<String, Error> {
    if let Some(prec) = precision {
        limits.check_format_precision("format precision", prec)?;
    }
    let sign = if n < 0 {
        "-"
    } else if flags.plus_sign {
        "+"
    } else if flags.space_sign {
        " "
    } else {
        ""
    };

    let mut prefix = String::new();
    prefix.push_str(sign);
    if flags.alt && !alt_prefix.is_empty() {
        prefix.push_str(alt_prefix);
    }

    let mut digits = format_u128_radix(n.unsigned_abs(), radix, uppercase);
    if let Some(prec) = precision {
        if prec > digits.len() {
            limits.check_repeated_bytes(prec)?;
            let zeros = prec - digits.len();
            let mut padded = String::with_capacity(prec);
            for _ in 0..zeros {
                padded.push('0');
            }
            padded.push_str(&digits);
            digits = padded;
        }
    }

    let zero_pad = flags.zero_pad && !flags.left_align;
    pad_printf(&prefix, &digits, width, flags.left_align, zero_pad, limits)
}

fn format_printf_float(
    f: f64,
    conv: char,
    flags: &PrintfFlags,
    width: Option<usize>,
    precision: Option<usize>,
    limits: &Limits,
) -> Result<String, Error> {
    let prec = precision.unwrap_or(6);
    limits.check_format_precision("format precision", prec)?;

    let uppercase = matches!(conv, 'E'..='G');
    let is_neg = !f.is_nan() && f.is_sign_negative();
    let sign = if is_neg {
        "-"
    } else if flags.plus_sign {
        "+"
    } else if flags.space_sign {
        " "
    } else {
        ""
    };

    let body = if !f.is_finite() {
        format_non_finite(f, uppercase).to_owned()
    } else {
        let abs_val = f.abs();
        match conv {
            'f' | 'F' => format_float_fixed(abs_val, prec, flags.alt),
            'e' | 'E' => format_float_scientific(abs_val, prec, uppercase, flags.alt),
            'g' | 'G' => format_float_general(abs_val, prec, uppercase, flags.alt),
            _ => unreachable!(),
        }
    };

    let zero_pad = flags.zero_pad && !flags.left_align;
    pad_printf(sign, &body, width, flags.left_align, zero_pad, limits)
}

fn pad_printf(
    prefix: &str,
    body: &str,
    width: Option<usize>,
    left_align: bool,
    zero_pad: bool,
    limits: &Limits,
) -> Result<String, Error> {
    let content_chars = prefix.chars().count() + body.chars().count();
    let pad = width.unwrap_or(0).saturating_sub(content_chars);
    let mut out = String::new();

    if left_align {
        push_checked(&mut out, prefix, limits)?;
        push_checked(&mut out, body, limits)?;
        push_repeat_checked(&mut out, ' ', pad, limits)?;
    } else if zero_pad {
        push_checked(&mut out, prefix, limits)?;
        push_repeat_checked(&mut out, '0', pad, limits)?;
        push_checked(&mut out, body, limits)?;
    } else {
        push_repeat_checked(&mut out, ' ', pad, limits)?;
        push_checked(&mut out, prefix, limits)?;
        push_checked(&mut out, body, limits)?;
    }

    Ok(out)
}
