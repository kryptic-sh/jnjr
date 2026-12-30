//! Numeric Jinja2 filters (`int`, `float`, `round`, `abs`) with Python 3 semantics.

#[cfg(test)]
mod tests;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::map::Map;
use crate::methods::{
    expect_arity,
    expect_no_kwargs,
};
use crate::pystr::is_py_space;
use crate::value::Value;

/// Jinja2 `int(default=0, base=10)` filter.
///
/// Converts numbers and Python-syntax integer/float strings (including `base=0`
/// auto-prefix detection, underscore digit separators, and `is_py_space`
/// trimming) to [`Value::Int`], returning `default` on conversion failure.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] if unexpected arguments are supplied.
pub fn filter_int(value: Value, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_arity("int", args, 0, 2)?;
    let mut default_val: Option<Value> = args.first().cloned();
    let mut base_val: Option<Value> = args.get(1).cloned();

    for (k, v) in kwargs.iter() {
        let Some(k_str) = k.as_str() else {
            return Err(Error::new(
                ErrorKind::Type,
                "int() keyword argument names must be str",
            ));
        };
        match k_str {
            "default" => {
                if !args.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Type,
                        "int() got multiple values for argument 'default'",
                    ));
                }
                default_val = Some(v.clone());
            }
            "base" => {
                if args.len() >= 2 {
                    return Err(Error::new(
                        ErrorKind::Type,
                        "int() got multiple values for argument 'base'",
                    ));
                }
                base_val = Some(v.clone());
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("int() got an unexpected keyword argument '{other}'"),
                ));
            }
        }
    }

    let default = default_val.unwrap_or(Value::Int(0));
    let base_opt = match base_val {
        None => Some(10_i128),
        Some(ref v) => v.as_int_coerced(),
    };

    let converted = match &value {
        Value::Int(i) => Some(*i),
        Value::Bool(b) => Some(i128::from(*b)),
        Value::Float(f) => float_to_i128_trunc(*f),
        Value::Str(s) => {
            let text = s.as_str();
            let from_int = base_opt.and_then(|b| parse_py_int(text, b));
            from_int.or_else(|| parse_py_float(text).and_then(float_to_i128_trunc))
        }
        _ => None,
    };

    Ok(converted.map_or(default, Value::Int))
}

/// Jinja2 `float(default=0.0)` filter.
///
/// Converts numbers and Python-syntax float strings (including `inf`, `-inf`,
/// `nan`, underscores, and `is_py_space` trimming) to [`Value::Float`],
/// returning `default` on conversion failure.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] if unexpected arguments are supplied.
pub fn filter_float(value: Value, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_arity("float", args, 0, 1)?;
    let mut default_val: Option<Value> = args.first().cloned();

    for (k, v) in kwargs.iter() {
        let Some(k_str) = k.as_str() else {
            return Err(Error::new(
                ErrorKind::Type,
                "float() keyword argument names must be str",
            ));
        };
        match k_str {
            "default" => {
                if !args.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Type,
                        "float() got multiple values for argument 'default'",
                    ));
                }
                default_val = Some(v.clone());
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("float() got an unexpected keyword argument '{other}'"),
                ));
            }
        }
    }

    let default = default_val.unwrap_or(Value::Float(0.0));
    let converted = match &value {
        Value::Float(f) => Some(*f),
        Value::Int(i) => Some(*i as f64),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Str(s) => parse_py_float(s.as_str()),
        _ => None,
    };

    Ok(converted.map_or(default, Value::Float))
}

/// Jinja2 `round(precision=0, method='common'|'ceil'|'floor')` filter.
///
/// Uses round-half-to-even for `common`, ceiling for `ceil`, and floor for
/// `floor`, matching Python 3 / Jinja2 3.1.6.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for non-numeric inputs or non-integer
/// `precision`, or [`ErrorKind::InvalidOperation`] for an invalid `method`.
pub fn filter_round(value: Value, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_arity("round", args, 0, 2)?;
    let mut precision_val: Option<&Value> = args.first();
    let mut method_val: Option<&Value> = args.get(1);

    for (k, v) in kwargs.iter() {
        let Some(k_str) = k.as_str() else {
            return Err(Error::new(
                ErrorKind::Type,
                "round() keyword argument names must be str",
            ));
        };
        match k_str {
            "precision" => {
                if !args.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Type,
                        "round() got multiple values for argument 'precision'",
                    ));
                }
                precision_val = Some(v);
            }
            "method" => {
                if args.len() >= 2 {
                    return Err(Error::new(
                        ErrorKind::Type,
                        "round() got multiple values for argument 'method'",
                    ));
                }
                method_val = Some(v);
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("round() got an unexpected keyword argument '{other}'"),
                ));
            }
        }
    }

    let precision: i128 = match precision_val {
        None => 0,
        Some(v) => v.as_int_coerced().ok_or_else(|| {
            Error::new(
                ErrorKind::Type,
                format!(
                    "round() precision must be an integer, not '{}'",
                    v.kind_name()
                ),
            )
        })?,
    };

    let method = match method_val {
        None => "common",
        Some(v) => v.as_str().ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidOperation,
                "method must be common, ceil or floor",
            )
        })?,
    };

    match method {
        "common" => round_common(&value, precision),
        "ceil" => round_directed(&value, precision, true),
        "floor" => round_directed(&value, precision, false),
        _ => Err(Error::new(
            ErrorKind::InvalidOperation,
            "method must be common, ceil or floor",
        )),
    }
}

/// Jinja2 `abs` filter.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for non-numeric inputs or unexpected arguments,
/// or [`ErrorKind::InvalidOperation`] on signed 128-bit integer overflow.
pub fn filter_abs(value: Value, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("abs", kwargs)?;
    expect_arity("abs", args, 0, 0)?;
    match value {
        Value::Int(i) => i
            .checked_abs()
            .map(Value::Int)
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "integer overflow in abs()")),
        Value::Bool(b) => Ok(Value::Int(i128::from(b))),
        Value::Float(f) => Ok(Value::Float(f.abs())),
        other => Err(Error::new(
            ErrorKind::Type,
            format!("bad operand type for abs(): '{}'", other.kind_name()),
        )),
    }
}

/// Parse a Python integer string with optional sign, `is_py_space` trimming,
/// `base=0` auto-prefixing (`0x`/`0o`/`0b`), and underscore separators.
#[must_use]
pub fn parse_py_int(text: &str, base: i128) -> Option<i128> {
    if base != 0 && !(2..=36).contains(&base) {
        return None;
    }
    let trimmed = text.trim_matches(is_py_space);
    if trimmed.is_empty() {
        return None;
    }

    let (negative, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };

    if rest.is_empty() {
        return None;
    }

    let (radix, digits, had_prefix) = if base == 0 {
        if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            (16_u32, r, true)
        } else if let Some(r) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
            (8_u32, r, true)
        } else if let Some(r) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
            (2_u32, r, true)
        } else {
            // Python rejects leading zeros in base 0 unless the entire value is zero.
            if rest.starts_with('0') && rest.bytes().any(|b| b != b'0' && b != b'_') {
                return None;
            }
            (10_u32, rest, false)
        }
    } else if base == 16 {
        if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            (16_u32, r, true)
        } else {
            (16_u32, rest, false)
        }
    } else if base == 8 {
        if let Some(r) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
            (8_u32, r, true)
        } else {
            (8_u32, rest, false)
        }
    } else if base == 2 {
        if let Some(r) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
            (2_u32, r, true)
        } else {
            (2_u32, rest, false)
        }
    } else {
        (base as u32, rest, false)
    };

    // Python allows a single '_' immediately after a base prefix (e.g. "0x_10"),
    // never at the very end, never consecutively ("__"), and never before the
    // first digit when no prefix was stripped.
    let digits = if had_prefix {
        digits.strip_prefix('_').unwrap_or(digits)
    } else {
        digits
    };

    if digits.is_empty() || digits.starts_with('_') || digits.ends_with('_') {
        return None;
    }

    let radix_u128 = u128::from(radix);
    let mut acc: u128 = 0;
    let mut prev_underscore = false;
    let mut saw_digit = false;

    for b in digits.bytes() {
        if b == b'_' {
            if prev_underscore {
                return None;
            }
            prev_underscore = true;
            continue;
        }
        prev_underscore = false;
        let digit = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'z' => u32::from(b - b'a') + 10,
            b'A'..=b'Z' => u32::from(b - b'A') + 10,
            _ => return None,
        };
        if digit >= radix {
            return None;
        }
        saw_digit = true;
        acc = acc
            .checked_mul(radix_u128)?
            .checked_add(u128::from(digit))?;
    }

    if !saw_digit {
        return None;
    }

    if negative {
        let max_neg = (i128::MAX as u128) + 1;
        if acc > max_neg {
            return None;
        }
        if acc == max_neg {
            Some(i128::MIN)
        } else {
            Some(-(acc as i128))
        }
    } else {
        i128::try_from(acc).ok()
    }
}

/// Parse a Python float string with `is_py_space` trimming, underscores, and
/// case-insensitive `inf`/`infinity`/`nan`.
#[must_use]
pub fn parse_py_float(text: &str) -> Option<f64> {
    let trimmed = text.trim_matches(is_py_space);
    if trimmed.is_empty() {
        return None;
    }

    let (negative, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };

    if rest.is_empty() {
        return None;
    }

    if rest.eq_ignore_ascii_case("inf") || rest.eq_ignore_ascii_case("infinity") {
        return Some(if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if rest.eq_ignore_ascii_case("nan") {
        return Some(f64::NAN);
    }

    if !valid_py_float_underscores(rest) {
        return None;
    }

    let mut cleaned = String::with_capacity(trimmed.len());
    if negative {
        cleaned.push('-');
    }
    for b in rest.bytes() {
        if b == b'_' {
            continue;
        }
        if !matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
            return None;
        }
        cleaned.push(b as char);
    }

    cleaned.parse::<f64>().ok()
}

fn valid_py_float_underscores(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            if i == 0 || i + 1 == bytes.len() {
                return false;
            }
            if !bytes[i - 1].is_ascii_digit() || !bytes[i + 1].is_ascii_digit() {
                return false;
            }
        }
    }
    true
}

fn float_to_i128_trunc(f: f64) -> Option<i128> {
    if !f.is_finite() {
        return None;
    }
    let min_f = i128::MIN as f64;
    let upper_f = -min_f;
    if f < min_f || f >= upper_f {
        return None;
    }
    Some(f.trunc() as i128)
}

fn round_common(value: &Value, precision: i128) -> Result<Value, Error> {
    match value {
        Value::Int(i) => round_int_half_even(*i, precision).map(Value::Int),
        Value::Bool(b) => round_int_half_even(i128::from(*b), precision).map(Value::Int),
        Value::Float(f) => Ok(Value::Float(round_float_half_even(*f, precision))),
        other => Err(Error::new(
            ErrorKind::Type,
            format!("type '{}' doesn't support round()", other.kind_name()),
        )),
    }
}

/// Exact decimal half-to-even rounding of an IEEE-754 `f64`, avoiding binary
/// double-rounding (e.g. `2.675 | round(2) == 2.67`, `1.015 | round(2) == 1.01`).
fn round_float_half_even(f: f64, precision: i128) -> f64 {
    if !f.is_finite() {
        return f;
    }
    if precision == 0 {
        return f.round_ties_even();
    }
    if precision > 0 {
        // Any finite f64 is exact within 325 decimal places for rounding purposes
        // (subnormal min is ~5e-324); beyond that the f64 value is unchanged.
        if precision > 325 {
            return f;
        }
        let p = precision as usize;
        // Rust's `format!("{f:.p$}")` uses exact Dragon4 decimal rounding of the
        // true binary64 value with half-to-even tie breaking.
        let formatted = format!("{f:.p$}");
        return formatted.parse::<f64>().unwrap_or(f);
    }

    // precision < 0: round integer digits at 10^(-precision) with exact half-to-even.
    let neg_p = precision.unsigned_abs();
    if neg_p > 309 {
        return 0.0_f64.copysign(f);
    }
    let k = neg_p as usize;
    let abs_trunc = f.abs().trunc();
    let has_nonzero_frac = f.fract() != 0.0;
    let digits = format!("{abs_trunc:.0}");
    if digits.len() < k {
        return 0.0_f64.copysign(f);
    }

    let split = digits.len() - k;
    let mut kept: Vec<u8> = digits.as_bytes()[..split].to_vec();
    let dropped = &digits.as_bytes()[split..];

    let first_dropped = dropped[0];
    let rest_nonzero = has_nonzero_frac || dropped[1..].iter().any(|&b| b != b'0');
    let round_up = if first_dropped > b'5' {
        true
    } else if first_dropped < b'5' {
        false
    } else if rest_nonzero {
        true
    } else {
        // Exact tie: round to even last kept digit (empty prefix == 0, even).
        kept.last().is_some_and(|&d| (d - b'0') % 2 != 0)
    };

    if round_up {
        let mut carry = true;
        for d in kept.iter_mut().rev() {
            if *d < b'9' {
                *d += 1;
                carry = false;
                break;
            }
            *d = b'0';
        }
        if carry {
            kept.insert(0, b'1');
        }
    }

    if kept.is_empty() || kept.iter().all(|&b| b == b'0') {
        return 0.0_f64.copysign(f);
    }

    let mut out = String::with_capacity(kept.len() + k + 1);
    if f.is_sign_negative() {
        out.push('-');
    }
    for b in kept {
        out.push(b as char);
    }
    for _ in 0..k {
        out.push('0');
    }
    out.parse::<f64>().unwrap_or(f)
}

fn round_int_half_even(n: i128, precision: i128) -> Result<i128, Error> {
    if precision >= 0 {
        return Ok(n);
    }
    let exp = precision.unsigned_abs();
    if exp >= 39 {
        return Ok(0);
    }
    let Some(unit) = 10_i128.checked_pow(exp as u32) else {
        return Ok(0);
    };
    let half = unit / 2;
    let q = n / unit;
    let r = n % unit;
    let r_abs = r.unsigned_abs();
    let half_u = half as u128;
    let rounded_q = if r_abs > half_u || (r_abs == half_u && q % 2 != 0) {
        let step = if n >= 0 { 1 } else { -1 };
        q.checked_add(step)
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "integer overflow in round()"))?
    } else {
        q
    };
    rounded_q
        .checked_mul(unit)
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "integer overflow in round()"))
}

fn round_directed(value: &Value, precision: i128, is_ceil: bool) -> Result<Value, Error> {
    let Some(f) = value.as_float_coerced() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!("type '{}' doesn't support round()", value.kind_name()),
        ));
    };
    if !f.is_finite() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "cannot convert non-finite float to integer in round()",
        ));
    }
    let apply = if is_ceil { f64::ceil } else { f64::floor };
    if precision == 0 {
        return Ok(Value::Float(apply(f)));
    }
    if precision > 0 {
        if precision > 308 {
            return Ok(Value::Float(f));
        }
        let scale = 10_f64.powi(precision as i32);
        let scaled = f * scale;
        if !scaled.is_finite() {
            return Ok(Value::Float(f));
        }
        return Ok(Value::Float(apply(scaled) / scale));
    }
    let neg_p = precision.unsigned_abs();
    if neg_p > 308 {
        let res = if is_ceil {
            if f > 0.0 { f64::INFINITY } else { 0.0 }
        } else if f < 0.0 {
            f64::NEG_INFINITY
        } else {
            0.0
        };
        return Ok(Value::Float(res));
    }
    let scale = 10_f64.powi(neg_p as i32);
    Ok(Value::Float(apply(f / scale) * scale))
}
