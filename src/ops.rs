//! Python 3 / Jinja2 expression operators, comparisons, indexing, and slicing.

mod index;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::sync::Arc;

pub use index::{
    get_attr,
    get_item,
    range_get,
    slice_value,
};

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::pystr::py_str_with_limit;
use crate::value::{
    PyStr,
    Range,
    Value,
};

/// Logical negation (`not x`).
#[must_use]
pub fn unary_not(val: &Value) -> Value {
    Value::Bool(!val.is_truthy())
}

/// Unary numeric negation (`-x`).
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for non-numeric values, or
/// [`ErrorKind::InvalidOperation`] on signed 128-bit integer overflow.
pub fn unary_neg(val: &Value) -> Result<Value, Error> {
    match val {
        Value::Bool(b) => Ok(Value::Int(-i128::from(*b))),
        Value::Int(i) => i
            .checked_neg()
            .map(Value::Int)
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "integer overflow in negation")),
        Value::Float(f) => Ok(Value::Float(-*f)),
        other => Err(Error::new(
            ErrorKind::Type,
            format!("bad operand type for unary -: '{}'", other.kind_name()),
        )),
    }
}

/// Unary numeric plus (`+x`).
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for non-numeric values.
pub fn unary_pos(val: &Value) -> Result<Value, Error> {
    match val {
        Value::Bool(b) => Ok(Value::Int(i128::from(*b))),
        Value::Int(i) => Ok(Value::Int(*i)),
        Value::Float(f) => Ok(Value::Float(*f)),
        other => Err(Error::new(
            ErrorKind::Type,
            format!("bad operand type for unary +: '{}'", other.kind_name()),
        )),
    }
}

/// Jinja2 string concatenation (`lhs ~ rhs`), converting both operands via Python `str()`.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if formatting nested containers exceeds
/// `limits.max_nesting_depth`, or [`ErrorKind::LimitExceeded`] if the combined
/// byte length exceeds `limits.max_repeated_bytes`.
pub fn concat(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<Value, Error> {
    let a = py_str_with_limit(lhs, limits.max_nesting_depth)?;
    let b = py_str_with_limit(rhs, limits.max_nesting_depth)?;
    let total = a.len().checked_add(b.len()).ok_or_else(|| {
        Error::new(
            ErrorKind::LimitExceeded,
            "concatenated string size overflow",
        )
    })?;
    limits.check_repeated_bytes(total)?;

    let mut out = String::with_capacity(total);
    out.push_str(&a);
    out.push_str(&b);
    if lhs.is_safe() && rhs.is_safe() {
        Ok(Value::safe_str(out))
    } else {
        Ok(Value::str(out))
    }
}

/// Python addition and sequence concatenation (`lhs + rhs`).
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for incompatible operand types,
/// [`ErrorKind::InvalidOperation`] on integer overflow, or
/// [`ErrorKind::LimitExceeded`] if sequence concatenation exceeds
/// `limits.max_repeated_bytes`.
pub fn add(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<Value, Error> {
    match (lhs, rhs) {
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => {
            let a = lhs.as_int_coerced().unwrap_or(0);
            let b = rhs.as_int_coerced().unwrap_or(0);
            a.checked_add(b)
                .map(Value::Int)
                .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "integer overflow in +"))
        }
        (
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
        ) => {
            let a = lhs.as_float_coerced().unwrap_or(0.0);
            let b = rhs.as_float_coerced().unwrap_or(0.0);
            Ok(Value::Float(a + b))
        }
        (Value::Str(a), Value::Str(b)) => {
            let total = a.len().checked_add(b.len()).ok_or_else(|| {
                Error::new(ErrorKind::LimitExceeded, "string concatenation overflow")
            })?;
            limits.check_repeated_bytes(total)?;
            let mut out = String::with_capacity(total);
            out.push_str(a.as_str());
            out.push_str(b.as_str());
            if a.is_safe() && b.is_safe() {
                Ok(Value::safe_str(out))
            } else {
                Ok(Value::str(out))
            }
        }
        (Value::Bytes(a), Value::Bytes(b)) => {
            let total = a.len().checked_add(b.len()).ok_or_else(|| {
                Error::new(ErrorKind::LimitExceeded, "bytes concatenation overflow")
            })?;
            limits.check_repeated_bytes(total)?;
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            Ok(Value::Bytes(Arc::from(out)))
        }
        (Value::List(a), Value::List(b)) => {
            let lhs_items = a.snapshot();
            let rhs_items = b.snapshot();
            let total = lhs_items
                .len()
                .checked_add(rhs_items.len())
                .ok_or_else(|| {
                    Error::new(ErrorKind::LimitExceeded, "list concatenation overflow")
                })?;
            check_seq_bytes(total, limits)?;
            let mut out = Vec::with_capacity(total);
            out.extend(lhs_items);
            out.extend(rhs_items);
            Ok(Value::list(out))
        }
        (Value::Tuple(_) | Value::GroupTuple(_), Value::Tuple(_) | Value::GroupTuple(_)) => {
            let a = lhs.as_tuple().unwrap_or(&[]);
            let b = rhs.as_tuple().unwrap_or(&[]);
            let total = a.len().checked_add(b.len()).ok_or_else(|| {
                Error::new(ErrorKind::LimitExceeded, "tuple concatenation overflow")
            })?;
            check_seq_bytes(total, limits)?;
            let mut out = Vec::with_capacity(total);
            out.extend(a.iter().cloned());
            out.extend(b.iter().cloned());
            Ok(Value::tuple(out))
        }
        _ => Err(unsupported_binop("+", lhs, rhs)),
    }
}

/// Python subtraction (`lhs - rhs`).
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for non-numeric operands or
/// [`ErrorKind::InvalidOperation`] on integer overflow.
pub fn sub(lhs: &Value, rhs: &Value) -> Result<Value, Error> {
    match (lhs, rhs) {
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => {
            let a = lhs.as_int_coerced().unwrap_or(0);
            let b = rhs.as_int_coerced().unwrap_or(0);
            a.checked_sub(b)
                .map(Value::Int)
                .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "integer overflow in -"))
        }
        (
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
        ) => {
            let a = lhs.as_float_coerced().unwrap_or(0.0);
            let b = rhs.as_float_coerced().unwrap_or(0.0);
            Ok(Value::Float(a - b))
        }
        _ => Err(unsupported_binop("-", lhs, rhs)),
    }
}

/// Python multiplication and bounded sequence repetition (`lhs * rhs`).
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for incompatible operands,
/// [`ErrorKind::InvalidOperation`] on integer overflow, or
/// [`ErrorKind::LimitExceeded`] if sequence repetition exceeds
/// `limits.max_repeated_bytes`.
pub fn mul(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<Value, Error> {
    match (lhs, rhs) {
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => {
            let a = lhs.as_int_coerced().unwrap_or(0);
            let b = rhs.as_int_coerced().unwrap_or(0);
            a.checked_mul(b)
                .map(Value::Int)
                .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "integer overflow in *"))
        }
        (
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
        ) => {
            let a = lhs.as_float_coerced().unwrap_or(0.0);
            let b = rhs.as_float_coerced().unwrap_or(0.0);
            Ok(Value::Float(a * b))
        }
        (Value::Str(s), Value::Int(_) | Value::Bool(_)) => {
            repeat_str(s, rhs.as_int_coerced().unwrap_or(0), limits)
        }
        (Value::Int(_) | Value::Bool(_), Value::Str(s)) => {
            repeat_str(s, lhs.as_int_coerced().unwrap_or(0), limits)
        }
        (Value::Bytes(b), Value::Int(_) | Value::Bool(_)) => {
            repeat_bytes(b, rhs.as_int_coerced().unwrap_or(0), limits)
        }
        (Value::Int(_) | Value::Bool(_), Value::Bytes(b)) => {
            repeat_bytes(b, lhs.as_int_coerced().unwrap_or(0), limits)
        }
        (Value::List(list), Value::Int(_) | Value::Bool(_)) => {
            repeat_list(&list.snapshot(), rhs.as_int_coerced().unwrap_or(0), limits)
        }
        (Value::Int(_) | Value::Bool(_), Value::List(list)) => {
            repeat_list(&list.snapshot(), lhs.as_int_coerced().unwrap_or(0), limits)
        }
        (Value::Tuple(_) | Value::GroupTuple(_), Value::Int(_) | Value::Bool(_)) => repeat_tuple(
            lhs.as_tuple().unwrap_or(&[]),
            rhs.as_int_coerced().unwrap_or(0),
            limits,
        ),
        (Value::Int(_) | Value::Bool(_), Value::Tuple(_) | Value::GroupTuple(_)) => repeat_tuple(
            rhs.as_tuple().unwrap_or(&[]),
            lhs.as_int_coerced().unwrap_or(0),
            limits,
        ),
        _ => Err(unsupported_binop("*", lhs, rhs)),
    }
}

/// Python true division (`lhs / rhs`), always returning `Value::Float`.
///
/// # Errors
///
/// Returns [`ErrorKind::ZeroDivision`] when the divisor is zero, or
/// [`ErrorKind::Type`] for non-numeric operands.
pub fn div(lhs: &Value, rhs: &Value) -> Result<Value, Error> {
    let (Some(a), Some(b)) = (lhs.as_float_coerced(), rhs.as_float_coerced()) else {
        return Err(unsupported_binop("/", lhs, rhs));
    };
    if b == 0.0 {
        return Err(Error::new(ErrorKind::ZeroDivision, "division by zero"));
    }
    Ok(Value::Float(a / b))
}

/// Python floor division (`lhs // rhs`), rounding toward `-infinity`.
///
/// # Errors
///
/// Returns [`ErrorKind::ZeroDivision`] when the divisor is zero,
/// [`ErrorKind::InvalidOperation`] on integer overflow, or
/// [`ErrorKind::Type`] for non-numeric operands.
pub fn floor_div(lhs: &Value, rhs: &Value) -> Result<Value, Error> {
    match (lhs, rhs) {
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => {
            let a = lhs.as_int_coerced().unwrap_or(0);
            let b = rhs.as_int_coerced().unwrap_or(0);
            if b == 0 {
                return Err(Error::new(
                    ErrorKind::ZeroDivision,
                    "integer division or modulo by zero",
                ));
            }
            if a == i128::MIN && b == -1 {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "integer overflow in //",
                ));
            }
            let q = a / b;
            let r = a % b;
            let floored = if r != 0 && ((r < 0) != (b < 0)) {
                q - 1
            } else {
                q
            };
            Ok(Value::Int(floored))
        }
        (
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
        ) => {
            let a = lhs.as_float_coerced().unwrap_or(0.0);
            let b = rhs.as_float_coerced().unwrap_or(0.0);
            if b == 0.0 {
                return Err(Error::new(
                    ErrorKind::ZeroDivision,
                    "float floor division by zero",
                ));
            }
            Ok(Value::Float((a / b).floor()))
        }
        _ => Err(unsupported_binop("//", lhs, rhs)),
    }
}

/// Python numeric modulo (`lhs % rhs`), matching the sign of the divisor.
///
/// Note: string `%` formatting is handled by the VM via the host hook.
///
/// # Errors
///
/// Returns [`ErrorKind::ZeroDivision`] when the divisor is zero, or
/// [`ErrorKind::Type`] for non-numeric operands.
pub fn modulo(lhs: &Value, rhs: &Value) -> Result<Value, Error> {
    match (lhs, rhs) {
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => {
            let a = lhs.as_int_coerced().unwrap_or(0);
            let b = rhs.as_int_coerced().unwrap_or(0);
            if b == 0 {
                return Err(Error::new(
                    ErrorKind::ZeroDivision,
                    "integer division or modulo by zero",
                ));
            }
            if a == i128::MIN && b == -1 {
                return Ok(Value::Int(0));
            }
            let r = a % b;
            let adjusted = if r != 0 && ((r < 0) != (b < 0)) {
                r + b
            } else {
                r
            };
            Ok(Value::Int(adjusted))
        }
        (
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
        ) => {
            let a = lhs.as_float_coerced().unwrap_or(0.0);
            let b = rhs.as_float_coerced().unwrap_or(0.0);
            if b == 0.0 {
                return Err(Error::new(ErrorKind::ZeroDivision, "float modulo by zero"));
            }
            let r = a % b;
            let adjusted = if r == 0.0 {
                0.0_f64.copysign(b)
            } else if (r < 0.0) != (b < 0.0) {
                r + b
            } else {
                r
            };
            Ok(Value::Float(adjusted))
        }
        _ => Err(unsupported_binop("%", lhs, rhs)),
    }
}

/// Bounded Python exponentiation (`lhs ** rhs`).
///
/// Rejects exponents that would overflow `i128` in O(1) time so expressions like
/// `10 ** 1000000` fail immediately without looping or allocating.
///
/// # Errors
///
/// Returns [`ErrorKind::ZeroDivision`] for `0 ** negative`,
/// [`ErrorKind::LimitExceeded`] when an integer exponent overflows `i128`,
/// [`ErrorKind::InvalidOperation`] for unsupported complex results, or
/// [`ErrorKind::Type`] for non-numeric operands.
pub fn pow(lhs: &Value, rhs: &Value) -> Result<Value, Error> {
    match (lhs, rhs) {
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => {
            let base = lhs.as_int_coerced().unwrap_or(0);
            let exp = rhs.as_int_coerced().unwrap_or(0);
            if exp < 0 {
                if base == 0 {
                    return Err(Error::new(
                        ErrorKind::ZeroDivision,
                        "0.0 cannot be raised to a negative power",
                    ));
                }
                return Ok(Value::Float((base as f64).powf(exp as f64)));
            }
            if exp == 0 || base == 1 {
                return Ok(Value::Int(1));
            }
            if base == 0 {
                return Ok(Value::Int(0));
            }
            if base == -1 {
                return Ok(Value::Int(if exp % 2 == 0 { 1 } else { -1 }));
            }
            // For |base| >= 2, any exponent > 127 is guaranteed to overflow i128.
            if exp > 127 {
                return Err(Error::new(
                    ErrorKind::LimitExceeded,
                    format!("exponent {exp} exceeds 128-bit integer range"),
                ));
            }
            base.checked_pow(exp as u32).map(Value::Int).ok_or_else(|| {
                Error::new(
                    ErrorKind::LimitExceeded,
                    "integer exponentiation overflowed 128-bit range",
                )
            })
        }
        (
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
            Value::Float(_) | Value::Int(_) | Value::Bool(_),
        ) => {
            let a = lhs.as_float_coerced().unwrap_or(0.0);
            let b = rhs.as_float_coerced().unwrap_or(0.0);
            if a == 0.0 && b < 0.0 {
                return Err(Error::new(
                    ErrorKind::ZeroDivision,
                    "0.0 cannot be raised to a negative power",
                ));
            }
            if a < 0.0 && b.is_finite() && b.fract() != 0.0 {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "negative number cannot be raised to a fractional power",
                ));
            }
            Ok(Value::Float(a.powf(b)))
        }
        _ => Err(unsupported_binop("**", lhs, rhs)),
    }
}

/// Python equality (`==`), respecting `limits.max_nesting_depth`.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if nested containers exceed
/// `limits.max_nesting_depth`.
pub fn cmp_eq(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<bool, Error> {
    lhs.try_py_eq(rhs, limits.max_nesting_depth)
}

/// Python inequality (`!=`), respecting `limits.max_nesting_depth`.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if nested containers exceed
/// `limits.max_nesting_depth`.
pub fn cmp_ne(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<bool, Error> {
    Ok(!lhs.try_py_eq(rhs, limits.max_nesting_depth)?)
}

/// Python `<` ordering comparison.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for unorderable types or
/// [`ErrorKind::MaxDepthExceeded`] on deep nesting.
pub fn cmp_lt(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<bool, Error> {
    let mut active = Vec::new();
    Ok(
        py_partial_cmp(lhs, rhs, "<", 0, limits.max_nesting_depth, &mut active)?
            == Some(Ordering::Less),
    )
}

/// Python `<=` ordering comparison.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for unorderable types or
/// [`ErrorKind::MaxDepthExceeded`] on deep nesting.
pub fn cmp_le(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<bool, Error> {
    let mut active = Vec::new();
    Ok(matches!(
        py_partial_cmp(lhs, rhs, "<=", 0, limits.max_nesting_depth, &mut active)?,
        Some(Ordering::Less | Ordering::Equal)
    ))
}

/// Python `>` ordering comparison.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for unorderable types or
/// [`ErrorKind::MaxDepthExceeded`] on deep nesting.
pub fn cmp_gt(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<bool, Error> {
    let mut active = Vec::new();
    Ok(
        py_partial_cmp(lhs, rhs, ">", 0, limits.max_nesting_depth, &mut active)?
            == Some(Ordering::Greater),
    )
}

/// Python `>=` ordering comparison.
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for unorderable types or
/// [`ErrorKind::MaxDepthExceeded`] on deep nesting.
pub fn cmp_ge(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<bool, Error> {
    let mut active = Vec::new();
    Ok(matches!(
        py_partial_cmp(lhs, rhs, ">=", 0, limits.max_nesting_depth, &mut active)?,
        Some(Ordering::Greater | Ordering::Equal)
    ))
}

/// Python membership test (`needle in haystack`).
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] if `haystack` is not a container or `needle`
/// has an incompatible type (e.g. non-string in string, unhashable key in dict).
pub fn contains(needle: &Value, haystack: &Value, limits: &Limits) -> Result<bool, Error> {
    match haystack {
        Value::Undefined => Ok(false),
        Value::Str(s) => {
            let Some(sub) = needle.as_str() else {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!(
                        "'in <string>' requires string as left operand, not {}",
                        needle.kind_name()
                    ),
                ));
            };
            Ok(s.as_str().contains(sub))
        }
        Value::Bytes(bytes) => match needle {
            Value::Bytes(sub) => {
                if sub.is_empty() {
                    Ok(true)
                } else {
                    Ok(bytes.windows(sub.len()).any(|w| w == sub.as_ref()))
                }
            }
            Value::Int(_) | Value::Bool(_) => {
                let n = needle.as_int_coerced().unwrap_or(-1);
                if !(0..=255).contains(&n) {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "byte must be in range(0, 256)",
                    ));
                }
                Ok(bytes.contains(&(n as u8)))
            }
            other => Err(Error::new(
                ErrorKind::Type,
                format!(
                    "a bytes-like object is required, not '{}'",
                    other.kind_name()
                ),
            )),
        },
        Value::Map(map) => map.lock().contains_key(needle),
        Value::Namespace(ns) => Ok(needle.as_str().is_some_and(|k| ns.get(k).is_some())),
        Value::List(list) => {
            let items = list.snapshot();
            for item in &items {
                if item.try_py_eq(needle, limits.max_nesting_depth)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Value::Tuple(_) | Value::GroupTuple(_) => {
            for item in haystack.as_tuple().unwrap_or(&[]) {
                if item.try_py_eq(needle, limits.max_nesting_depth)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Value::Range(range) => Ok(range_contains(range, needle)),
        Value::Iterator(iter) => {
            while let Some(item) = iter.next_item()? {
                if item.try_py_eq(needle, limits.max_nesting_depth)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        other => Err(Error::new(
            ErrorKind::Type,
            format!("argument of type '{}' is not iterable", other.kind_name()),
        )),
    }
}

fn range_contains(range: &Range, needle: &Value) -> bool {
    let val = match needle {
        Value::Int(i) => *i,
        Value::Bool(b) => i128::from(*b),
        Value::Float(f) => {
            if !f.is_finite() || f.fract() != 0.0 {
                return false;
            }
            let min = i128::MIN as f64;
            let upper = -min;
            if *f < min || *f >= upper {
                return false;
            }
            *f as i128
        }
        _ => return false,
    };

    if range.is_empty() {
        return false;
    }
    let start = range.start();
    let stop = range.stop();
    let step = range.step();
    if step > 0 {
        if val < start || val >= stop {
            return false;
        }
        (val.abs_diff(start)) % step.unsigned_abs() == 0
    } else {
        if val > start || val <= stop {
            return false;
        }
        (start.abs_diff(val)) % step.unsigned_abs() == 0
    }
}

fn py_partial_cmp(
    lhs: &Value,
    rhs: &Value,
    op_name: &str,
    depth: usize,
    max_depth: usize,
    active_pairs: &mut Vec<(usize, usize)>,
) -> Result<Option<Ordering>, Error> {
    match (lhs, rhs) {
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => {
            let a = lhs.as_int_coerced().unwrap_or(0);
            let b = rhs.as_int_coerced().unwrap_or(0);
            Ok(Some(a.cmp(&b)))
        }
        (Value::Float(a), Value::Float(b)) => Ok(a.partial_cmp(b)),
        (Value::Int(_) | Value::Bool(_), Value::Float(f)) => {
            let a = lhs.as_int_coerced().unwrap_or(0);
            Ok(cmp_int_float(a, *f))
        }
        (Value::Float(f), Value::Int(_) | Value::Bool(_)) => {
            let b = rhs.as_int_coerced().unwrap_or(0);
            Ok(cmp_int_float(b, *f).map(Ordering::reverse))
        }
        (Value::Str(a), Value::Str(b)) => Ok(Some(a.as_str().cmp(b.as_str()))),
        (Value::Bytes(a), Value::Bytes(b)) => Ok(Some(a.as_ref().cmp(b.as_ref()))),
        (Value::Tuple(_) | Value::GroupTuple(_), Value::Tuple(_) | Value::GroupTuple(_)) => {
            if depth >= max_depth {
                return Err(Error::new(
                    ErrorKind::MaxDepthExceeded,
                    format!("value is nested more than {max_depth} levels deep"),
                ));
            }
            cmp_sequences(
                lhs.as_tuple().unwrap_or(&[]),
                rhs.as_tuple().unwrap_or(&[]),
                op_name,
                depth + 1,
                max_depth,
                active_pairs,
            )
        }
        (Value::List(a), Value::List(b)) => {
            if a.ptr_eq(b) {
                return Ok(Some(Ordering::Equal));
            }
            let pair = (a.ptr_id(), b.ptr_id());
            if active_pairs.contains(&pair) {
                return Ok(Some(Ordering::Equal));
            }
            if depth >= max_depth {
                return Err(Error::new(
                    ErrorKind::MaxDepthExceeded,
                    format!("value is nested more than {max_depth} levels deep"),
                ));
            }
            let lhs_items = a.snapshot();
            let rhs_items = b.snapshot();
            active_pairs.push(pair);
            let res = cmp_sequences(
                &lhs_items,
                &rhs_items,
                op_name,
                depth + 1,
                max_depth,
                active_pairs,
            );
            active_pairs.pop();
            res
        }
        _ => Err(Error::new(
            ErrorKind::Type,
            format!(
                "'{op_name}' not supported between instances of '{}' and '{}'",
                lhs.kind_name(),
                rhs.kind_name()
            ),
        )),
    }
}

fn cmp_sequences(
    lhs: &[Value],
    rhs: &[Value],
    op_name: &str,
    depth: usize,
    max_depth: usize,
    active_pairs: &mut Vec<(usize, usize)>,
) -> Result<Option<Ordering>, Error> {
    for (a, b) in lhs.iter().zip(rhs.iter()) {
        if a.try_py_eq(b, max_depth)? {
            continue;
        }
        return py_partial_cmp(a, b, op_name, depth, max_depth, active_pairs);
    }
    Ok(Some(lhs.len().cmp(&rhs.len())))
}

/// Exact mathematical ordering between an `i128` and an `f64`.
fn cmp_int_float(i: i128, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let min_f = i128::MIN as f64; // -2^127, exact
    let max_upper = -min_f; // +2^127, exact
    if f < min_f {
        return Some(Ordering::Greater);
    }
    if f >= max_upper {
        return Some(Ordering::Less);
    }
    let trunc = f.trunc();
    let trunc_i = trunc as i128;
    match i.cmp(&trunc_i) {
        Ordering::Less => Some(Ordering::Less),
        Ordering::Greater => Some(Ordering::Greater),
        Ordering::Equal => {
            let frac = f.fract();
            if frac > 0.0 {
                Some(Ordering::Less)
            } else if frac < 0.0 {
                Some(Ordering::Greater)
            } else {
                Some(Ordering::Equal)
            }
        }
    }
}

fn repeat_str(s: &PyStr, count: i128, limits: &Limits) -> Result<Value, Error> {
    if count <= 0 || s.is_empty() {
        return Ok(if s.is_safe() {
            Value::safe_str("")
        } else {
            Value::str("")
        });
    }
    let count_usize = usize::try_from(count).map_err(|_| {
        Error::new(
            ErrorKind::LimitExceeded,
            "string repetition count exceeds platform limit",
        )
    })?;
    let total = s
        .len()
        .checked_mul(count_usize)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "string repetition size overflow"))?;
    limits.check_repeated_bytes(total)?;
    let repeated = s.as_str().repeat(count_usize);
    if s.is_safe() {
        Ok(Value::safe_str(repeated))
    } else {
        Ok(Value::str(repeated))
    }
}

fn repeat_bytes(bytes: &[u8], count: i128, limits: &Limits) -> Result<Value, Error> {
    if count <= 0 || bytes.is_empty() {
        return Ok(Value::Bytes(Arc::from(&[][..])));
    }
    let count_usize = usize::try_from(count).map_err(|_| {
        Error::new(
            ErrorKind::LimitExceeded,
            "bytes repetition count exceeds platform limit",
        )
    })?;
    let total = bytes
        .len()
        .checked_mul(count_usize)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "bytes repetition size overflow"))?;
    limits.check_repeated_bytes(total)?;
    Ok(Value::Bytes(Arc::from(bytes.repeat(count_usize))))
}

fn repeat_list(items: &[Value], count: i128, limits: &Limits) -> Result<Value, Error> {
    if count <= 0 || items.is_empty() {
        return Ok(Value::list(Vec::new()));
    }
    let count_usize = usize::try_from(count).map_err(|_| {
        Error::new(
            ErrorKind::LimitExceeded,
            "list repetition count exceeds platform limit",
        )
    })?;
    let total_elems = items
        .len()
        .checked_mul(count_usize)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "list repetition size overflow"))?;
    check_seq_bytes(total_elems, limits)?;
    let mut out = Vec::with_capacity(total_elems);
    for _ in 0..count_usize {
        out.extend(items.iter().cloned());
    }
    Ok(Value::list(out))
}

fn repeat_tuple(items: &[Value], count: i128, limits: &Limits) -> Result<Value, Error> {
    if count <= 0 || items.is_empty() {
        return Ok(Value::tuple(Vec::new()));
    }
    let count_usize = usize::try_from(count).map_err(|_| {
        Error::new(
            ErrorKind::LimitExceeded,
            "tuple repetition count exceeds platform limit",
        )
    })?;
    let total_elems = items
        .len()
        .checked_mul(count_usize)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "tuple repetition size overflow"))?;
    check_seq_bytes(total_elems, limits)?;
    let mut out = Vec::with_capacity(total_elems);
    for _ in 0..count_usize {
        out.extend(items.iter().cloned());
    }
    Ok(Value::tuple(out))
}

fn check_seq_bytes(total_elems: usize, limits: &Limits) -> Result<(), Error> {
    let bytes = total_elems
        .checked_mul(std::mem::size_of::<Value>())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "sequence size overflow"))?;
    limits.check_repeated_bytes(bytes)
}

fn unsupported_binop(op: &str, lhs: &Value, rhs: &Value) -> Error {
    Error::new(
        ErrorKind::Type,
        format!(
            "unsupported operand type(s) for {op}: '{}' and '{}'",
            lhs.kind_name(),
            rhs.kind_name()
        ),
    )
}
