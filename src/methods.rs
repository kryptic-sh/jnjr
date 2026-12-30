//! Built-in Python 3 value methods for `str`, `dict`, and `list`.

mod dict;
mod list;
mod str;
#[cfg(test)]
mod tests;

pub(crate) use str::{
    py_capitalize,
    py_islower,
    py_isupper,
};

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::ops;
use crate::value::{
    Callable,
    Value,
};
use crate::vm::Host;

/// Dispatch a built-in Python method on `receiver`, if one exists.
///
/// Returns `None` when `method` is not a built-in method on `receiver`'s type,
/// allowing the VM to fall back to mapping entries or custom [`Host`] methods.
///
/// # Errors
///
/// Returns any runtime, type, index, key, or resource-limit error raised by
/// the invoked method.
pub fn call_builtin_method(
    receiver: &Value,
    method: &str,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    host: &dyn Host,
) -> Option<Result<Value, Error>> {
    match receiver {
        Value::Str(s) => str::call(s, method, args, kwargs, limits, host),
        Value::Map(map) => dict::call(map, method, args, kwargs, limits),
        Value::List(list) => list::call(list, method, args, kwargs, limits),
        _ => None,
    }
}

/// Whether `receiver` has a built-in Python method named `method`.
#[must_use]
pub fn has_builtin_method(receiver: &Value, method: &str) -> bool {
    match receiver {
        Value::Str(_) => str::has_method(method),
        Value::Map(_) => dict::has_method(method),
        Value::List(_) => list::has_method(method),
        _ => false,
    }
}

/// Bind a built-in Python method on `receiver` into a [`Value::Callable`].
///
/// Used by Jinja2 attribute lookup (`target.method`) so bound methods can be
/// stored, tested with `is callable`, and invoked later through the active
/// VM's [`Limits`] and [`Host`].
#[must_use]
pub fn bind_method(receiver: &Value, method: &str) -> Option<Value> {
    if !has_builtin_method(receiver, method) {
        return None;
    }
    Some(Value::Callable(Callable::bound_method(
        receiver.clone(),
        method,
    )))
}

/// Check that a sequence of `count` [`Value`] elements fits within
/// `limits.max_repeated_bytes`.
pub(crate) fn check_seq_bytes(count: usize, limits: &Limits) -> Result<(), Error> {
    let bytes = count
        .checked_mul(std::mem::size_of::<Value>())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "sequence size overflow"))?;
    limits.check_repeated_bytes(bytes)
}

/// Check that a mapping of `count` `(Value, Value)` entries fits within
/// `limits.max_repeated_bytes`.
pub(crate) fn check_map_bytes(count: usize, limits: &Limits) -> Result<(), Error> {
    let entry_bytes = std::mem::size_of::<Value>().saturating_mul(2);
    let bytes = count
        .checked_mul(entry_bytes)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "mapping size overflow"))?;
    limits.check_repeated_bytes(bytes)
}

pub(crate) fn expect_no_kwargs(method: &str, kwargs: &Map) -> Result<(), Error> {
    if let Some((key, _)) = kwargs.iter().next() {
        let key_display = key.as_str().unwrap_or("<non-str>");
        return Err(Error::new(
            ErrorKind::Type,
            format!("{method}() takes no keyword arguments (got '{key_display}')"),
        ));
    }
    Ok(())
}

pub(crate) fn expect_arity(
    method: &str,
    args: &[Value],
    min: usize,
    max: usize,
) -> Result<(), Error> {
    if args.len() < min {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "{method}() takes at least {min} argument{}, got {}",
                if min == 1 { "" } else { "s" },
                args.len()
            ),
        ));
    }
    if args.len() > max {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "{method}() takes at most {max} argument{}, got {}",
                if max == 1 { "" } else { "s" },
                args.len()
            ),
        ));
    }
    Ok(())
}

pub(crate) fn require_int(method: &str, val: &Value) -> Result<i128, Error> {
    val.as_int_coerced().ok_or_else(|| {
        Error::new(
            ErrorKind::Type,
            format!("{method}() expected an integer, got '{}'", val.kind_name()),
        )
    })
}

pub(crate) fn parse_optional_index(
    method: &str,
    val: Option<&Value>,
) -> Result<Option<i128>, Error> {
    match val {
        None | Some(Value::None) => Ok(None),
        Some(v) => require_int(method, v).map(Some),
    }
}

/// Resolve Python `start`/`end` slice bounds for `str` search methods
/// (`startswith`, `endswith`, `find`, `rfind`, `count`).
///
/// Returns `None` if `start > len` or `start > end`, matching CPython's
/// empty/out-of-range behavior even when searching for `""`.
pub(crate) fn resolve_str_slice(
    char_len: usize,
    start: Option<i128>,
    end: Option<i128>,
) -> Option<(usize, usize)> {
    let len_i = char_len as i128;
    let s = match start {
        None => 0,
        Some(v) if v < 0 => (v + len_i).max(0),
        Some(v) if v > len_i => return None,
        Some(v) => v,
    };
    let e = match end {
        None => len_i,
        Some(v) if v < 0 => (v + len_i).max(0),
        Some(v) => v.min(len_i),
    };
    if s > e {
        None
    } else {
        Some((s as usize, e as usize))
    }
}

/// Clamp a Python list index into `0..=len` (used by `list.insert` and `list.index` bounds).
pub(crate) fn clamp_index(idx: i128, len: usize) -> usize {
    let len_i = len as i128;
    let resolved = if idx < 0 {
        (idx + len_i).max(0)
    } else {
        idx.min(len_i)
    };
    resolved as usize
}

/// Materialize any Python iterable into a `Vec<Value>`, bounded by `limits.max_repeated_bytes`.
pub(crate) fn collect_iterable(value: &Value, limits: &Limits) -> Result<Vec<Value>, Error> {
    match value {
        Value::Undefined => Ok(Vec::new()),
        Value::List(list) => Ok(list.snapshot()),
        Value::Tuple(items) => Ok(items.to_vec()),
        Value::GroupTuple(group) => Ok(group.as_slice().to_vec()),
        Value::Str(s) => Ok(s
            .as_str()
            .chars()
            .map(|c| {
                let mut buf = [0_u8; 4];
                let txt = c.encode_utf8(&mut buf);
                if s.is_safe() {
                    Value::safe_str(txt)
                } else {
                    Value::str(txt)
                }
            })
            .collect()),
        Value::Bytes(bytes) => Ok(bytes.iter().map(|&b| Value::Int(i128::from(b))).collect()),
        Value::Map(map) => Ok(map.lock().keys().cloned().collect()),
        Value::Range(r) => {
            let len_u128 = r.len_u128();
            let len = usize::try_from(len_u128).map_err(|_| {
                Error::new(
                    ErrorKind::LimitExceeded,
                    "range length exceeds platform limit",
                )
            })?;
            check_seq_bytes(len, limits)?;
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if let Some(v) = ops::range_get(r, i as i128) {
                    out.push(Value::Int(v));
                }
            }
            Ok(out)
        }
        Value::Iterator(iter) => {
            let mut out = Vec::new();
            while let Some(item) = iter.next_item()? {
                check_seq_bytes(out.len().saturating_add(1), limits)?;
                out.push(item);
            }
            Ok(out)
        }
        other => Err(Error::new(
            ErrorKind::Type,
            format!("'{}' object is not iterable", other.kind_name()),
        )),
    }
}
