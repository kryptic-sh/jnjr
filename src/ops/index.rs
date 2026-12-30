//! Python/Jinja2 indexing, attribute lookup, and step slicing.

use std::sync::Arc;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::methods;
use crate::value::{
    Range,
    Value,
};

/// Jinja2 subscript lookup (`target[index]`) with Python negative indexing.
///
/// Missing keys and out-of-range indices return [`Value::Undefined`] to match
/// Jinja2 semantics (`d['missing'] is undefined`, `list[99] | default(...)`).
///
/// # Errors
///
/// Returns [`ErrorKind::Undefined`] when indexing an undefined value, or
/// [`ErrorKind::Type`] for unhashable mapping keys or non-integer sequence
/// indices.
pub fn get_item(target: &Value, index: &Value) -> Result<Value, Error> {
    match target {
        Value::Undefined => Err(Error::new(
            ErrorKind::Undefined,
            "cannot index an undefined value",
        )),
        Value::Map(map) => Ok(map.lock().get(index)?.cloned().unwrap_or(Value::Undefined)),
        Value::Namespace(ns) => {
            if let Some(key) = index.as_str() {
                Ok(ns.get(key).unwrap_or(Value::Undefined))
            } else {
                Ok(Value::Undefined)
            }
        }
        Value::List(list) => {
            let idx = require_index(index, "list")?;
            let items = list.lock();
            match resolve_index(idx, items.len()) {
                Some(i) => Ok(items[i].clone()),
                None => Ok(Value::Undefined),
            }
        }
        Value::Tuple(_) | Value::GroupTuple(_) => {
            let items = target.as_tuple().unwrap_or(&[]);
            let idx = require_index(index, "tuple")?;
            match resolve_index(idx, items.len()) {
                Some(i) => Ok(items[i].clone()),
                None => Ok(Value::Undefined),
            }
        }
        Value::Str(s) => {
            let idx = require_index(index, "string")?;
            let char_len = s.as_str().chars().count();
            match resolve_index(idx, char_len) {
                Some(i) => {
                    let ch = s.as_str().chars().nth(i).unwrap_or_default();
                    let mut buf = [0_u8; 4];
                    let text = ch.encode_utf8(&mut buf);
                    if s.is_safe() {
                        Ok(Value::safe_str(text))
                    } else {
                        Ok(Value::str(text))
                    }
                }
                None => Ok(Value::Undefined),
            }
        }
        Value::Bytes(bytes) => {
            let idx = require_index(index, "bytes")?;
            match resolve_index(idx, bytes.len()) {
                Some(i) => Ok(Value::Int(i128::from(bytes[i]))),
                None => Ok(Value::Undefined),
            }
        }
        Value::Range(range) => {
            let idx = require_index(index, "range")?;
            Ok(range_get(range, idx).map_or(Value::Undefined, Value::Int))
        }
        _ => Ok(Value::Undefined),
    }
}

/// Jinja2 attribute lookup (`target.attr`).
///
/// Matches Python Jinja2 `Environment.getattr`: built-in methods on `dict`,
/// `str`, and `list` take priority over mapping keys (returning a bound
/// callable), and non-method attributes on `dict` fall back to string key
/// lookup.
#[must_use]
pub fn get_attr(target: &Value, attr: &str) -> Value {
    match target {
        Value::Undefined => Value::Undefined,
        Value::Namespace(ns) => ns.get(attr).unwrap_or(Value::Undefined),
        Value::Map(map) => {
            if let Some(bound) = methods::bind_method(target, attr) {
                return bound;
            }
            map.lock()
                .get_str(attr)
                .cloned()
                .unwrap_or(Value::Undefined)
        }
        Value::Str(_) | Value::List(_) => {
            methods::bind_method(target, attr).unwrap_or(Value::Undefined)
        }
        Value::Loop(loop_ctx) => loop_ctx.get_attr(attr),
        Value::GroupTuple(group) => match attr {
            "grouper" => group.grouper().clone(),
            "list" => group.list().clone(),
            _ => Value::Undefined,
        },
        Value::Range(range) => match attr {
            "start" => Value::Int(range.start()),
            "stop" => Value::Int(range.stop()),
            "step" => Value::Int(range.step()),
            _ => Value::Undefined,
        },
        _ => Value::Undefined,
    }
}

/// Python sequence slicing (`target[start:stop:step]`).
///
/// # Errors
///
/// Returns [`ErrorKind::Undefined`] when slicing an undefined value,
/// [`ErrorKind::InvalidOperation`] if `step == 0`, or [`ErrorKind::Type`] if
/// `target` is not sliceable or any bound is not an integer/`None`.
pub fn slice_value(
    target: &Value,
    start: Option<&Value>,
    stop: Option<&Value>,
    step: Option<&Value>,
) -> Result<Value, Error> {
    let start_i = parse_slice_bound(start)?;
    let stop_i = parse_slice_bound(stop)?;
    let step_i = parse_slice_bound(step)?.unwrap_or(1);
    if step_i == 0 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "slice step cannot be zero",
        ));
    }

    match target {
        Value::Undefined => Err(Error::new(
            ErrorKind::Undefined,
            "cannot slice an undefined value",
        )),
        Value::List(list) => {
            let items = list.snapshot();
            let indices = slice_indices(items.len(), start_i, stop_i, step_i);
            let mut out = Vec::with_capacity(indices.len());
            for i in indices {
                out.push(items[i].clone());
            }
            Ok(Value::list(out))
        }
        Value::Tuple(_) | Value::GroupTuple(_) => {
            let items = target.as_tuple().unwrap_or(&[]);
            let indices = slice_indices(items.len(), start_i, stop_i, step_i);
            let mut out = Vec::with_capacity(indices.len());
            for i in indices {
                out.push(items[i].clone());
            }
            Ok(Value::tuple(out))
        }
        Value::Str(s) => {
            let chars: Vec<char> = s.as_str().chars().collect();
            let indices = slice_indices(chars.len(), start_i, stop_i, step_i);
            let mut out = String::with_capacity(indices.len());
            for i in indices {
                out.push(chars[i]);
            }
            if s.is_safe() {
                Ok(Value::safe_str(out))
            } else {
                Ok(Value::str(out))
            }
        }
        Value::Bytes(bytes) => {
            let indices = slice_indices(bytes.len(), start_i, stop_i, step_i);
            let mut out = Vec::with_capacity(indices.len());
            for i in indices {
                out.push(bytes[i]);
            }
            Ok(Value::Bytes(Arc::from(out)))
        }
        Value::Range(range) => slice_range(range, start_i, stop_i, step_i).map(Value::Range),
        other => Err(Error::new(
            ErrorKind::Type,
            format!("'{}' object is not subscriptable", other.kind_name()),
        )),
    }
}

/// Extract element `idx` from a [`Range`] using Python negative indexing.
#[must_use]
pub fn range_get(range: &Range, idx: i128) -> Option<i128> {
    let len = range.len_u128();
    let resolved: u128 = if idx >= 0 {
        idx as u128
    } else {
        let neg = idx.unsigned_abs();
        if neg > len {
            return None;
        }
        len - neg
    };
    if resolved >= len {
        return None;
    }
    let offset = i128::try_from(resolved).ok()?;
    let delta = offset.checked_mul(range.step())?;
    range.start().checked_add(delta)
}

fn slice_range(
    range: &Range,
    start: Option<i128>,
    stop: Option<i128>,
    step: i128,
) -> Result<Range, Error> {
    let len_u128 = range.len_u128();
    let len = i128::try_from(len_u128)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded, "range length exceeds i128"))?;
    let (s, e) = clamp_slice_bounds(len, start, stop, step);
    let new_step = range
        .step()
        .checked_mul(step)
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "range slice step overflow"))?;
    let new_start = range
        .start()
        .checked_add(
            s.checked_mul(range.step())
                .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "range slice overflow"))?,
        )
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "range slice overflow"))?;
    let new_stop = range
        .start()
        .checked_add(
            e.checked_mul(range.step())
                .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "range slice overflow"))?,
        )
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "range slice overflow"))?;
    Range::new(new_start, new_stop, new_step)
}

fn parse_slice_bound(val: Option<&Value>) -> Result<Option<i128>, Error> {
    match val {
        None | Some(Value::None) => Ok(None),
        Some(v) => v
            .as_int_coerced()
            .map(Some)
            .ok_or_else(|| Error::new(ErrorKind::Type, "slice indices must be integers or None")),
    }
}

fn clamp_slice_bounds(
    len: i128,
    start: Option<i128>,
    stop: Option<i128>,
    step: i128,
) -> (i128, i128) {
    if step > 0 {
        let s = match start {
            None => 0,
            Some(v) if v < 0 => (v + len).max(0),
            Some(v) => v.min(len),
        };
        let e = match stop {
            None => len,
            Some(v) if v < 0 => (v + len).max(0),
            Some(v) => v.min(len),
        };
        (s, e)
    } else {
        let s = match start {
            None => len - 1,
            Some(v) if v < 0 => (v + len).max(-1),
            Some(v) => v.min(len - 1),
        };
        let e = match stop {
            None => -1,
            Some(v) if v < 0 => (v + len).max(-1),
            Some(v) => v.min(len - 1),
        };
        (s, e)
    }
}

fn slice_indices(len: usize, start: Option<i128>, stop: Option<i128>, step: i128) -> Vec<usize> {
    let len_i = len as i128;
    let (s, e) = clamp_slice_bounds(len_i, start, stop, step);
    let mut out = Vec::new();
    if step > 0 {
        let mut i = s;
        while i < e {
            out.push(i as usize);
            match i.checked_add(step) {
                Some(next) => i = next,
                None => break,
            }
        }
    } else {
        let mut i = s;
        while i > e {
            out.push(i as usize);
            match i.checked_add(step) {
                Some(next) => i = next,
                None => break,
            }
        }
    }
    out
}

fn require_index(index: &Value, container: &str) -> Result<i128, Error> {
    index.as_int_coerced().ok_or_else(|| {
        Error::new(
            ErrorKind::Type,
            format!(
                "{container} indices must be integers, not {}",
                index.kind_name()
            ),
        )
    })
}

fn resolve_index(idx: i128, len: usize) -> Option<usize> {
    let len_i = len as i128;
    let resolved = if idx < 0 { idx + len_i } else { idx };
    if resolved < 0 || resolved >= len_i {
        None
    } else {
        Some(resolved as usize)
    }
}
