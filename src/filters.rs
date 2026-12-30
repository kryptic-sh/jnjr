//! Built-in Jinja2 filters (`string`, `container`, `functional`, and numeric).

mod container;
mod functional;
mod string;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::format;
use crate::limits::Limits;
use crate::map::Map;
use crate::ops;
use crate::pynum;
use crate::tojson;
use crate::value::Value;
use crate::vm::Host;

/// Whether `name` is a built-in Jinja2 filter.
#[must_use]
pub fn has_builtin_filter(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "attr"
            | "batch"
            | "capitalize"
            | "center"
            | "count"
            | "d"
            | "default"
            | "dictsort"
            | "e"
            | "escape"
            | "first"
            | "float"
            | "format"
            | "groupby"
            | "indent"
            | "int"
            | "items"
            | "join"
            | "last"
            | "length"
            | "list"
            | "lower"
            | "map"
            | "max"
            | "min"
            | "reject"
            | "rejectattr"
            | "replace"
            | "reverse"
            | "round"
            | "safe"
            | "select"
            | "selectattr"
            | "slice"
            | "sort"
            | "string"
            | "striptags"
            | "sum"
            | "title"
            | "tojson"
            | "trim"
            | "truncate"
            | "unique"
            | "upper"
            | "urlencode"
            | "wordcount"
    )
}

/// Dispatch a built-in Jinja2 filter by `name`.
///
/// Returns `None` if `name` is not a built-in filter so callers (such as
/// [`crate::vm::Host`] implementations) can fall back to custom filters or
/// return an unknown-filter error.
///
/// # Errors
///
/// Returns any type, value, or resource-limit error raised by the filter.
pub fn call_builtin_filter(
    name: &str,
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    host: &dyn Host,
) -> Option<Result<Value, Error>> {
    match name {
        // Numeric filters (src/pynum.rs)
        "int" => Some(pynum::filter_int(value, args, kwargs)),
        "float" => Some(pynum::filter_float(value, args, kwargs)),
        "round" => Some(pynum::filter_round(value, args, kwargs)),
        "abs" => Some(pynum::filter_abs(value, args, kwargs)),
        // String filters (src/filters/string.rs)
        "string" => Some(string::filter_string(value, args, kwargs, limits)),
        "upper" => Some(string::filter_upper(value, args, kwargs, limits)),
        "lower" => Some(string::filter_lower(value, args, kwargs, limits)),
        "capitalize" => Some(string::filter_capitalize(value, args, kwargs, limits)),
        "title" => Some(string::filter_title(value, args, kwargs, limits)),
        "trim" => Some(string::filter_trim(value, args, kwargs, limits)),
        "replace" => Some(string::filter_replace(value, args, kwargs, limits)),
        "center" => Some(string::filter_center(value, args, kwargs, limits)),
        "indent" => Some(string::filter_indent(value, args, kwargs, limits)),
        "wordcount" => Some(string::filter_wordcount(value, args, kwargs, limits)),
        "striptags" => Some(string::filter_striptags(value, args, kwargs, limits)),
        "escape" | "e" => Some(string::filter_escape(value, args, kwargs, limits)),
        "safe" => Some(string::filter_safe(value, args, kwargs, limits)),
        "truncate" => Some(string::filter_truncate(value, args, kwargs, limits)),
        "urlencode" => Some(string::filter_urlencode(value, args, kwargs, limits)),
        // Formatting & JSON filters (src/format/printf.rs, src/tojson.rs)
        "format" => Some(format::filter_format(value, args, kwargs, limits)),
        "tojson" => Some(tojson::filter_tojson(value, args, kwargs, limits)),
        // Container filters (src/filters/container.rs)
        "length" | "count" => Some(container::filter_length(value, args, kwargs)),
        "first" => Some(container::filter_first(value, args, kwargs, limits)),
        "last" => Some(container::filter_last(value, args, kwargs, limits)),
        "join" => Some(container::filter_join(value, args, kwargs, limits)),
        "list" => Some(container::filter_list(value, args, kwargs, limits)),
        "reverse" => Some(container::filter_reverse(value, args, kwargs, limits)),
        "sort" => Some(container::filter_sort(value, args, kwargs, limits)),
        "dictsort" => Some(container::filter_dictsort(value, args, kwargs, limits)),
        "items" => Some(container::filter_items(value, args, kwargs, limits)),
        "unique" => Some(container::filter_unique(value, args, kwargs, limits)),
        "min" => Some(container::filter_min_max(
            value, args, kwargs, limits, false,
        )),
        "max" => Some(container::filter_min_max(value, args, kwargs, limits, true)),
        "sum" => Some(container::filter_sum(value, args, kwargs, limits)),
        "attr" => Some(container::filter_attr(value, args, kwargs)),
        "default" | "d" => Some(container::filter_default(value, args, kwargs)),
        // Functional / grouping filters (src/filters/functional.rs)
        "map" => Some(functional::filter_map(value, args, kwargs, limits, host)),
        "select" => Some(functional::filter_select_reject(
            value, args, kwargs, limits, host, false,
        )),
        "reject" => Some(functional::filter_select_reject(
            value, args, kwargs, limits, host, true,
        )),
        "selectattr" => Some(functional::filter_select_reject_attr(
            value, args, kwargs, limits, host, false,
        )),
        "rejectattr" => Some(functional::filter_select_reject_attr(
            value, args, kwargs, limits, host, true,
        )),
        "batch" => Some(functional::filter_batch(value, args, kwargs, limits)),
        "slice" => Some(functional::filter_slice(value, args, kwargs, limits)),
        "groupby" => Some(functional::filter_groupby(value, args, kwargs, limits)),
        _ => None,
    }
}

/// Bind positional and keyword arguments into fixed parameter slots.
pub(crate) fn bind_params<'a, const N: usize>(
    filter_name: &str,
    param_names: [&str; N],
    args: &'a [Value],
    kwargs: &'a Map,
) -> Result<[Option<&'a Value>; N], Error> {
    if args.len() > N {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "{filter_name}() takes at most {N} positional argument{}, got {}",
                if N == 1 { "" } else { "s" },
                args.len()
            ),
        ));
    }
    let mut bound: [Option<&'a Value>; N] = [None; N];
    for (i, arg) in args.iter().enumerate() {
        bound[i] = Some(arg);
    }
    for (k, v) in kwargs.iter() {
        let Some(k_str) = k.as_str() else {
            return Err(Error::new(
                ErrorKind::Type,
                format!("{filter_name}() keyword argument names must be str"),
            ));
        };
        let Some(idx) = param_names.iter().position(|&p| p == k_str) else {
            return Err(Error::new(
                ErrorKind::Type,
                format!("{filter_name}() got an unexpected keyword argument '{k_str}'"),
            ));
        };
        if bound[idx].is_some() {
            return Err(Error::new(
                ErrorKind::Type,
                format!("{filter_name}() got multiple values for argument '{k_str}'"),
            ));
        }
        bound[idx] = Some(v);
    }
    Ok(bound)
}

/// Extract an attribute or index path from `item`, supporting dotted paths
/// (`"a.b.0"`) and integer indices (`0`), matching Jinja2's `make_attrgetter`.
pub(crate) fn extract_attr(item: &Value, attr: &Value) -> Result<Value, Error> {
    match attr {
        Value::Int(_) | Value::Bool(_) => ops::get_item(item, attr),
        Value::Str(path) => extract_attr_str(item, path.as_str()),
        other => Err(Error::new(
            ErrorKind::Type,
            format!(
                "attribute name must be str or int, not '{}'",
                other.kind_name()
            ),
        )),
    }
}

/// Extract a dotted attribute path (`"a.b"` or `"a.0.b"`) from `item`.
pub(crate) fn extract_attr_str(item: &Value, path: &str) -> Result<Value, Error> {
    let mut current = item.clone();
    for segment in path.split('.') {
        if current.is_undefined() {
            return Ok(Value::Undefined);
        }
        let next = if let Ok(idx) = segment.parse::<i128>() {
            match &current {
                Value::List(_)
                | Value::Tuple(_)
                | Value::GroupTuple(_)
                | Value::Str(_)
                | Value::Bytes(_)
                | Value::Range(_) => ops::get_item(&current, &Value::Int(idx))?,
                Value::Map(map) => {
                    if let Some(v) = map.lock().get_str(segment).cloned() {
                        v
                    } else {
                        ops::get_item(&current, &Value::Int(idx))?
                    }
                }
                _ => ops::get_attr(&current, segment),
            }
        } else {
            ops::get_attr(&current, segment)
        };
        current = next;
    }
    Ok(current)
}

/// Normalize a value for case-insensitive comparison when `case_sensitive` is false.
pub(crate) fn normalize_key(value: &Value, case_sensitive: bool) -> Value {
    if case_sensitive {
        return value.clone();
    }
    match value {
        Value::Str(s) => Value::str(s.as_str().to_lowercase()),
        other => other.clone(),
    }
}

/// Compare two sort/min/max keys using Python ordering semantics.
pub(crate) fn cmp_keys(lhs: &Value, rhs: &Value, limits: &Limits) -> Result<Ordering, Error> {
    if ops::cmp_lt(lhs, rhs, limits)? {
        Ok(Ordering::Less)
    } else if ops::cmp_gt(lhs, rhs, limits)? {
        Ok(Ordering::Greater)
    } else {
        Ok(Ordering::Equal)
    }
}

/// Push `piece` into `out` while enforcing `limits.max_repeated_bytes`.
pub(crate) fn push_checked(out: &mut String, piece: &str, limits: &Limits) -> Result<(), Error> {
    let next_len = out
        .len()
        .checked_add(piece.len())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "string size overflow"))?;
    limits.check_repeated_bytes(next_len)?;
    out.push_str(piece);
    Ok(())
}
