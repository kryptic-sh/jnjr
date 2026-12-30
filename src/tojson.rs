//! Insertion-order preserving JSON serializer (`tojson` filter and global
//! function) matching Python `json.dumps` / Hugging Face chat-template
//! semantics.

#[cfg(test)]
mod tests;

use std::fmt::Write;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::filters::{
    bind_params,
    push_checked,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::pystr::{
    float_repr,
    py_str_with_limit,
};
use crate::value::Value;

const DEFAULT_ITEM_SEP: &str = ", ";
const DEFAULT_ITEM_SEP_INDENTED: &str = ",";
const DEFAULT_KEY_SEP: &str = ": ";

/// Layout configuration for a `tojson` call.
struct JsonLayout {
    indent: Option<String>,
    item_sep: String,
    key_sep: String,
    ensure_ascii: bool,
    sort_keys: bool,
}

/// Built-in Jinja2 `tojson` filter.
///
/// Rejects [`Value::Undefined`] with [`ErrorKind::Undefined`]; all other values
/// are serialized as JSON. Accepts `(ensure_ascii=False,
/// indent=None, separators=None, sort_keys=False)` by keyword or position.
///
/// # Errors
///
/// Returns [`ErrorKind::Undefined`] if `value` is undefined,
/// [`ErrorKind::Type`] for invalid arguments, [`ErrorKind::InvalidOperation`]
/// on cyclic containers, [`ErrorKind::MaxDepthExceeded`] when nesting exceeds
/// `limits.max_nesting_depth`, or [`ErrorKind::LimitExceeded`] when `indent`
/// or output size exceeds `limits`.
pub fn filter_tojson(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    if value.is_undefined() {
        return Err(Error::new(
            ErrorKind::Undefined,
            "tojson: the value is undefined",
        ));
    }
    serialize_tojson(&value, args, kwargs, limits)
}

/// Built-in Jinja2 `tojson(value, ensure_ascii=False, indent=None,
/// separators=None, sort_keys=False)` global function.
///
/// Emits `null` when `value` is [`Value::Undefined`].
///
/// # Errors
///
/// Returns [`ErrorKind::Type`] for missing or invalid arguments,
/// [`ErrorKind::InvalidOperation`] on cyclic containers,
/// [`ErrorKind::MaxDepthExceeded`] when nesting exceeds
/// `limits.max_nesting_depth`, or [`ErrorKind::LimitExceeded`] when `indent`
/// or output size exceeds `limits`.
pub fn global_tojson(args: &[Value], kwargs: &Map, limits: &Limits) -> Result<Value, Error> {
    if args.is_empty() {
        return Err(Error::new(
            ErrorKind::Type,
            "tojson() missing 1 required positional argument: 'value'",
        ));
    }
    serialize_tojson(&args[0], &args[1..], kwargs, limits)
}

fn serialize_tojson(
    value: &Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [ensure_ascii_arg, indent_arg, separators_arg, sort_keys_arg] = bind_params(
        "tojson",
        ["ensure_ascii", "indent", "separators", "sort_keys"],
        args,
        kwargs,
    )?;

    let ensure_ascii = ensure_ascii_arg.is_some_and(Value::is_truthy);
    let sort_keys = sort_keys_arg.is_some_and(Value::is_truthy);
    let indent = parse_indent(indent_arg, limits)?;

    let (item_sep, key_sep) = parse_separators(separators_arg, indent.is_some())?;
    let layout = JsonLayout {
        indent,
        item_sep,
        key_sep,
        ensure_ascii,
        sort_keys,
    };

    let mut out = String::new();
    let mut active_ptrs = Vec::new();
    write_json_value(&mut out, value, 0, &layout, limits, &mut active_ptrs)?;
    Ok(Value::safe_str(out))
}

fn parse_indent(indent_arg: Option<&Value>, limits: &Limits) -> Result<Option<String>, Error> {
    match indent_arg {
        None | Some(Value::None | Value::Undefined) => Ok(None),
        Some(Value::Int(n)) => {
            if *n <= 0 {
                Ok(Some(String::new()))
            } else {
                let width = usize::try_from(*n).map_err(|_| {
                    Error::new(
                        ErrorKind::LimitExceeded,
                        "tojson indent exceeds platform limit",
                    )
                })?;
                limits.check_width("tojson indent", width)?;
                Ok(Some(" ".repeat(width)))
            }
        }
        Some(Value::Bool(b)) => Ok(Some(if *b { " ".to_owned() } else { String::new() })),
        Some(Value::Str(s)) => {
            limits.check_width("tojson indent", s.len())?;
            Ok(Some(s.as_str().to_owned()))
        }
        Some(other) => Err(Error::new(
            ErrorKind::Type,
            format!(
                "tojson() indent must be int, str, or None, not '{}'",
                other.kind_name()
            ),
        )),
    }
}

fn parse_separators(sep_arg: Option<&Value>, has_indent: bool) -> Result<(String, String), Error> {
    let default_item = if has_indent {
        DEFAULT_ITEM_SEP_INDENTED
    } else {
        DEFAULT_ITEM_SEP
    };
    let Some(val) = sep_arg else {
        return Ok((default_item.to_owned(), DEFAULT_KEY_SEP.to_owned()));
    };
    if matches!(val, Value::None | Value::Undefined) {
        return Ok((default_item.to_owned(), DEFAULT_KEY_SEP.to_owned()));
    }
    let items: Vec<Value> = match val {
        Value::List(list) => list.snapshot(),
        Value::Tuple(_) | Value::GroupTuple(_) => val.as_tuple().unwrap_or(&[]).to_vec(),
        other => {
            return Err(Error::new(
                ErrorKind::Type,
                format!(
                    "tojson() separators must be a 2-sequence of strings, not '{}'",
                    other.kind_name()
                ),
            ));
        }
    };
    if items.len() != 2 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!(
                "tojson() separators must have length 2, got {}",
                items.len()
            ),
        ));
    }
    let item_sep = items[0].as_str().ok_or_else(|| {
        Error::new(
            ErrorKind::Type,
            format!(
                "tojson() item separator must be str, not '{}'",
                items[0].kind_name()
            ),
        )
    })?;
    let key_sep = items[1].as_str().ok_or_else(|| {
        Error::new(
            ErrorKind::Type,
            format!(
                "tojson() key separator must be str, not '{}'",
                items[1].kind_name()
            ),
        )
    })?;
    Ok((item_sep.to_owned(), key_sep.to_owned()))
}

fn write_json_value(
    out: &mut String,
    value: &Value,
    level: usize,
    layout: &JsonLayout,
    limits: &Limits,
    active_ptrs: &mut Vec<usize>,
) -> Result<(), Error> {
    match value {
        Value::None | Value::Undefined => push_checked(out, "null", limits),
        Value::Bool(b) => push_checked(out, if *b { "true" } else { "false" }, limits),
        Value::Int(i) => push_checked(out, &i.to_string(), limits),
        Value::Float(f) => push_checked(out, &json_float_repr(*f), limits),
        Value::Str(s) => write_json_string(out, s.as_str(), layout.ensure_ascii, limits),
        Value::List(list) => {
            let ptr = list.ptr_id();
            if active_ptrs.contains(&ptr) {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "Circular reference detected",
                ));
            }
            limits.check_nesting_depth(level)?;
            let items = list.snapshot();
            active_ptrs.push(ptr);
            let res = write_json_seq(out, &items, level, layout, limits, active_ptrs);
            active_ptrs.pop();
            res
        }
        Value::Tuple(_) | Value::GroupTuple(_) => {
            limits.check_nesting_depth(level)?;
            let items = value.as_tuple().unwrap_or(&[]);
            write_json_seq(out, items, level, layout, limits, active_ptrs)
        }
        Value::Range(r) => {
            limits.check_nesting_depth(level)?;
            let len_u128 = r.len_u128();
            let len = usize::try_from(len_u128).map_err(|_| {
                Error::new(
                    ErrorKind::LimitExceeded,
                    "tojson: range length exceeds platform limit",
                )
            })?;
            push_checked(out, "[", limits)?;
            for i in 0..len {
                if i > 0 {
                    push_checked(out, &layout.item_sep, limits)?;
                }
                write_line_break(out, level + 1, layout, limits)?;
                if let Some(n) = crate::ops::range_get(r, i as i128) {
                    push_checked(out, &n.to_string(), limits)?;
                }
            }
            if len > 0 {
                write_line_break(out, level, layout, limits)?;
            }
            push_checked(out, "]", limits)
        }
        Value::Iterator(iter) => {
            limits.check_nesting_depth(level)?;
            let mut items = Vec::new();
            while let Some(item) = iter.next_item()? {
                crate::methods::check_seq_bytes(items.len().saturating_add(1), limits)?;
                items.push(item);
            }
            write_json_seq(out, &items, level, layout, limits, active_ptrs)
        }
        Value::Map(map) => {
            let ptr = map.ptr_id();
            if active_ptrs.contains(&ptr) {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "Circular reference detected",
                ));
            }
            limits.check_nesting_depth(level)?;
            let entries = map.snapshot_entries();
            active_ptrs.push(ptr);
            let res = write_json_object(out, entries, level, layout, limits, active_ptrs);
            active_ptrs.pop();
            res
        }
        Value::Namespace(ns) => {
            let ptr = ns.ptr_id();
            if active_ptrs.contains(&ptr) {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "Circular reference detected",
                ));
            }
            limits.check_nesting_depth(level)?;
            let entries = ns.snapshot_entries();
            active_ptrs.push(ptr);
            let res = write_json_object(out, entries, level, layout, limits, active_ptrs);
            active_ptrs.pop();
            res
        }
        Value::Bytes(_) | Value::Callable(_) | Value::Loop(_) => push_checked(out, "null", limits),
    }
}

fn write_json_seq(
    out: &mut String,
    items: &[Value],
    level: usize,
    layout: &JsonLayout,
    limits: &Limits,
    active_ptrs: &mut Vec<usize>,
) -> Result<(), Error> {
    push_checked(out, "[", limits)?;
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            push_checked(out, &layout.item_sep, limits)?;
        }
        write_line_break(out, level + 1, layout, limits)?;
        write_json_value(out, item, level + 1, layout, limits, active_ptrs)?;
    }
    if !items.is_empty() {
        write_line_break(out, level, layout, limits)?;
    }
    push_checked(out, "]", limits)
}

fn write_json_object(
    out: &mut String,
    entries: Vec<(Value, Value)>,
    level: usize,
    layout: &JsonLayout,
    limits: &Limits,
    active_ptrs: &mut Vec<usize>,
) -> Result<(), Error> {
    let mut keyed: Vec<(String, Value)> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let key_str = format_json_key(&k, limits)?;
        keyed.push((key_str, v));
    }
    if layout.sort_keys {
        keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
    }

    push_checked(out, "{", limits)?;
    for (i, (key, val)) in keyed.iter().enumerate() {
        if i > 0 {
            push_checked(out, &layout.item_sep, limits)?;
        }
        write_line_break(out, level + 1, layout, limits)?;
        write_json_string(out, key, layout.ensure_ascii, limits)?;
        push_checked(out, &layout.key_sep, limits)?;
        write_json_value(out, val, level + 1, layout, limits, active_ptrs)?;
    }
    if !keyed.is_empty() {
        write_line_break(out, level, layout, limits)?;
    }
    push_checked(out, "}", limits)
}

fn format_json_key(key: &Value, limits: &Limits) -> Result<String, Error> {
    match key {
        Value::Str(s) => Ok(s.as_str().to_owned()),
        Value::Bool(b) => Ok(if *b { "true" } else { "false" }.to_owned()),
        Value::None | Value::Undefined => Ok("null".to_owned()),
        Value::Int(i) => Ok(i.to_string()),
        Value::Float(f) => Ok(json_float_repr(*f)),
        other => py_str_with_limit(other, limits.max_nesting_depth),
    }
}

fn write_line_break(
    out: &mut String,
    level: usize,
    layout: &JsonLayout,
    limits: &Limits,
) -> Result<(), Error> {
    let Some(unit) = &layout.indent else {
        return Ok(());
    };
    push_checked(out, "\n", limits)?;
    if unit.is_empty() || level == 0 {
        return Ok(());
    }
    let added = unit
        .len()
        .checked_mul(level)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "tojson indent size overflow"))?;
    let next_len = out
        .len()
        .checked_add(added)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "tojson output size overflow"))?;
    limits.check_repeated_bytes(next_len)?;
    out.reserve(added);
    for _ in 0..level {
        out.push_str(unit);
    }
    Ok(())
}

fn write_json_string(
    out: &mut String,
    s: &str,
    ensure_ascii: bool,
    limits: &Limits,
) -> Result<(), Error> {
    let mut escaped = String::with_capacity(s.len() + 2);
    escaped.push('"');
    for c in s.chars() {
        match c {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\u{0008}' => escaped.push_str("\\b"),
            '\u{000c}' => escaped.push_str("\\f"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                write!(escaped, "\\u{:04x}", c as u32).expect("writing to a String cannot fail");
            }
            c if ensure_ascii && !c.is_ascii() => {
                let mut buf = [0_u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    write!(escaped, "\\u{unit:04x}").expect("writing to a String cannot fail");
                }
            }
            c => escaped.push(c),
        }
    }
    escaped.push('"');
    push_checked(out, &escaped, limits)
}

fn json_float_repr(f: f64) -> String {
    if f.is_nan() {
        "NaN".to_owned()
    } else if f.is_infinite() {
        if f.is_sign_negative() {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        }
    } else {
        float_repr(f)
    }
}
