//! Built-in Jinja2 container, reduction, and attribute filters.

use std::cmp::Ordering;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::filters::{
    bind_params,
    cmp_keys,
    extract_attr,
    extract_attr_str,
    normalize_key,
    push_checked,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::methods::{
    bind_method,
    check_seq_bytes,
    collect_iterable,
    expect_arity,
    expect_no_kwargs,
};
use crate::ops;
use crate::pystr::py_str_with_limit;
use crate::value::{
    PyIterator,
    Range,
    SharedIter,
    Value,
};

pub(super) fn filter_length(value: Value, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("length", kwargs)?;
    expect_arity("length", args, 0, 0)?;
    let len: i128 = match &value {
        Value::Undefined => 0,
        Value::Str(s) => s.as_str().chars().count() as i128,
        Value::Bytes(b) => b.len() as i128,
        Value::List(list) => list.len() as i128,
        Value::Tuple(items) => items.len() as i128,
        Value::GroupTuple(_) => 2,
        Value::Map(map) => map.len() as i128,
        Value::Range(r) => i128::try_from(r.len_u128())
            .map_err(|_| Error::new(ErrorKind::LimitExceeded, "range length exceeds i128"))?,
        Value::Iterator(_) => {
            return Err(Error::new(
                ErrorKind::Type,
                "object of type 'iterator' has no len()",
            ));
        }
        other => {
            return Err(Error::new(
                ErrorKind::Type,
                format!("object of type '{}' has no len()", other.kind_name()),
            ));
        }
    };
    Ok(Value::Int(len))
}

pub(super) fn filter_first(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("first", kwargs)?;
    expect_arity("first", args, 0, 0)?;
    match &value {
        Value::Undefined => Ok(Value::Undefined),
        Value::Range(r) => Ok(ops::range_get(r, 0).map_or(Value::Undefined, Value::Int)),
        Value::Iterator(iter) => Ok(iter.next_item()?.unwrap_or(Value::Undefined)),
        _ => {
            let items = collect_iterable(&value, limits)?;
            Ok(items.into_iter().next().unwrap_or(Value::Undefined))
        }
    }
}

pub(super) fn filter_last(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("last", kwargs)?;
    expect_arity("last", args, 0, 0)?;
    match &value {
        Value::Undefined => Ok(Value::Undefined),
        Value::Range(r) => Ok(ops::range_get(r, -1).map_or(Value::Undefined, Value::Int)),
        _ => {
            let items = collect_iterable(&value, limits)?;
            Ok(items.into_iter().last().unwrap_or(Value::Undefined))
        }
    }
}

pub(super) fn filter_join(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [d_arg, attr_arg] = bind_params("join", ["d", "attribute"], args, kwargs)?;
    let sep = match d_arg {
        None => String::new(),
        Some(v) => py_str_with_limit(v, limits.max_nesting_depth)?,
    };
    let sep_safe = d_arg.is_none_or(Value::is_safe);
    let items = collect_iterable(&value, limits)?;

    let mut out = String::new();
    let mut all_safe = sep_safe && !items.is_empty();
    for (idx, item) in items.iter().enumerate() {
        let extracted = match attr_arg {
            None | Some(Value::None) => item.clone(),
            Some(attr) => extract_attr(item, attr)?,
        };
        if idx > 0 {
            push_checked(&mut out, &sep, limits)?;
        }
        all_safe &= extracted.is_safe();
        let piece = py_str_with_limit(&extracted, limits.max_nesting_depth)?;
        push_checked(&mut out, &piece, limits)?;
    }

    if all_safe {
        Ok(Value::safe_str(out))
    } else {
        Ok(Value::str(out))
    }
}

pub(super) fn filter_list(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("list", kwargs)?;
    expect_arity("list", args, 0, 0)?;
    let items = collect_iterable(&value, limits)?;
    Ok(Value::list(items))
}

struct ReverseRangeIter {
    range: Range,
    remaining: u128,
}

impl PyIterator for ReverseRangeIter {
    fn next_item(&mut self) -> Result<Option<Value>, Error> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        let idx = i128::try_from(self.remaining).map_err(|_| {
            Error::new(ErrorKind::LimitExceeded, "reverse range index exceeds i128")
        })?;
        Ok(ops::range_get(&self.range, idx).map(Value::Int))
    }

    fn remaining_len(&self) -> Option<usize> {
        usize::try_from(self.remaining).ok()
    }

    fn kind_name(&self) -> &'static str {
        "range_iterator"
    }
}

pub(super) fn filter_reverse(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("reverse", kwargs)?;
    expect_arity("reverse", args, 0, 0)?;
    match &value {
        Value::Str(s) => {
            let reversed: String = s.as_str().chars().rev().collect();
            if s.is_safe() {
                Ok(Value::safe_str(reversed))
            } else {
                Ok(Value::str(reversed))
            }
        }
        Value::Range(r) => {
            let iter = ReverseRangeIter {
                range: *r,
                remaining: r.len_u128(),
            };
            Ok(Value::Iterator(SharedIter::new(iter)))
        }
        _ => {
            let mut items = collect_iterable(&value, limits)?;
            items.reverse();
            Ok(Value::Iterator(SharedIter::from_vec(items)))
        }
    }
}

pub(super) fn filter_sort(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [reverse_arg, case_sensitive_arg, attr_arg] = bind_params(
        "sort",
        ["reverse", "case_sensitive", "attribute"],
        args,
        kwargs,
    )?;
    let reverse = reverse_arg.is_some_and(Value::is_truthy);
    let case_sensitive = case_sensitive_arg.is_some_and(Value::is_truthy);

    let items = collect_iterable(&value, limits)?;
    if items.len() <= 1 {
        return Ok(Value::list(items));
    }

    // Build sort keys up front so multi-attribute ("a,b") and dotted paths ("a.b")
    // are extracted once per item.
    let mut keyed: Vec<(Vec<Value>, usize, Value)> = Vec::with_capacity(items.len());
    for (idx, item) in items.into_iter().enumerate() {
        let keys = extract_sort_keys(&item, attr_arg, case_sensitive)?;
        keyed.push((keys, idx, item));
    }

    let mut cmp_err: Option<Error> = None;
    keyed.sort_by(|(ka, ia, _), (kb, ib, _)| {
        if cmp_err.is_some() {
            return Ordering::Equal;
        }
        for (a, b) in ka.iter().zip(kb.iter()) {
            match cmp_keys(a, b, limits) {
                Ok(Ordering::Equal) => continue,
                Ok(ord) => {
                    return if reverse { ord.reverse() } else { ord };
                }
                Err(e) => {
                    cmp_err = Some(e);
                    return Ordering::Equal;
                }
            }
        }
        // Stable tie-breaking by original index.
        ia.cmp(ib)
    });
    if let Some(err) = cmp_err {
        return Err(err);
    }

    Ok(Value::list(
        keyed.into_iter().map(|(_, _, item)| item).collect(),
    ))
}

fn extract_sort_keys(
    item: &Value,
    attr_arg: Option<&Value>,
    case_sensitive: bool,
) -> Result<Vec<Value>, Error> {
    match attr_arg {
        None | Some(Value::None) => Ok(vec![normalize_key(item, case_sensitive)]),
        Some(Value::Str(spec)) => {
            let mut keys = Vec::new();
            for part in spec.as_str().split(',') {
                let val = extract_attr_str(item, part.trim())?;
                keys.push(normalize_key(&val, case_sensitive));
            }
            Ok(keys)
        }
        Some(other) => {
            let val = extract_attr(item, other)?;
            Ok(vec![normalize_key(&val, case_sensitive)])
        }
    }
}

pub(super) fn filter_dictsort(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [case_sensitive_arg, by_arg, reverse_arg] = bind_params(
        "dictsort",
        ["case_sensitive", "by", "reverse"],
        args,
        kwargs,
    )?;
    let case_sensitive = case_sensitive_arg.is_some_and(Value::is_truthy);
    let reverse = reverse_arg.is_some_and(Value::is_truthy);
    let by_value = match by_arg {
        None => false,
        Some(v) => match v.as_str() {
            Some("key") => false,
            Some("value") => true,
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "dictsort() 'by' argument must be 'key' or 'value'",
                ));
            }
        },
    };

    let entries = match &value {
        Value::Map(map) => map.snapshot_entries(),
        Value::Undefined => Vec::new(),
        other => {
            return Err(Error::new(
                ErrorKind::Type,
                format!("dictsort() expected a mapping, got '{}'", other.kind_name()),
            ));
        }
    };
    check_seq_bytes(entries.len(), limits)?;

    let mut keyed: Vec<(Value, usize, Value, Value)> = entries
        .into_iter()
        .enumerate()
        .map(|(idx, (k, v))| {
            let sort_target = if by_value { &v } else { &k };
            (normalize_key(sort_target, case_sensitive), idx, k, v)
        })
        .collect();

    let mut cmp_err: Option<Error> = None;
    keyed.sort_by(|(ka, ia, _, _), (kb, ib, _, _)| {
        if cmp_err.is_some() {
            return Ordering::Equal;
        }
        match cmp_keys(ka, kb, limits) {
            Ok(Ordering::Equal) => ia.cmp(ib),
            Ok(ord) => {
                if reverse {
                    ord.reverse()
                } else {
                    ord
                }
            }
            Err(e) => {
                cmp_err = Some(e);
                Ordering::Equal
            }
        }
    });
    if let Some(err) = cmp_err {
        return Err(err);
    }

    let tuples: Vec<Value> = keyed
        .into_iter()
        .map(|(_, _, k, v)| Value::tuple([k, v]))
        .collect();
    Ok(Value::list(tuples))
}

pub(super) fn filter_items(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("items", kwargs)?;
    expect_arity("items", args, 0, 0)?;
    match &value {
        Value::Undefined => Ok(Value::Iterator(SharedIter::from_vec(Vec::new()))),
        Value::Map(map) => {
            let entries = map.snapshot_entries();
            check_seq_bytes(entries.len(), limits)?;
            let pairs: Vec<Value> = entries
                .into_iter()
                .map(|(k, v)| Value::tuple([k, v]))
                .collect();
            Ok(Value::Iterator(SharedIter::from_vec(pairs)))
        }
        other => Err(Error::new(
            ErrorKind::Type,
            format!("items() expected a mapping, got '{}'", other.kind_name()),
        )),
    }
}

pub(super) fn filter_unique(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [case_sensitive_arg, attr_arg] =
        bind_params("unique", ["case_sensitive", "attribute"], args, kwargs)?;
    let case_sensitive = case_sensitive_arg.is_some_and(Value::is_truthy);
    let items = collect_iterable(&value, limits)?;

    let mut seen: Vec<Value> = Vec::new();
    let mut out: Vec<Value> = Vec::new();
    for item in items {
        let raw_key = match attr_arg {
            None | Some(Value::None) => item.clone(),
            Some(attr) => extract_attr(&item, attr)?,
        };
        let key = normalize_key(&raw_key, case_sensitive);
        let mut duplicate = false;
        for prev in &seen {
            if prev.try_py_eq(&key, limits.max_nesting_depth)? {
                duplicate = true;
                break;
            }
        }
        if !duplicate {
            check_seq_bytes(out.len().saturating_add(1), limits)?;
            seen.push(key);
            out.push(item);
        }
    }
    Ok(Value::Iterator(SharedIter::from_vec(out)))
}

pub(super) fn filter_min_max(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    is_max: bool,
) -> Result<Value, Error> {
    let name = if is_max { "max" } else { "min" };
    let [case_sensitive_arg, attr_arg] =
        bind_params(name, ["case_sensitive", "attribute"], args, kwargs)?;
    let case_sensitive = case_sensitive_arg.is_some_and(Value::is_truthy);
    let items = collect_iterable(&value, limits)?;
    let mut iter = items.into_iter();
    let Some(mut best) = iter.next() else {
        return Ok(Value::Undefined);
    };
    let mut best_key = extract_single_key(&best, attr_arg, case_sensitive)?;

    for item in iter {
        let key = extract_single_key(&item, attr_arg, case_sensitive)?;
        let ord = cmp_keys(&key, &best_key, limits)?;
        let better = if is_max {
            ord == Ordering::Greater
        } else {
            ord == Ordering::Less
        };
        if better {
            best = item;
            best_key = key;
        }
    }
    Ok(best)
}

fn extract_single_key(
    item: &Value,
    attr_arg: Option<&Value>,
    case_sensitive: bool,
) -> Result<Value, Error> {
    let raw = match attr_arg {
        None | Some(Value::None) => item.clone(),
        Some(attr) => extract_attr(item, attr)?,
    };
    Ok(normalize_key(&raw, case_sensitive))
}

pub(super) fn filter_sum(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [attr_arg, start_arg] = bind_params("sum", ["attribute", "start"], args, kwargs)?;
    let mut acc = start_arg.cloned().unwrap_or(Value::Int(0));
    let items = collect_iterable(&value, limits)?;
    for item in items {
        let elem = match attr_arg {
            None | Some(Value::None) => item,
            Some(attr) => extract_attr(&item, attr)?,
        };
        acc = ops::add(&acc, &elem, limits)?;
    }
    Ok(acc)
}

pub(super) fn filter_attr(value: Value, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    let [name_arg] = bind_params("attr", ["name"], args, kwargs)?;
    let name_val = name_arg
        .ok_or_else(|| Error::new(ErrorKind::Type, "attr() missing required argument 'name'"))?;
    let Some(name) = name_val.as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!("attr() name must be str, not '{}'", name_val.kind_name()),
        ));
    };
    let resolved = match &value {
        // Jinja2 `do_attr` uses `getattr` only, never falling back to mapping keys.
        Value::Map(_) => bind_method(&value, name).unwrap_or(Value::Undefined),
        _ => ops::get_attr(&value, name),
    };
    Ok(resolved)
}

pub(super) fn filter_default(value: Value, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    let [default_arg, boolean_arg] =
        bind_params("default", ["default_value", "boolean"], args, kwargs)?;
    let boolean = boolean_arg.is_some_and(Value::is_truthy);
    let use_default = if boolean {
        !value.is_truthy()
    } else {
        value.is_undefined()
    };
    if use_default {
        Ok(default_arg.cloned().unwrap_or_else(|| Value::str("")))
    } else {
        Ok(value)
    }
}
