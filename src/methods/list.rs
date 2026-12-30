//! Built-in Python 3 `list` methods.

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::methods::{
    check_seq_bytes,
    clamp_index,
    collect_iterable,
    expect_arity,
    expect_no_kwargs,
    require_int,
};
use crate::ops;
use crate::value::{
    SharedList,
    Value,
};

pub(super) fn has_method(name: &str) -> bool {
    matches!(
        name,
        "append" | "extend" | "pop" | "insert" | "copy" | "count" | "index" | "reverse" | "sort"
    )
}

pub(super) fn call(
    list: &SharedList,
    method: &str,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Option<Result<Value, Error>> {
    match method {
        "append" => Some(list_append(list, args, kwargs, limits)),
        "extend" => Some(list_extend(list, args, kwargs, limits)),
        "pop" => Some(list_pop(list, args, kwargs)),
        "insert" => Some(list_insert(list, args, kwargs, limits)),
        "copy" => Some(list_copy(list, args, kwargs)),
        "count" => Some(list_count(list, args, kwargs, limits)),
        "index" => Some(list_index(list, args, kwargs, limits)),
        "reverse" => Some(list_reverse(list, args, kwargs)),
        "sort" => Some(list_sort(list, args, kwargs, limits)),
        _ => None,
    }
}

fn list_append(
    list: &SharedList,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("append", kwargs)?;
    expect_arity("append", args, 1, 1)?;
    let mut guard = list.lock();
    let next_len = guard
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "list size overflow"))?;
    check_seq_bytes(next_len, limits)?;
    guard.push(args[0].clone());
    Ok(Value::None)
}

fn list_extend(
    list: &SharedList,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("extend", kwargs)?;
    expect_arity("extend", args, 1, 1)?;
    // Collect before locking `list` so `xs.extend(xs)` cannot deadlock.
    let items = collect_iterable(&args[0], limits)?;
    let mut guard = list.lock();
    let next_len = guard
        .len()
        .checked_add(items.len())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "list size overflow"))?;
    check_seq_bytes(next_len, limits)?;
    guard.extend(items);
    Ok(Value::None)
}

fn list_pop(list: &SharedList, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("pop", kwargs)?;
    expect_arity("pop", args, 0, 1)?;
    let idx = match args.first() {
        None => -1,
        Some(v) => require_int("pop", v)?,
    };
    let mut guard = list.lock();
    let len = guard.len();
    if len == 0 {
        return Err(Error::new(ErrorKind::Index, "pop from empty list"));
    }
    let len_i = len as i128;
    let resolved = if idx < 0 { idx + len_i } else { idx };
    if resolved < 0 || resolved >= len_i {
        return Err(Error::new(ErrorKind::Index, "pop index out of range"));
    }
    Ok(guard.remove(resolved as usize))
}

fn list_insert(
    list: &SharedList,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("insert", kwargs)?;
    expect_arity("insert", args, 2, 2)?;
    let idx = require_int("insert", &args[0])?;
    let mut guard = list.lock();
    let next_len = guard
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "list size overflow"))?;
    check_seq_bytes(next_len, limits)?;
    let pos = clamp_index(idx, guard.len());
    guard.insert(pos, args[1].clone());
    Ok(Value::None)
}

fn list_copy(list: &SharedList, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("copy", kwargs)?;
    expect_arity("copy", args, 0, 0)?;
    Ok(Value::list(list.snapshot()))
}

fn list_count(
    list: &SharedList,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("count", kwargs)?;
    expect_arity("count", args, 1, 1)?;
    let snapshot = list.snapshot();
    let mut count = 0_i128;
    for item in &snapshot {
        if item.try_py_eq(&args[0], limits.max_nesting_depth)? {
            count += 1;
        }
    }
    Ok(Value::Int(count))
}

fn list_index(
    list: &SharedList,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("index", kwargs)?;
    expect_arity("index", args, 1, 3)?;
    let start_arg = args.get(1).map(|v| require_int("index", v)).transpose()?;
    let end_arg = args.get(2).map(|v| require_int("index", v)).transpose()?;
    let snapshot = list.snapshot();
    let len = snapshot.len();
    let start = start_arg.map_or(0, |i| clamp_index(i, len));
    let end = end_arg.map_or(len, |i| clamp_index(i, len));

    if start < end {
        for (i, item) in snapshot[start..end].iter().enumerate() {
            if item.try_py_eq(&args[0], limits.max_nesting_depth)? {
                return Ok(Value::Int((start + i) as i128));
            }
        }
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        format!("{} is not in list", args[0]),
    ))
}

fn list_reverse(list: &SharedList, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("reverse", kwargs)?;
    expect_arity("reverse", args, 0, 0)?;
    list.lock().reverse();
    Ok(Value::None)
}

fn list_sort(
    list: &SharedList,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_arity("sort", args, 0, 0)?;
    let mut reverse = false;
    for (k, v) in kwargs.iter() {
        let Some(k_str) = k.as_str() else {
            return Err(Error::new(
                ErrorKind::Type,
                "sort() keyword argument names must be str",
            ));
        };
        if k_str == "reverse" {
            reverse = v.is_truthy();
        } else {
            return Err(Error::new(
                ErrorKind::Type,
                format!("sort() got an unexpected keyword argument '{k_str}'"),
            ));
        }
    }

    let mut items = list.snapshot();
    if items.len() > 1 {
        stable_merge_sort(&mut items, reverse, limits)?;
    }
    *list.lock() = items;
    Ok(Value::None)
}

/// Iterative bottom-up stable merge sort using Python `<` comparison.
fn stable_merge_sort(items: &mut [Value], reverse: bool, limits: &Limits) -> Result<(), Error> {
    let n = items.len();
    let mut scratch = Vec::with_capacity(n);
    let mut width = 1_usize;

    while width < n {
        scratch.clear();
        let mut left = 0_usize;
        while left < n {
            let mid = (left + width).min(n);
            let right = (mid + width).min(n);
            let mut i = left;
            let mut j = mid;

            while i < mid && j < right {
                let take_right = if reverse {
                    ops::cmp_lt(&items[i], &items[j], limits)?
                } else {
                    ops::cmp_lt(&items[j], &items[i], limits)?
                };
                if take_right {
                    scratch.push(items[j].clone());
                    j += 1;
                } else {
                    scratch.push(items[i].clone());
                    i += 1;
                }
            }
            scratch.extend(items[i..mid].iter().cloned());
            scratch.extend(items[j..right].iter().cloned());
            left = right;
        }
        items.clone_from_slice(&scratch);
        width = width.saturating_mul(2);
    }
    Ok(())
}
