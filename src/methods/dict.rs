//! Built-in Python 3 `dict` methods.

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::methods::{
    check_map_bytes,
    collect_iterable,
    expect_arity,
    expect_no_kwargs,
};
use crate::value::{
    SharedMap,
    Value,
};

pub(super) fn has_method(name: &str) -> bool {
    matches!(
        name,
        "get" | "keys" | "values" | "items" | "copy" | "update" | "pop" | "setdefault"
    )
}

pub(super) fn call(
    map: &SharedMap,
    method: &str,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Option<Result<Value, Error>> {
    match method {
        "get" => Some(dict_get(map, args, kwargs)),
        "keys" => Some(dict_keys(map, args, kwargs)),
        "values" => Some(dict_values(map, args, kwargs)),
        "items" => Some(dict_items(map, args, kwargs)),
        "copy" => Some(dict_copy(map, args, kwargs)),
        "update" => Some(dict_update(map, args, kwargs, limits)),
        "pop" => Some(dict_pop(map, args, kwargs)),
        "setdefault" => Some(dict_setdefault(map, args, kwargs)),
        _ => None,
    }
}

fn dict_get(map: &SharedMap, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("get", kwargs)?;
    expect_arity("get", args, 1, 2)?;
    let default = args.get(1).cloned().unwrap_or(Value::None);
    let found = map.lock().get(&args[0])?.cloned();
    Ok(found.unwrap_or(default))
}

fn dict_keys(map: &SharedMap, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("keys", kwargs)?;
    expect_arity("keys", args, 0, 0)?;
    let keys: Vec<Value> = map.lock().keys().cloned().collect();
    Ok(Value::list(keys))
}

fn dict_values(map: &SharedMap, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("values", kwargs)?;
    expect_arity("values", args, 0, 0)?;
    let values: Vec<Value> = map.lock().values().cloned().collect();
    Ok(Value::list(values))
}

fn dict_items(map: &SharedMap, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("items", kwargs)?;
    expect_arity("items", args, 0, 0)?;
    let pairs: Vec<Value> = map
        .lock()
        .iter()
        .map(|(k, v)| Value::tuple([k.clone(), v.clone()]))
        .collect();
    Ok(Value::list(pairs))
}

fn dict_copy(map: &SharedMap, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("copy", kwargs)?;
    expect_arity("copy", args, 0, 0)?;
    let cloned = map.lock().clone();
    Ok(Value::map(cloned))
}

fn dict_update(
    map: &SharedMap,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_arity("update", args, 0, 1)?;

    // Snapshot entries before locking `map` so `d.update(d)` cannot deadlock.
    let mut incoming: Vec<(Value, Value)> = Vec::new();
    if let Some(source) = args.first() {
        match source {
            Value::Map(other) => {
                incoming.extend(other.snapshot_entries());
            }
            other => {
                let items = collect_iterable(other, limits)?;
                for (idx, item) in items.into_iter().enumerate() {
                    let pair = collect_iterable(&item, limits).map_err(|_| {
                        Error::new(
                            ErrorKind::Type,
                            format!(
                                "cannot convert dictionary update sequence element #{idx} to a sequence"
                            ),
                        )
                    })?;
                    if pair.len() != 2 {
                        return Err(Error::new(
                            ErrorKind::InvalidOperation,
                            format!(
                                "dictionary update sequence element #{idx} has length {}; 2 is required",
                                pair.len()
                            ),
                        ));
                    }
                    let mut it = pair.into_iter();
                    let k = it.next().expect("checked pair.len() == 2");
                    let v = it.next().expect("checked pair.len() == 2");
                    incoming.push((k, v));
                }
            }
        }
    }

    let mut guard = map.lock();
    for (k, v) in incoming {
        if !guard.contains_key(&k)? {
            let next_len = guard
                .len()
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "mapping size overflow"))?;
            check_map_bytes(next_len, limits)?;
        }
        guard.insert(k, v)?;
    }
    for (k, v) in kwargs.iter() {
        if !guard.contains_key(k)? {
            let next_len = guard
                .len()
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "mapping size overflow"))?;
            check_map_bytes(next_len, limits)?;
        }
        guard.insert(k.clone(), v.clone())?;
    }
    Ok(Value::None)
}

fn dict_pop(map: &SharedMap, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("pop", kwargs)?;
    expect_arity("pop", args, 1, 2)?;
    let removed = map.lock().remove(&args[0])?;
    if let Some(val) = removed {
        Ok(val)
    } else if let Some(default) = args.get(1) {
        Ok(default.clone())
    } else {
        Err(Error::new(
            ErrorKind::Key,
            format!("key not found: {}", args[0]),
        ))
    }
}

fn dict_setdefault(map: &SharedMap, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("setdefault", kwargs)?;
    expect_arity("setdefault", args, 1, 2)?;
    let default = args.get(1).cloned().unwrap_or(Value::None);
    let mut guard = map.lock();
    if let Some(existing) = guard.get(&args[0])? {
        return Ok(existing.clone());
    }
    guard.insert(args[0].clone(), default.clone())?;
    Ok(default)
}
