//! Built-in Jinja2 global functions (`range`, `namespace`, `dict`, `cycler`,
//! `joiner`, `lipsum`, and `raise_exception`).

#[cfg(test)]
mod tests;

use std::sync::atomic::{
    AtomicBool,
    Ordering,
};
use std::sync::{
    Arc,
    Mutex,
    PoisonError,
};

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
use crate::methods::{
    check_map_bytes,
    collect_iterable,
    expect_arity,
    expect_no_kwargs,
    require_int,
};
use crate::pystr::py_str;
use crate::tojson;
use crate::value::{
    Callable,
    Namespace,
    Range,
    Value,
};

/// Resolve a built-in Jinja2 global function by `name`.
#[must_use]
pub fn get_builtin_global(name: &str) -> Option<Value> {
    match name {
        "range" | "namespace" | "dict" | "cycler" | "joiner" | "lipsum" | "raise_exception"
        | "tojson" => Some(Value::Callable(Callable::builtin_global(name))),
        _ => None,
    }
}

/// Dispatch a built-in Jinja2 global function by `name` under active render
/// [`Limits`].
///
/// # Errors
///
/// Returns any type, invalid-operation, resource-limit, or [`ErrorKind::Raised`]
/// error produced by the global function.
pub fn call_builtin_global(
    name: &str,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Option<Result<Value, Error>> {
    match name {
        "range" => Some(global_range(args, kwargs)),
        "namespace" => Some(global_namespace(args, kwargs, limits)),
        "dict" => Some(global_dict(args, kwargs, limits)),
        "cycler" => Some(global_cycler(args, kwargs)),
        "joiner" => Some(global_joiner(args, kwargs)),
        "lipsum" => Some(global_lipsum(args, kwargs, limits)),
        "raise_exception" => Some(global_raise_exception(args, kwargs)),
        "tojson" => Some(tojson::global_tojson(args, kwargs, limits)),
        _ => None,
    }
}

fn global_range(args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("range", kwargs)?;
    expect_arity("range", args, 1, 3)?;
    let (start, stop, step) = match args.len() {
        1 => (0, require_int("range", &args[0])?, 1),
        2 => (
            require_int("range", &args[0])?,
            require_int("range", &args[1])?,
            1,
        ),
        3 => (
            require_int("range", &args[0])?,
            require_int("range", &args[1])?,
            require_int("range", &args[2])?,
        ),
        _ => unreachable!("checked by expect_arity"),
    };
    Range::new(start, stop, step).map(Value::Range)
}

fn global_namespace(args: &[Value], kwargs: &Map, limits: &Limits) -> Result<Value, Error> {
    let mut map = Map::new();
    for arg in args {
        match arg {
            Value::Map(m) => {
                for (k, v) in m.snapshot_entries() {
                    let Some(key_str) = k.as_str() else {
                        return Err(Error::new(
                            ErrorKind::Type,
                            format!("namespace() keys must be strings, not '{}'", k.kind_name()),
                        ));
                    };
                    check_map_bytes(map.len().saturating_add(1), limits)?;
                    map.insert_str(key_str, v);
                }
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!(
                        "namespace() positional arguments must be mappings, not '{}'",
                        other.kind_name()
                    ),
                ));
            }
        }
    }
    for (k, v) in kwargs.iter() {
        if let Some(key_str) = k.as_str() {
            check_map_bytes(map.len().saturating_add(1), limits)?;
            map.insert_str(key_str, v.clone());
        }
    }
    Ok(Value::Namespace(Namespace::from_map(map)))
}

fn global_dict(args: &[Value], kwargs: &Map, limits: &Limits) -> Result<Value, Error> {
    expect_arity("dict", args, 0, 1)?;
    let mut map = Map::new();
    if let Some(first) = args.first() {
        match first {
            Value::Map(src) => {
                let entries = src.snapshot_entries();
                check_map_bytes(entries.len(), limits)?;
                for (k, v) in entries {
                    map.insert(k, v)?;
                }
            }
            other => {
                let items = collect_iterable(other, limits)?;
                for item in items {
                    let pair = collect_iterable(&item, limits)?;
                    if pair.len() != 2 {
                        return Err(Error::new(
                            ErrorKind::InvalidOperation,
                            format!(
                                "dictionary update sequence element has length {}; 2 is required",
                                pair.len()
                            ),
                        ));
                    }
                    check_map_bytes(map.len().saturating_add(1), limits)?;
                    map.insert(pair[0].clone(), pair[1].clone())?;
                }
            }
        }
    }
    for (k, v) in kwargs.iter() {
        check_map_bytes(map.len().saturating_add(1), limits)?;
        map.insert(k.clone(), v.clone())?;
    }
    Ok(Value::map(map))
}

fn global_cycler(args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("cycler", kwargs)?;
    if args.is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "at least one item has to be provided",
        ));
    }

    let items: Arc<[Value]> = Arc::from(args.to_vec());
    let pos = Arc::new(Mutex::new(0_usize));
    let ns = Namespace::new();
    ns.set("current", items[0].clone());

    let next_items = Arc::clone(&items);
    let next_pos = Arc::clone(&pos);
    let next_ns = ns.clone();
    let next_fn = Callable::native("next", move |call_args, call_kwargs| {
        expect_no_kwargs("cycler.next", call_kwargs)?;
        expect_arity("cycler.next", call_args, 0, 0)?;
        let mut idx = next_pos.lock().unwrap_or_else(PoisonError::into_inner);
        let rv = next_items[*idx].clone();
        *idx = (*idx + 1) % next_items.len();
        next_ns.set("current", next_items[*idx].clone());
        Ok(rv)
    });

    let reset_items = Arc::clone(&items);
    let reset_pos = Arc::clone(&pos);
    let reset_ns = ns.clone();
    let reset_fn = Callable::native("reset", move |call_args, call_kwargs| {
        expect_no_kwargs("cycler.reset", call_kwargs)?;
        expect_arity("cycler.reset", call_args, 0, 0)?;
        let mut idx = reset_pos.lock().unwrap_or_else(PoisonError::into_inner);
        *idx = 0;
        reset_ns.set("current", reset_items[0].clone());
        Ok(Value::None)
    });

    ns.set("next", Value::Callable(next_fn));
    ns.set("reset", Value::Callable(reset_fn));
    Ok(Value::Namespace(ns))
}

fn global_joiner(args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    let [sep_arg] = bind_params("joiner", ["sep"], args, kwargs)?;
    let sep = match sep_arg {
        None => Value::str(", "),
        Some(v) => Value::str(py_str(v)?),
    };
    let used = Arc::new(AtomicBool::new(false));
    let callable = Callable::native("joiner", move |call_args, call_kwargs| {
        expect_no_kwargs("joiner", call_kwargs)?;
        expect_arity("joiner", call_args, 0, 0)?;
        if !used.swap(true, Ordering::SeqCst) {
            Ok(Value::str(""))
        } else {
            Ok(sep.clone())
        }
    });
    Ok(Value::Callable(callable))
}

const LOREM_WORDS: &[&str] = &[
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
    "elit",
    "sed",
    "do",
    "eiusmod",
    "tempor",
    "incididunt",
    "ut",
    "labore",
    "et",
    "dolore",
    "magna",
    "aliqua",
    "enim",
    "ad",
    "minim",
    "veniam",
    "quis",
    "nostrud",
    "exercitation",
    "ullamco",
    "laboris",
    "nisi",
    "aliquip",
    "ex",
    "ea",
    "commodo",
    "consequat",
    "duis",
    "aute",
    "irure",
    "in",
    "reprehenderit",
    "voluptate",
    "velit",
    "esse",
    "cillum",
    "fugiat",
    "nulla",
    "pariatur",
    "excepteur",
    "sint",
    "occaecat",
    "cupidatat",
    "non",
    "proident",
    "sunt",
    "culpa",
    "qui",
    "officia",
    "deserunt",
    "mollit",
    "anim",
    "id",
    "est",
    "laborum",
];

fn global_lipsum(args: &[Value], kwargs: &Map, limits: &Limits) -> Result<Value, Error> {
    let [n_arg, html_arg, min_arg, max_arg] =
        bind_params("lipsum", ["n", "html", "min", "max"], args, kwargs)?;

    let n_i = match n_arg {
        None => 5_i128,
        Some(v) => require_int("lipsum", v)?,
    };
    let html = html_arg.is_none_or(Value::is_truthy);
    let min_i = match min_arg {
        None => 20_i128,
        Some(v) => require_int("lipsum", v)?,
    };
    let max_i = match max_arg {
        None => 100_i128,
        Some(v) => require_int("lipsum", v)?,
    };

    if n_i < 0 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "lipsum() n must be non-negative",
        ));
    }
    if min_i < 1 || max_i < min_i {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "lipsum() requires 1 <= min <= max",
        ));
    }

    let n = usize::try_from(n_i)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded, "lipsum() n exceeds limit"))?;
    let min = usize::try_from(min_i)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded, "lipsum() min exceeds limit"))?;
    let max = usize::try_from(max_i)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded, "lipsum() max exceeds limit"))?;

    limits.check_width("lipsum n", n)?;
    limits.check_width("lipsum max", max)?;

    // Deterministic xorshift64 stream so lipsum needs zero external RNG crates.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_usize = |bound: usize| -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if bound == 0 {
            0
        } else {
            (state as usize) % bound
        }
    };

    let mut out = String::new();
    let span = max - min + 1;

    for p in 0..n {
        if p > 0 {
            push_checked(&mut out, if html { "\n" } else { "\n\n" }, limits)?;
        }
        if html {
            push_checked(&mut out, "<p>", limits)?;
        }
        let word_count = min + next_usize(span);
        for w in 0..word_count {
            if w > 0 {
                push_checked(&mut out, " ", limits)?;
            }
            let word = LOREM_WORDS[next_usize(LOREM_WORDS.len())];
            if w == 0 {
                let mut chars = word.chars();
                if let Some(first) = chars.next() {
                    let cap: String = first.to_uppercase().chain(chars).collect();
                    push_checked(&mut out, &cap, limits)?;
                }
            } else {
                push_checked(&mut out, word, limits)?;
            }
        }
        push_checked(&mut out, ".", limits)?;
        if html {
            push_checked(&mut out, "</p>", limits)?;
        }
    }

    if html {
        Ok(Value::safe_str(out))
    } else {
        Ok(Value::str(out))
    }
}

fn global_raise_exception(args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    let [msg_arg] = bind_params("raise_exception", ["message"], args, kwargs)?;
    let msg = match msg_arg {
        None => String::new(),
        Some(v) => py_str(v)?,
    };
    Err(Error::raised(msg))
}
