//! Built-in Jinja2 functional, batching, slicing, and grouping filters.

use std::cmp::Ordering;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::filters::{
    bind_params,
    cmp_keys,
    extract_attr,
    normalize_key,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::methods::{
    check_seq_bytes,
    collect_iterable,
    require_int,
};
use crate::value::{
    GroupTuple,
    SharedIter,
    SharedList,
    Value,
};
use crate::vm::Host;

pub(super) fn filter_map(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    host: &dyn Host,
) -> Result<Value, Error> {
    let items = collect_iterable(&value, limits)?;
    if args.is_empty() {
        // Attribute mode: map(attribute=..., default=...)
        let Some(attr_val) = kwargs.get_str("attribute") else {
            return Err(Error::new(
                ErrorKind::Type,
                "map() requires a filter name or 'attribute' keyword argument",
            ));
        };
        let default_val = kwargs.get_str("default");
        for (k, _) in kwargs.iter() {
            if !matches!(k.as_str(), Some("attribute" | "default")) {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!(
                        "map() got an unexpected keyword argument '{}'",
                        k.as_str().unwrap_or("<non-str>")
                    ),
                ));
            }
        }
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            check_seq_bytes(out.len().saturating_add(1), limits)?;
            let mut extracted = extract_attr(&item, attr_val)?;
            if extracted.is_undefined() {
                if let Some(def) = default_val {
                    extracted = def.clone();
                }
            }
            out.push(extracted);
        }
        return Ok(Value::Iterator(SharedIter::from_vec(out)));
    }

    // Filter mode: map('filter_name', *filter_args, **filter_kwargs)
    let Some(filter_name) = args[0].as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "map() filter name must be str, not '{}'",
                args[0].kind_name()
            ),
        ));
    };
    let filter_args = &args[1..];
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        check_seq_bytes(out.len().saturating_add(1), limits)?;
        let mapped = host.call_filter(filter_name, item, filter_args, kwargs, limits)?;
        out.push(mapped);
    }
    Ok(Value::Iterator(SharedIter::from_vec(out)))
}

pub(super) fn filter_select_reject(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    host: &dyn Host,
    reject: bool,
) -> Result<Value, Error> {
    let filter_name = if reject { "reject" } else { "select" };
    let items = collect_iterable(&value, limits)?;
    let mut out = Vec::new();

    if args.is_empty() {
        if !kwargs.is_empty() {
            return Err(Error::new(
                ErrorKind::Type,
                format!("{filter_name}() takes no keyword arguments without a test name"),
            ));
        }
        for item in items {
            let passed = item.is_truthy();
            if passed != reject {
                check_seq_bytes(out.len().saturating_add(1), limits)?;
                out.push(item);
            }
        }
        return Ok(Value::Iterator(SharedIter::from_vec(out)));
    }

    let Some(test_name) = args[0].as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "{filter_name}() test name must be str, not '{}'",
                args[0].kind_name()
            ),
        ));
    };
    let test_args = &args[1..];
    for item in items {
        let passed = host.call_test(test_name, &item, test_args, kwargs, limits)?;
        if passed != reject {
            check_seq_bytes(out.len().saturating_add(1), limits)?;
            out.push(item);
        }
    }
    Ok(Value::Iterator(SharedIter::from_vec(out)))
}

pub(super) fn filter_select_reject_attr(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    host: &dyn Host,
    reject: bool,
) -> Result<Value, Error> {
    let filter_name = if reject { "rejectattr" } else { "selectattr" };
    let Some(attr_val) = args.first() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!("{filter_name}() missing required argument 'attribute'"),
        ));
    };
    let items = collect_iterable(&value, limits)?;
    let mut out = Vec::new();

    if args.len() == 1 {
        if !kwargs.is_empty() {
            return Err(Error::new(
                ErrorKind::Type,
                format!("{filter_name}() takes no keyword arguments without a test name"),
            ));
        }
        for item in items {
            let extracted = extract_attr(&item, attr_val)?;
            let passed = extracted.is_truthy();
            if passed != reject {
                check_seq_bytes(out.len().saturating_add(1), limits)?;
                out.push(item);
            }
        }
        return Ok(Value::Iterator(SharedIter::from_vec(out)));
    }

    let Some(test_name) = args[1].as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "{filter_name}() test name must be str, not '{}'",
                args[1].kind_name()
            ),
        ));
    };
    let test_args = &args[2..];
    for item in items {
        let extracted = extract_attr(&item, attr_val)?;
        let passed = host.call_test(test_name, &extracted, test_args, kwargs, limits)?;
        if passed != reject {
            check_seq_bytes(out.len().saturating_add(1), limits)?;
            out.push(item);
        }
    }
    Ok(Value::Iterator(SharedIter::from_vec(out)))
}

pub(super) fn filter_batch(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [linecount_arg, fill_arg] = bind_params("batch", ["linecount", "fill_with"], args, kwargs)?;
    let linecount_val = linecount_arg.ok_or_else(|| {
        Error::new(
            ErrorKind::Type,
            "batch() missing required argument 'linecount'",
        )
    })?;
    let linecount_i = require_int("batch", linecount_val)?;
    if linecount_i <= 0 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "batch() linecount must be positive",
        ));
    }
    let linecount = usize::try_from(linecount_i)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded, "batch linecount exceeds limit"))?;
    limits.check_width("batch", linecount)?;

    let fill_with = match fill_arg {
        None | Some(Value::None) => None,
        Some(v) => Some(v.clone()),
    };

    let items = collect_iterable(&value, limits)?;
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut total_items = 0_usize;

    for item in items {
        if current.len() == linecount {
            batches.push(Value::list(std::mem::take(&mut current)));
        }
        total_items = total_items.saturating_add(1);
        check_seq_bytes(total_items, limits)?;
        current.push(item);
    }

    if !current.is_empty() {
        if let Some(fill) = fill_with {
            while current.len() < linecount {
                total_items = total_items.saturating_add(1);
                check_seq_bytes(total_items, limits)?;
                current.push(fill.clone());
            }
        }
        batches.push(Value::list(current));
    }

    Ok(Value::Iterator(SharedIter::from_vec(batches)))
}

pub(super) fn filter_slice(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [slices_arg, fill_arg] = bind_params("slice", ["slices", "fill_with"], args, kwargs)?;
    let slices_val = slices_arg.ok_or_else(|| {
        Error::new(
            ErrorKind::Type,
            "slice() missing required argument 'slices'",
        )
    })?;
    let slices_i = require_int("slice", slices_val)?;
    if slices_i <= 0 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "slice() slices must be positive",
        ));
    }
    let slices = usize::try_from(slices_i)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded, "slice count exceeds limit"))?;
    limits.check_width("slice", slices)?;

    let fill_with = match fill_arg {
        None | Some(Value::None) => None,
        Some(v) => Some(v.clone()),
    };

    let seq = collect_iterable(&value, limits)?;
    let length = seq.len();
    let items_per_slice = length / slices;
    let slices_with_extra = length % slices;
    let mut offset = 0_usize;
    let mut out = Vec::with_capacity(slices);
    let mut total_items = 0_usize;

    for slice_number in 0..slices {
        let start = offset + slice_number * items_per_slice;
        if slice_number < slices_with_extra {
            offset += 1;
        }
        let end = offset + (slice_number + 1) * items_per_slice;
        let mut chunk = seq[start..end].to_vec();
        if slice_number >= slices_with_extra {
            if let Some(ref fill) = fill_with {
                chunk.push(fill.clone());
            }
        }
        total_items = total_items.saturating_add(chunk.len());
        check_seq_bytes(total_items, limits)?;
        out.push(Value::list(chunk));
    }

    Ok(Value::Iterator(SharedIter::from_vec(out)))
}

pub(super) fn filter_groupby(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [attr_arg, default_arg, case_sensitive_arg] = bind_params(
        "groupby",
        ["attribute", "default", "case_sensitive"],
        args,
        kwargs,
    )?;
    let attr_val = attr_arg.ok_or_else(|| {
        Error::new(
            ErrorKind::Type,
            "groupby() missing required argument 'attribute'",
        )
    })?;
    let case_sensitive = case_sensitive_arg.is_some_and(Value::is_truthy);
    let items = collect_iterable(&value, limits)?;
    if items.is_empty() {
        return Ok(Value::list(Vec::new()));
    }

    let mut keyed: Vec<(Value, Value, usize, Value)> = Vec::with_capacity(items.len());
    for (idx, item) in items.into_iter().enumerate() {
        let mut grouper = extract_attr(&item, attr_val)?;
        if grouper.is_undefined() {
            if let Some(def) = default_arg {
                grouper = def.clone();
            }
        }
        let sort_key = normalize_key(&grouper, case_sensitive);
        keyed.push((sort_key, grouper, idx, item));
    }

    let mut cmp_err: Option<Error> = None;
    keyed.sort_by(|(ka, _, ia, _), (kb, _, ib, _)| {
        if cmp_err.is_some() {
            return Ordering::Equal;
        }
        match cmp_keys(ka, kb, limits) {
            Ok(Ordering::Equal) => ia.cmp(ib),
            Ok(ord) => ord,
            Err(e) => {
                cmp_err = Some(e);
                Ordering::Equal
            }
        }
    });
    if let Some(err) = cmp_err {
        return Err(err);
    }

    let mut groups: Vec<Value> = Vec::new();
    let mut current_key: Option<Value> = None;
    let mut current_grouper: Option<Value> = None;
    let mut current_items: Vec<Value> = Vec::new();

    for (sort_key, grouper, _, item) in keyed {
        let same = match &current_key {
            Some(prev) => prev.try_py_eq(&sort_key, limits.max_nesting_depth)?,
            None => false,
        };
        if same {
            current_items.push(item);
        } else {
            if let Some(prev_grouper) = current_grouper.take() {
                groups.push(Value::GroupTuple(GroupTuple::new(
                    prev_grouper,
                    SharedList::new(std::mem::take(&mut current_items)),
                )));
            }
            current_key = Some(sort_key);
            current_grouper = Some(grouper);
            current_items.push(item);
        }
    }
    if let Some(prev_grouper) = current_grouper {
        groups.push(Value::GroupTuple(GroupTuple::new(
            prev_grouper,
            SharedList::new(current_items),
        )));
    }

    Ok(Value::list(groups))
}
