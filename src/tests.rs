//! Built-in Jinja2 tests (`defined`, `sequence`, `even`, `divisibleby`, etc.).

#[cfg(test)]
mod unit;

use std::sync::Arc;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::methods::{
    expect_arity,
    expect_no_kwargs,
    py_islower,
    py_isupper,
};
use crate::ops;
use crate::pystr::py_str_with_limit;
use crate::value::Value;
use crate::vm::Host;

/// Whether `name` is a built-in Jinja2 test.
#[must_use]
pub fn has_builtin_test(name: &str) -> bool {
    matches!(
        name,
        "boolean"
            | "callable"
            | "defined"
            | "divisibleby"
            | "eq"
            | "equalto"
            | "=="
            | "escaped"
            | "even"
            | "false"
            | "filter"
            | "float"
            | "ge"
            | ">="
            | "greaterthan"
            | "gt"
            | ">"
            | "in"
            | "integer"
            | "iterable"
            | "le"
            | "<="
            | "lessthan"
            | "lower"
            | "lt"
            | "<"
            | "mapping"
            | "ne"
            | "!="
            | "none"
            | "number"
            | "odd"
            | "sameas"
            | "sequence"
            | "string"
            | "test"
            | "true"
            | "undefined"
            | "upper"
    )
}

/// Dispatch a built-in Jinja2 test by `name`.
///
/// Returns `None` if `name` is not a built-in test so callers (such as
/// [`Host`] implementations) can fall back to custom tests or return an
/// unknown-test error.
///
/// # Errors
///
/// Returns any type, zero-division, arity, or nesting-depth error raised by
/// the test.
pub fn call_builtin_test(
    name: &str,
    value: &Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    host: &dyn Host,
) -> Option<Result<bool, Error>> {
    match name {
        "defined" => Some(no_args(name, args, kwargs).map(|()| !value.is_undefined())),
        "undefined" => Some(no_args(name, args, kwargs).map(|()| value.is_undefined())),
        "none" => Some(no_args(name, args, kwargs).map(|()| value.is_none())),
        "boolean" => Some(no_args(name, args, kwargs).map(|()| matches!(value, Value::Bool(_)))),
        "true" => Some(no_args(name, args, kwargs).map(|()| matches!(value, Value::Bool(true)))),
        "false" => Some(no_args(name, args, kwargs).map(|()| matches!(value, Value::Bool(false)))),
        "integer" => Some(no_args(name, args, kwargs).map(|()| matches!(value, Value::Int(_)))),
        "float" => Some(no_args(name, args, kwargs).map(|()| matches!(value, Value::Float(_)))),
        "number" => Some(
            no_args(name, args, kwargs)
                .map(|()| matches!(value, Value::Int(_) | Value::Float(_) | Value::Bool(_))),
        ),
        "string" => Some(no_args(name, args, kwargs).map(|()| matches!(value, Value::Str(_)))),
        "mapping" => Some(no_args(name, args, kwargs).map(|()| matches!(value, Value::Map(_)))),
        "sequence" => Some(no_args(name, args, kwargs).map(|()| {
            matches!(
                value,
                Value::List(_)
                    | Value::Tuple(_)
                    | Value::GroupTuple(_)
                    | Value::Str(_)
                    | Value::Bytes(_)
                    | Value::Map(_)
                    | Value::Range(_)
                    | Value::Undefined
            )
        })),
        "iterable" => Some(no_args(name, args, kwargs).map(|()| {
            matches!(
                value,
                Value::List(_)
                    | Value::Tuple(_)
                    | Value::GroupTuple(_)
                    | Value::Str(_)
                    | Value::Bytes(_)
                    | Value::Map(_)
                    | Value::Range(_)
                    | Value::Iterator(_)
                    | Value::Undefined
            )
        })),
        "callable" => Some(no_args(name, args, kwargs).map(|()| {
            matches!(value, Value::Callable(_))
                || matches!(value, Value::Loop(lp) if lp.recursive_target().is_some())
        })),
        "escaped" => Some(no_args(name, args, kwargs).map(|()| value.is_safe())),
        "even" => Some(test_even_odd(value, args, kwargs, false)),
        "odd" => Some(test_even_odd(value, args, kwargs, true)),
        "divisibleby" => Some(test_divisibleby(value, args, kwargs)),
        "eq" | "equalto" | "==" => {
            Some(one_arg(name, args, kwargs).and_then(|rhs| ops::cmp_eq(value, rhs, limits)))
        }
        "ne" | "!=" => {
            Some(one_arg(name, args, kwargs).and_then(|rhs| ops::cmp_ne(value, rhs, limits)))
        }
        "lt" | "lessthan" | "<" => {
            Some(one_arg(name, args, kwargs).and_then(|rhs| ops::cmp_lt(value, rhs, limits)))
        }
        "le" | "<=" => {
            Some(one_arg(name, args, kwargs).and_then(|rhs| ops::cmp_le(value, rhs, limits)))
        }
        "gt" | "greaterthan" | ">" => {
            Some(one_arg(name, args, kwargs).and_then(|rhs| ops::cmp_gt(value, rhs, limits)))
        }
        "ge" | ">=" => {
            Some(one_arg(name, args, kwargs).and_then(|rhs| ops::cmp_ge(value, rhs, limits)))
        }
        "in" => Some(one_arg(name, args, kwargs).and_then(|seq| ops::contains(value, seq, limits))),
        "lower" => Some(test_case(name, value, args, kwargs, limits, py_islower)),
        "upper" => Some(test_case(name, value, args, kwargs, limits, py_isupper)),
        "sameas" => Some(one_arg(name, args, kwargs).map(|other| is_same_as(value, other))),
        "filter" => Some(
            no_args(name, args, kwargs)
                .map(|()| value.as_str().is_some_and(|n| host.has_filter(n))),
        ),
        "test" => Some(
            no_args(name, args, kwargs).map(|()| value.as_str().is_some_and(|n| host.has_test(n))),
        ),
        _ => None,
    }
}

fn no_args(name: &str, args: &[Value], kwargs: &Map) -> Result<(), Error> {
    expect_no_kwargs(name, kwargs)?;
    expect_arity(name, args, 0, 0)
}

fn one_arg<'a>(name: &str, args: &'a [Value], kwargs: &Map) -> Result<&'a Value, Error> {
    expect_no_kwargs(name, kwargs)?;
    expect_arity(name, args, 1, 1)?;
    Ok(&args[0])
}

fn test_even_odd(value: &Value, args: &[Value], kwargs: &Map, odd: bool) -> Result<bool, Error> {
    let name = if odd { "odd" } else { "even" };
    no_args(name, args, kwargs)?;
    let rem = ops::modulo(value, &Value::Int(2))?;
    let is_zero = match rem {
        Value::Int(i) => i == 0,
        Value::Float(f) => f == 0.0,
        _ => false,
    };
    Ok(if odd { !is_zero } else { is_zero })
}

fn test_divisibleby(value: &Value, args: &[Value], kwargs: &Map) -> Result<bool, Error> {
    let num = one_arg("divisibleby", args, kwargs)?;
    let rem = ops::modulo(value, num)?;
    match rem {
        Value::Int(i) => Ok(i == 0),
        Value::Float(f) => Ok(f == 0.0),
        other => Err(Error::new(
            ErrorKind::Type,
            format!("unexpected modulo result type '{}'", other.kind_name()),
        )),
    }
}

fn test_case(
    name: &str,
    value: &Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    pred: fn(&str) -> bool,
) -> Result<bool, Error> {
    no_args(name, args, kwargs)?;
    let text = py_str_with_limit(value, limits.max_nesting_depth)?;
    Ok(pred(&text))
}

fn is_same_as(lhs: &Value, rhs: &Value) -> bool {
    match (lhs, rhs) {
        (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
        (Value::Str(a), Value::Str(b)) => {
            Arc::ptr_eq(a.as_arc(), b.as_arc()) || a.as_str() == b.as_str()
        }
        (Value::Bytes(a), Value::Bytes(b)) => Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref(),
        (Value::List(a), Value::List(b)) => a.ptr_eq(b),
        (Value::Tuple(a), Value::Tuple(b)) => Arc::ptr_eq(a, b),
        (Value::GroupTuple(a), Value::GroupTuple(b)) => a.ptr_eq(b),
        (Value::Map(a), Value::Map(b)) => a.ptr_eq(b),
        (Value::Range(a), Value::Range(b)) => a == b,
        (Value::Namespace(a), Value::Namespace(b)) => a.ptr_eq(b),
        (Value::Iterator(a), Value::Iterator(b)) => a.ptr_eq(b),
        (Value::Callable(a), Value::Callable(b)) => a.same_target(b),
        (Value::Loop(a), Value::Loop(b)) => a.ptr_eq(b),
        _ => false,
    }
}
