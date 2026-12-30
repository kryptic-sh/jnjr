//! Python 3 / Jinja2 `str()`, `repr()`, `float_repr`, and `str.isspace` semantics.

mod float;
#[cfg(test)]
mod tests;

use std::fmt::Write;

pub use float::float_repr;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::DEFAULT_MAX_NESTING_DEPTH;
use crate::value::{
    Callable,
    Value,
};

/// Python `str(value)` with Jinja2's `Undefined` handling (`""`) and default nesting depth.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if container nesting exceeds
/// [`DEFAULT_MAX_NESTING_DEPTH`].
pub fn py_str(value: &Value) -> Result<String, Error> {
    py_str_with_limit(value, DEFAULT_MAX_NESTING_DEPTH)
}

/// Python `str(value)` enforcing an explicit `max_nesting_depth`.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if container nesting reaches `max_nesting_depth`.
pub fn py_str_with_limit(value: &Value, max_nesting_depth: usize) -> Result<String, Error> {
    match value {
        Value::Undefined => Ok(String::new()),
        Value::Str(s) => Ok(s.as_str().to_owned()),
        other => py_repr_with_limit(other, max_nesting_depth),
    }
}

/// Python `repr(value)` using [`DEFAULT_MAX_NESTING_DEPTH`].
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if container nesting exceeds
/// [`DEFAULT_MAX_NESTING_DEPTH`].
pub fn py_repr(value: &Value) -> Result<String, Error> {
    py_repr_with_limit(value, DEFAULT_MAX_NESTING_DEPTH)
}

/// Python `repr(value)` enforcing an explicit `max_nesting_depth`.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if container nesting reaches `max_nesting_depth`.
pub fn py_repr_with_limit(value: &Value, max_nesting_depth: usize) -> Result<String, Error> {
    let mut out = String::new();
    let mut active_ptrs = Vec::new();
    write_repr(&mut out, value, 0, max_nesting_depth, &mut active_ptrs)?;
    Ok(out)
}

fn write_repr(
    out: &mut String,
    value: &Value,
    level: usize,
    max_depth: usize,
    active_ptrs: &mut Vec<usize>,
) -> Result<(), Error> {
    match value {
        Value::Undefined => out.push_str("Undefined"),
        Value::None => out.push_str("None"),
        Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        Value::Int(i) => write!(out, "{i}")?,
        Value::Float(f) => out.push_str(&float_repr(*f)),
        Value::Str(s) => write_str_repr(out, s.as_str()),
        Value::Bytes(bytes) => write_bytes_repr(out, bytes),
        Value::Range(r) => {
            if r.step() == 1 {
                write!(out, "range({}, {})", r.start(), r.stop())?;
            } else {
                write!(out, "range({}, {}, {})", r.start(), r.stop(), r.step())?;
            }
        }
        Value::Iterator(iter) => write!(out, "<{} object>", iter.kind_name())?,
        Value::Callable(Callable::Native { name, .. } | Callable::BuiltinGlobal { name }) => {
            write!(out, "<function {name}>")?
        }
        Value::Callable(Callable::Macro { name, .. }) => write!(out, "<macro {name}>")?,
        Value::Callable(Callable::BoundMethod { receiver, method }) => {
            write!(
                out,
                "<built-in method {method} of {} object>",
                receiver.kind_name()
            )?;
        }
        Value::Loop(loop_ctx) => {
            write!(
                out,
                "<LoopContext {}/{}>",
                loop_ctx.index(),
                loop_ctx.length()
            )?;
        }
        Value::Tuple(_) | Value::GroupTuple(_) => {
            let items = value.as_tuple().unwrap_or(&[]);
            if level >= max_depth {
                return Err(depth_error(max_depth));
            }
            out.push('(');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_repr(out, item, level + 1, max_depth, active_ptrs)?;
            }
            if items.len() == 1 {
                out.push(',');
            }
            out.push(')');
        }
        Value::List(list) => {
            let ptr = list.ptr_id();
            if active_ptrs.contains(&ptr) {
                out.push_str("[...]");
                return Ok(());
            }
            if level >= max_depth {
                return Err(depth_error(max_depth));
            }
            let items = list.snapshot();
            active_ptrs.push(ptr);
            let res = (|| -> Result<(), Error> {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_repr(out, item, level + 1, max_depth, active_ptrs)?;
                }
                out.push(']');
                Ok(())
            })();
            active_ptrs.pop();
            res?;
        }
        Value::Map(map) => {
            let ptr = map.ptr_id();
            if active_ptrs.contains(&ptr) {
                out.push_str("{...}");
                return Ok(());
            }
            if level >= max_depth {
                return Err(depth_error(max_depth));
            }
            let entries = map.snapshot_entries();
            active_ptrs.push(ptr);
            let res = write_map_body(out, &entries, level, max_depth, active_ptrs);
            active_ptrs.pop();
            res?;
        }
        Value::Namespace(ns) => {
            let ptr = ns.ptr_id();
            if active_ptrs.contains(&ptr) {
                out.push_str("<Namespace {...}>");
                return Ok(());
            }
            if level >= max_depth {
                return Err(depth_error(max_depth));
            }
            let entries = ns.snapshot_entries();
            active_ptrs.push(ptr);
            out.push_str("<Namespace ");
            let res = write_map_body(out, &entries, level, max_depth, active_ptrs);
            active_ptrs.pop();
            res?;
            out.push('>');
        }
    }
    Ok(())
}

fn write_map_body(
    out: &mut String,
    entries: &[(Value, Value)],
    level: usize,
    max_depth: usize,
    active_ptrs: &mut Vec<usize>,
) -> Result<(), Error> {
    out.push('{');
    for (i, (key, val)) in entries.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_repr(out, key, level + 1, max_depth, active_ptrs)?;
        out.push_str(": ");
        write_repr(out, val, level + 1, max_depth, active_ptrs)?;
    }
    out.push('}');
    Ok(())
}

fn depth_error(max_depth: usize) -> Error {
    Error::new(
        ErrorKind::MaxDepthExceeded,
        format!("value is nested more than {max_depth} levels deep"),
    )
}

/// Write Python's `repr(str)` (`unicode_repr` in CPython's `Objects/unicodeobject.c`).
fn write_str_repr(out: &mut String, s: &str) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if !is_printable(c) => {
                let n = u32::from(c);
                if n <= 0xff {
                    write!(out, "\\x{n:02x}")
                } else if n <= 0xffff {
                    write!(out, "\\u{n:04x}")
                } else {
                    write!(out, "\\U{n:08x}")
                }
                .expect("writing to a String cannot fail");
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

/// Write Python's `repr(bytes)`.
fn write_bytes_repr(out: &mut String, bytes: &[u8]) {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') {
        b'"'
    } else {
        b'\''
    };
    out.push('b');
    out.push(quote as char);
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b if b == quote => {
                out.push('\\');
                out.push(b as char);
            }
            0x20..=0x7e => out.push(b as char),
            other => write!(out, "\\x{other:02x}").expect("writing to a String cannot fail"),
        }
    }
    out.push(quote as char);
}

fn is_printable(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    !(c.is_control() || c.is_whitespace() || is_private_use(c) || is_format(c))
}

fn is_private_use(c: char) -> bool {
    matches!(
        u32::from(c),
        0xE000..=0xF8FF | 0xF_0000..=0xF_FFFD | 0x10_0000..=0x10_FFFD
    )
}

fn is_format(c: char) -> bool {
    matches!(
        u32::from(c),
        0xAD | 0x600..=0x605
            | 0x61C
            | 0x6DD
            | 0x70F
            | 0x890..=0x891
            | 0x8E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
    )
}

/// Python `str.isspace` for one character, including U+001C..=U+001F.
#[must_use]
pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}
