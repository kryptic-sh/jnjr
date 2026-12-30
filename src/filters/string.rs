//! Built-in Jinja2 string filters.

use std::fmt::Write as _;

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
    collect_iterable,
    expect_arity,
    expect_no_kwargs,
    py_capitalize,
    require_int,
};
use crate::pystr::{
    is_py_space,
    py_str_with_limit,
};
use crate::value::Value;

fn to_string_and_safe(value: &Value, limits: &Limits) -> Result<(String, bool), Error> {
    let safe = value.is_safe();
    let text = py_str_with_limit(value, limits.max_nesting_depth)?;
    Ok((text, safe))
}

fn wrap_str(text: impl Into<String>, safe: bool) -> Value {
    let text = text.into();
    if safe {
        Value::safe_str(text)
    } else {
        Value::str(text)
    }
}

pub(super) fn filter_string(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("string", kwargs)?;
    expect_arity("string", args, 0, 0)?;
    let (text, safe) = to_string_and_safe(&value, limits)?;
    Ok(wrap_str(text, safe))
}

pub(super) fn filter_upper(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("upper", kwargs)?;
    expect_arity("upper", args, 0, 0)?;
    let (text, safe) = to_string_and_safe(&value, limits)?;
    Ok(wrap_str(text.to_uppercase(), safe))
}

pub(super) fn filter_lower(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("lower", kwargs)?;
    expect_arity("lower", args, 0, 0)?;
    let (text, safe) = to_string_and_safe(&value, limits)?;
    Ok(wrap_str(text.to_lowercase(), safe))
}

pub(super) fn filter_capitalize(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("capitalize", kwargs)?;
    expect_arity("capitalize", args, 0, 0)?;
    let (text, safe) = to_string_and_safe(&value, limits)?;
    Ok(wrap_str(py_capitalize(&text), safe))
}

/// Jinja2 `do_title`: splits on runs of `[- \t\r\n\f\v({[<]` (matching
/// `_word_beginning_split_re`) and uppercases the first character of each piece
/// while lowercasing the remainder (preserving contextual final Greek sigma).
pub(super) fn filter_title(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("title", kwargs)?;
    expect_arity("title", args, 0, 0)?;
    let (text, safe) = to_string_and_safe(&value, limits)?;
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while !rest.is_empty() {
        let delim_end = rest
            .char_indices()
            .find(|&(_, c)| !is_title_delimiter(c))
            .map_or(rest.len(), |(i, _)| i);
        if delim_end > 0 {
            out.push_str(&rest[..delim_end]);
            rest = &rest[delim_end..];
            continue;
        }
        let word_end = rest
            .char_indices()
            .find(|&(_, c)| is_title_delimiter(c))
            .map_or(rest.len(), |(i, _)| i);
        let word = &rest[..word_end];
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            for upper in first.to_uppercase() {
                out.push(upper);
            }
            // Lowercase the full word so contextual final sigma (Σ -> ς) sees
            // the preceding cased character, then drop the lowered first char.
            let lowered = word.to_lowercase();
            let first_lower_len: usize = first.to_lowercase().map(char::len_utf8).sum();
            out.push_str(&lowered[first_lower_len..]);
        }
        rest = &rest[word_end..];
    }
    Ok(wrap_str(out, safe))
}

fn is_title_delimiter(c: char) -> bool {
    c == '-' || is_py_space(c) || matches!(c, '(' | '{' | '[' | '<')
}

pub(super) fn filter_trim(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [chars_arg] = bind_params("trim", ["chars"], args, kwargs)?;
    let (text, safe) = to_string_and_safe(&value, limits)?;
    let trimmed = match chars_arg {
        None | Some(Value::None) => text.trim_matches(is_py_space),
        Some(v) => {
            let Some(chars) = v.as_str() else {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("trim() chars must be str or None, not '{}'", v.kind_name()),
                ));
            };
            text.trim_matches(|c| chars.contains(c))
        }
    };
    Ok(wrap_str(trimmed, safe))
}

pub(super) fn filter_replace(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [old_arg, new_arg, count_arg] =
        bind_params("replace", ["old", "new", "count"], args, kwargs)?;
    let old_val = old_arg
        .ok_or_else(|| Error::new(ErrorKind::Type, "replace() missing required argument 'old'"))?;
    let new_val = new_arg
        .ok_or_else(|| Error::new(ErrorKind::Type, "replace() missing required argument 'new'"))?;
    let (text, src_safe) = to_string_and_safe(&value, limits)?;
    let old = py_str_with_limit(old_val, limits.max_nesting_depth)?;
    let (new, new_safe) = to_string_and_safe(new_val, limits)?;
    let count: Option<i128> = match count_arg {
        None | Some(Value::None) => None,
        Some(v) => Some(require_int("replace", v)?),
    };

    let safe = src_safe && new_safe;
    if count == Some(0) {
        return Ok(wrap_str(text, safe));
    }
    let max_replacements = match count {
        None => usize::MAX,
        Some(n) if n < 0 => usize::MAX,
        Some(n) => usize::try_from(n).unwrap_or(usize::MAX),
    };

    let mut out = String::new();
    if old.is_empty() {
        let mut replaced = 0_usize;
        for ch in text.chars() {
            if replaced < max_replacements {
                push_checked(&mut out, &new, limits)?;
                replaced += 1;
            }
            let mut buf = [0_u8; 4];
            push_checked(&mut out, ch.encode_utf8(&mut buf), limits)?;
        }
        if replaced < max_replacements {
            push_checked(&mut out, &new, limits)?;
        }
    } else {
        let mut rest = text.as_str();
        let mut replaced = 0_usize;
        while replaced < max_replacements {
            let Some(pos) = rest.find(&old) else {
                break;
            };
            push_checked(&mut out, &rest[..pos], limits)?;
            push_checked(&mut out, &new, limits)?;
            rest = &rest[pos + old.len()..];
            replaced += 1;
        }
        push_checked(&mut out, rest, limits)?;
    }
    Ok(wrap_str(out, safe))
}

pub(super) fn filter_center(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [width_arg] = bind_params("center", ["width"], args, kwargs)?;
    let width_i = match width_arg {
        None => 80_i128,
        Some(v) => require_int("center", v)?,
    };
    let (text, safe) = to_string_and_safe(&value, limits)?;
    if width_i <= 0 {
        return Ok(wrap_str(text, safe));
    }
    let width = usize::try_from(width_i).map_err(|_| {
        Error::new(
            ErrorKind::LimitExceeded,
            "center width exceeds platform limit",
        )
    })?;
    limits.check_width("center", width)?;

    let char_len = text.chars().count();
    if width <= char_len {
        return Ok(wrap_str(text, safe));
    }
    let marg = width - char_len;
    // Matches CPython str.center: left = marg // 2 + (marg & width & 1).
    let left = marg / 2 + (marg & width & 1);
    let right = marg - left;
    let total_bytes = text
        .len()
        .checked_add(marg)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "center output size overflow"))?;
    limits.check_repeated_bytes(total_bytes)?;

    let mut out = String::with_capacity(total_bytes);
    for _ in 0..left {
        out.push(' ');
    }
    out.push_str(&text);
    for _ in 0..right {
        out.push(' ');
    }
    Ok(wrap_str(out, safe))
}

pub(super) fn filter_indent(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [width_arg, first_arg, blank_arg] =
        bind_params("indent", ["width", "first", "blank"], args, kwargs)?;
    // Jinja2 3.1.6 `do_indent` does `s += "\n"` directly on the input value,
    // raising `UndefinedError` on `Undefined` and `TypeError` on non-strings.
    let (text, safe) = match &value {
        Value::Str(s) => (s.as_str(), s.is_safe()),
        Value::Undefined => {
            return Err(Error::new(
                ErrorKind::Undefined,
                "indent() received an undefined value",
            ));
        }
        other => {
            return Err(Error::new(
                ErrorKind::Type,
                format!(
                    "unsupported operand type(s) for +=: '{}' and 'str'",
                    other.kind_name()
                ),
            ));
        }
    };

    let indent_str: String = match width_arg {
        None => "    ".to_owned(),
        Some(Value::Str(s)) => {
            limits.check_width("indent", s.len())?;
            s.as_str().to_owned()
        }
        Some(v) => {
            let n = require_int("indent", v)?;
            if n <= 0 {
                String::new()
            } else {
                let count = usize::try_from(n).map_err(|_| {
                    Error::new(ErrorKind::LimitExceeded, "indent width exceeds limit")
                })?;
                limits.check_width("indent", count)?;
                " ".repeat(count)
            }
        }
    };
    let first = first_arg.is_some_and(Value::is_truthy);
    let blank = blank_arg.is_some_and(Value::is_truthy);

    // Matches Jinja2 3.1.6 `do_indent`: append "\n" and split with Python
    // `splitlines()` semantics (handling "\r\n", trailing "\n", and "").
    let mut with_nl = String::with_capacity(text.len() + 1);
    with_nl.push_str(text);
    with_nl.push('\n');
    let lines = split_py_lines(&with_nl);

    let mut out = String::new();
    if first {
        push_checked(&mut out, &indent_str, limits)?;
    }
    if let Some((head, tail)) = lines.split_first() {
        push_checked(&mut out, head, limits)?;
        for line in tail {
            push_checked(&mut out, "\n", limits)?;
            if blank || !line.is_empty() {
                push_checked(&mut out, &indent_str, limits)?;
            }
            push_checked(&mut out, line, limits)?;
        }
    }

    Ok(wrap_str(out, safe))
}

fn split_py_lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if is_py_line_break(ch) {
            let mut end_with_break = idx + ch.len_utf8();
            if ch == '\r' {
                if let Some(&(_, '\n')) = chars.peek() {
                    chars.next();
                    end_with_break += 1;
                }
            }
            lines.push(&text[start..idx]);
            start = end_with_break;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

fn is_py_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{000b}'
            | '\u{000c}'
            | '\u{001c}'
            | '\u{001d}'
            | '\u{001e}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

pub(super) fn filter_wordcount(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("wordcount", kwargs)?;
    expect_arity("wordcount", args, 0, 0)?;
    let (text, _) = to_string_and_safe(&value, limits)?;
    let mut count: i128 = 0;
    let mut in_word = false;
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            if !in_word {
                count += 1;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    Ok(Value::Int(count))
}

pub(super) fn filter_striptags(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("striptags", kwargs)?;
    expect_arity("striptags", args, 0, 0)?;
    let (text, _) = to_string_and_safe(&value, limits)?;

    // Strip HTML comments (<!--...-->) and tags (<...>), then collapse whitespace.
    let mut stripped = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"<!--") {
            if let Some(end) = text[i + 4..].find("-->") {
                i += 4 + end + 3;
                continue;
            }
            // Unclosed comment: strip to end.
            break;
        }
        if bytes[i] == b'<' {
            if let Some(end) = text[i + 1..].find('>') {
                i += 1 + end + 1;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap_or_default();
        stripped.push(ch);
        i += ch.len_utf8();
    }

    let unescaped = unescape_html_entities(&stripped);

    // Collapse runs of whitespace into single ASCII spaces and trim ends.
    let mut out = String::with_capacity(unescaped.len());
    let mut prev_space = false;
    for ch in unescaped.trim_matches(is_py_space).chars() {
        if is_py_space(ch) {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    Ok(Value::str(out))
}

fn unescape_html_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        if let Some(semi) = after_amp.find(';') {
            let entity = &after_amp[..semi];
            if let Some(decoded) = decode_html_entity(entity) {
                out.push(decoded);
                rest = &after_amp[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after_amp;
    }
    out.push_str(rest);
    out
}

fn decode_html_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{00a0}'),
        _ => {
            let num = entity.strip_prefix('#')?;
            let code = if let Some(hex) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                u32::from_str_radix(hex, 16).ok()?
            } else {
                if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                num.parse::<u32>().ok()?
            };
            char::from_u32(code)
        }
    }
}

pub(super) fn filter_escape(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("escape", kwargs)?;
    expect_arity("escape", args, 0, 0)?;
    if value.is_safe() {
        return Ok(value);
    }
    let text = py_str_with_limit(&value, limits.max_nesting_depth)?;
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let piece = match ch {
            '&' => "&amp;",
            '>' => "&gt;",
            '<' => "&lt;",
            '\'' => "&#39;",
            '"' => "&#34;",
            other => {
                let mut buf = [0_u8; 4];
                push_checked(&mut out, other.encode_utf8(&mut buf), limits)?;
                continue;
            }
        };
        push_checked(&mut out, piece, limits)?;
    }
    Ok(Value::safe_str(out))
}

pub(super) fn filter_safe(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("safe", kwargs)?;
    expect_arity("safe", args, 0, 0)?;
    let text = py_str_with_limit(&value, limits.max_nesting_depth)?;
    Ok(Value::safe_str(text))
}

pub(super) fn filter_truncate(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    let [length_arg, killwords_arg, end_arg, leeway_arg] = bind_params(
        "truncate",
        ["length", "killwords", "end", "leeway"],
        args,
        kwargs,
    )?;

    let length_i = match length_arg {
        None => 255_i128,
        Some(v) => require_int("truncate", v)?,
    };
    let killwords = killwords_arg.is_some_and(Value::is_truthy);
    let end = match end_arg {
        None => "...".to_owned(),
        Some(v) => py_str_with_limit(v, limits.max_nesting_depth)?,
    };
    let leeway_i = match leeway_arg {
        None | Some(Value::None) => 5_i128,
        Some(v) => require_int("truncate", v)?,
    };

    let end_chars = end.chars().count();
    if length_i < end_chars as i128 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("expected length >= {end_chars}, got {length_i}"),
        ));
    }
    if leeway_i < 0 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("expected leeway >= 0, got {leeway_i}"),
        ));
    }

    let length = usize::try_from(length_i).unwrap_or(usize::MAX);
    let leeway = usize::try_from(leeway_i).unwrap_or(usize::MAX);

    let (text, safe) = to_string_and_safe(&value, limits)?;
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= length.saturating_add(leeway) {
        return Ok(wrap_str(text, safe));
    }

    let cut = length.saturating_sub(end_chars);
    let prefix: String = chars[..cut].iter().collect();
    let mut out = if killwords {
        prefix
    } else if let Some(pos) = prefix.rfind(' ') {
        prefix[..pos].to_owned()
    } else {
        prefix
    };
    push_checked(&mut out, &end, limits)?;
    Ok(wrap_str(out, safe))
}

pub(super) fn filter_urlencode(
    value: Value,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    expect_no_kwargs("urlencode", kwargs)?;
    expect_arity("urlencode", args, 0, 0)?;

    match &value {
        Value::Str(s) => {
            let mut out = String::new();
            percent_encode(s.as_str(), true, false, &mut out, limits)?;
            Ok(Value::str(out))
        }
        Value::Map(map) => {
            let entries = map.snapshot_entries();
            encode_pairs(&entries, limits)
        }
        Value::List(_) | Value::Tuple(_) | Value::Iterator(_) => {
            let items = collect_iterable(&value, limits)?;
            let mut pairs = Vec::with_capacity(items.len());
            for item in items {
                let parts = collect_iterable(&item, limits)?;
                if parts.len() != 2 {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!("urlencode() expected 2-element pairs, got {}", parts.len()),
                    ));
                }
                pairs.push((parts[0].clone(), parts[1].clone()));
            }
            encode_pairs(&pairs, limits)
        }
        other => {
            let text = py_str_with_limit(other, limits.max_nesting_depth)?;
            let mut out = String::new();
            percent_encode(&text, true, false, &mut out, limits)?;
            Ok(Value::str(out))
        }
    }
}

fn encode_pairs(pairs: &[(Value, Value)], limits: &Limits) -> Result<Value, Error> {
    let mut out = String::new();
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 {
            push_checked(&mut out, "&", limits)?;
        }
        let ks = py_str_with_limit(k, limits.max_nesting_depth)?;
        let vs = py_str_with_limit(v, limits.max_nesting_depth)?;
        percent_encode(&ks, false, true, &mut out, limits)?;
        push_checked(&mut out, "=", limits)?;
        percent_encode(&vs, false, true, &mut out, limits)?;
    }
    Ok(Value::str(out))
}

fn percent_encode(
    input: &str,
    slash_safe: bool,
    space_as_plus: bool,
    out: &mut String,
    limits: &Limits,
) -> Result<(), Error> {
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'~')
            || (slash_safe && b == b'/')
        {
            let mut buf = [0_u8; 1];
            buf[0] = b;
            let s = std::str::from_utf8(&buf).unwrap_or("");
            push_checked(out, s, limits)?;
        } else if space_as_plus && b == b' ' {
            push_checked(out, "+", limits)?;
        } else {
            let mut esc = String::with_capacity(3);
            let _ = write!(&mut esc, "%{b:02X}");
            push_checked(out, &esc, limits)?;
        }
    }
    Ok(())
}
