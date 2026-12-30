//! Built-in Python 3 `str` methods.

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::methods::{
    collect_iterable,
    expect_arity,
    expect_no_kwargs,
    parse_optional_index,
    require_int,
    resolve_str_slice,
};
use crate::pystr::is_py_space;
use crate::value::{
    PyStr,
    Value,
};
use crate::vm::Host;

pub(super) fn has_method(name: &str) -> bool {
    matches!(
        name,
        "strip"
            | "lstrip"
            | "rstrip"
            | "startswith"
            | "endswith"
            | "split"
            | "rsplit"
            | "splitlines"
            | "replace"
            | "join"
            | "lower"
            | "upper"
            | "title"
            | "capitalize"
            | "find"
            | "rfind"
            | "count"
            | "isalpha"
            | "isdigit"
            | "isalnum"
            | "isspace"
            | "islower"
            | "isupper"
            | "format"
    )
}

pub(super) fn call(
    s: &PyStr,
    method: &str,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
    host: &dyn Host,
) -> Option<Result<Value, Error>> {
    match method {
        "strip" => Some(str_strip(s, StripMode::Both, args, kwargs)),
        "lstrip" => Some(str_strip(s, StripMode::Left, args, kwargs)),
        "rstrip" => Some(str_strip(s, StripMode::Right, args, kwargs)),
        "startswith" => Some(str_starts_or_ends_with(s, true, args, kwargs)),
        "endswith" => Some(str_starts_or_ends_with(s, false, args, kwargs)),
        "split" => Some(str_split(s, false, args, kwargs)),
        "rsplit" => Some(str_split(s, true, args, kwargs)),
        "splitlines" => Some(str_splitlines(s, args, kwargs)),
        "replace" => Some(str_replace(s, args, kwargs, limits)),
        "join" => Some(str_join(s, args, kwargs, limits)),
        "lower" => Some(str_transform(s, "lower", args, kwargs, str::to_lowercase)),
        "upper" => Some(str_transform(s, "upper", args, kwargs, str::to_uppercase)),
        "title" => Some(str_transform(s, "title", args, kwargs, py_title)),
        "capitalize" => Some(str_transform(s, "capitalize", args, kwargs, py_capitalize)),
        "find" => Some(str_find(s, false, args, kwargs)),
        "rfind" => Some(str_find(s, true, args, kwargs)),
        "count" => Some(str_count(s, args, kwargs)),
        "isalpha" => Some(str_predicate(s, "isalpha", args, kwargs, |t| {
            !t.is_empty() && t.chars().all(char::is_alphabetic)
        })),
        "isdigit" => Some(str_predicate(s, "isdigit", args, kwargs, |t| {
            !t.is_empty() && t.chars().all(is_py_digit)
        })),
        "isalnum" => Some(str_predicate(s, "isalnum", args, kwargs, |t| {
            !t.is_empty() && t.chars().all(|c| c.is_alphabetic() || c.is_numeric())
        })),
        "isspace" => Some(str_predicate(s, "isspace", args, kwargs, |t| {
            !t.is_empty() && t.chars().all(is_py_space)
        })),
        "islower" => Some(str_predicate(s, "islower", args, kwargs, py_islower)),
        "isupper" => Some(str_predicate(s, "isupper", args, kwargs, py_isupper)),
        "format" => Some(host.format_str(s.as_str(), args, kwargs, limits)),
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum StripMode {
    Both,
    Left,
    Right,
}

fn wrap_str(text: impl Into<String>, safe: bool) -> Value {
    let text = text.into();
    if safe {
        Value::safe_str(text)
    } else {
        Value::str(text)
    }
}

fn str_strip(s: &PyStr, mode: StripMode, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    let name = match mode {
        StripMode::Both => "strip",
        StripMode::Left => "lstrip",
        StripMode::Right => "rstrip",
    };
    expect_no_kwargs(name, kwargs)?;
    expect_arity(name, args, 0, 1)?;
    let text = s.as_str();
    let trimmed = match args.first() {
        None | Some(Value::None) => match mode {
            StripMode::Both => text.trim_matches(is_py_space),
            StripMode::Left => text.trim_start_matches(is_py_space),
            StripMode::Right => text.trim_end_matches(is_py_space),
        },
        Some(v) => {
            let Some(chars) = v.as_str() else {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("{name} arg must be None or str, not '{}'", v.kind_name()),
                ));
            };
            let pred = |c: char| chars.contains(c);
            match mode {
                StripMode::Both => text.trim_matches(pred),
                StripMode::Left => text.trim_start_matches(pred),
                StripMode::Right => text.trim_end_matches(pred),
            }
        }
    };
    Ok(wrap_str(trimmed, s.is_safe()))
}

fn str_starts_or_ends_with(
    s: &PyStr,
    starts: bool,
    args: &[Value],
    kwargs: &Map,
) -> Result<Value, Error> {
    let name = if starts { "startswith" } else { "endswith" };
    expect_no_kwargs(name, kwargs)?;
    expect_arity(name, args, 1, 3)?;

    let targets: Vec<&str> = match &args[0] {
        Value::Str(sub) => vec![sub.as_str()],
        Value::Tuple(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let Some(sub) = item.as_str() else {
                    return Err(Error::new(
                        ErrorKind::Type,
                        format!(
                            "tuple for {name} must only contain str, not '{}' at index {i}",
                            item.kind_name()
                        ),
                    ));
                };
                out.push(sub);
            }
            out
        }
        other => {
            return Err(Error::new(
                ErrorKind::Type,
                format!(
                    "{name} first arg must be str or a tuple of str, not '{}'",
                    other.kind_name()
                ),
            ));
        }
    };

    let start = parse_optional_index(name, args.get(1))?;
    let end = parse_optional_index(name, args.get(2))?;
    let Some(slice) = char_subslice(s.as_str(), start, end) else {
        return Ok(Value::Bool(false));
    };
    let matched = if starts {
        targets.iter().any(|p| slice.starts_with(p))
    } else {
        targets.iter().any(|p| slice.ends_with(p))
    };
    Ok(Value::Bool(matched))
}

fn str_split(s: &PyStr, from_right: bool, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    let name = if from_right { "rsplit" } else { "split" };
    expect_arity(name, args, 0, 2)?;

    let mut sep_val: Option<&Value> = args.first();
    let mut maxsplit_val: Option<&Value> = args.get(1);

    for (k, v) in kwargs.iter() {
        let Some(k_str) = k.as_str() else {
            return Err(Error::new(
                ErrorKind::Type,
                format!("{name}() keyword argument names must be str"),
            ));
        };
        match k_str {
            "sep" => {
                if !args.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Type,
                        format!("{name}() got multiple values for argument 'sep'"),
                    ));
                }
                sep_val = Some(v);
            }
            "maxsplit" => {
                if args.len() >= 2 {
                    return Err(Error::new(
                        ErrorKind::Type,
                        format!("{name}() got multiple values for argument 'maxsplit'"),
                    ));
                }
                maxsplit_val = Some(v);
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("{name}() got an unexpected keyword argument '{other}'"),
                ));
            }
        }
    }

    let sep: Option<&str> = match sep_val {
        None | Some(Value::None) => None,
        Some(v) => match v.as_str() {
            Some("") => {
                return Err(Error::new(ErrorKind::InvalidOperation, "empty separator"));
            }
            Some(sep_str) => Some(sep_str),
            None => {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("must be str or None, not '{}'", v.kind_name()),
                ));
            }
        },
    };

    let maxsplit: i128 = match maxsplit_val {
        None => -1,
        Some(v) => require_int(name, v)?,
    };

    let parts: Vec<&str> = match (sep, from_right) {
        (None, false) => split_whitespace_left(s.as_str(), maxsplit),
        (None, true) => split_whitespace_right(s.as_str(), maxsplit),
        (Some(sep_str), false) => split_sep_left(s.as_str(), sep_str, maxsplit),
        (Some(sep_str), true) => split_sep_right(s.as_str(), sep_str, maxsplit),
    };

    let items = parts
        .into_iter()
        .map(|part| wrap_str(part, s.is_safe()))
        .collect();
    Ok(Value::list(items))
}

fn split_whitespace_left(text: &str, maxsplit: i128) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text.trim_start_matches(is_py_space);
    if rest.is_empty() {
        return out;
    }
    let limit = if maxsplit < 0 {
        usize::MAX
    } else {
        usize::try_from(maxsplit).unwrap_or(usize::MAX)
    };
    while out.len() < limit {
        let Some(ws_pos) = rest.find(is_py_space) else {
            out.push(rest);
            return out;
        };
        out.push(&rest[..ws_pos]);
        rest = rest[ws_pos..].trim_start_matches(is_py_space);
        if rest.is_empty() {
            return out;
        }
    }
    out.push(rest);
    out
}

fn split_whitespace_right(text: &str, maxsplit: i128) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text.trim_end_matches(is_py_space);
    if rest.is_empty() {
        return out;
    }
    let limit = if maxsplit < 0 {
        usize::MAX
    } else {
        usize::try_from(maxsplit).unwrap_or(usize::MAX)
    };
    while out.len() < limit {
        let Some(ws_pos) = rest.rfind(is_py_space) else {
            out.push(rest);
            out.reverse();
            return out;
        };
        let ws_char_len = rest[ws_pos..].chars().next().map_or(1, char::len_utf8);
        out.push(&rest[ws_pos + ws_char_len..]);
        rest = rest[..ws_pos].trim_end_matches(is_py_space);
        if rest.is_empty() {
            out.reverse();
            return out;
        }
    }
    out.push(rest);
    out.reverse();
    out
}

fn split_sep_left<'a>(text: &'a str, sep: &str, maxsplit: i128) -> Vec<&'a str> {
    if maxsplit < 0 {
        text.split(sep).collect()
    } else {
        let limit = usize::try_from(maxsplit).unwrap_or(usize::MAX);
        if limit == usize::MAX {
            text.split(sep).collect()
        } else {
            text.splitn(limit + 1, sep).collect()
        }
    }
}

fn split_sep_right<'a>(text: &'a str, sep: &str, maxsplit: i128) -> Vec<&'a str> {
    let mut parts: Vec<&'a str> = if maxsplit < 0 {
        text.rsplit(sep).collect()
    } else {
        let limit = usize::try_from(maxsplit).unwrap_or(usize::MAX);
        if limit == usize::MAX {
            text.rsplit(sep).collect()
        } else {
            text.rsplitn(limit + 1, sep).collect()
        }
    };
    parts.reverse();
    parts
}

fn str_splitlines(s: &PyStr, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_arity("splitlines", args, 0, 1)?;
    let mut keepends_val = args.first();
    for (k, v) in kwargs.iter() {
        let Some(k_str) = k.as_str() else {
            return Err(Error::new(
                ErrorKind::Type,
                "splitlines() keyword argument names must be str",
            ));
        };
        if k_str == "keepends" {
            if !args.is_empty() {
                return Err(Error::new(
                    ErrorKind::Type,
                    "splitlines() got multiple values for argument 'keepends'",
                ));
            }
            keepends_val = Some(v);
        } else {
            return Err(Error::new(
                ErrorKind::Type,
                format!("splitlines() got an unexpected keyword argument '{k_str}'"),
            ));
        }
    }
    let keepends = keepends_val.is_some_and(Value::is_truthy);
    let text = s.as_str();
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
            let slice = if keepends {
                &text[start..end_with_break]
            } else {
                &text[start..idx]
            };
            lines.push(wrap_str(slice, s.is_safe()));
            start = end_with_break;
        }
    }
    if start < text.len() {
        lines.push(wrap_str(&text[start..], s.is_safe()));
    }
    Ok(Value::list(lines))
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

fn str_replace(s: &PyStr, args: &[Value], kwargs: &Map, limits: &Limits) -> Result<Value, Error> {
    expect_no_kwargs("replace", kwargs)?;
    expect_arity("replace", args, 2, 3)?;
    let Some(old) = args[0].as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "replace() argument 1 must be str, not '{}'",
                args[0].kind_name()
            ),
        ));
    };
    let Some(new) = args[1].as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!(
                "replace() argument 2 must be str, not '{}'",
                args[1].kind_name()
            ),
        ));
    };
    let count: i128 = match args.get(2) {
        None => -1,
        Some(v) => require_int("replace", v)?,
    };

    let text = s.as_str();
    let safe = s.is_safe() && args[1].is_safe();
    if count == 0 {
        return Ok(wrap_str(text, safe));
    }
    let max_replacements = if count < 0 {
        usize::MAX
    } else {
        usize::try_from(count).unwrap_or(usize::MAX)
    };

    let mut out = String::new();
    if old.is_empty() {
        let mut replaced = 0_usize;
        for ch in text.chars() {
            if replaced < max_replacements {
                push_checked(&mut out, new, limits)?;
                replaced += 1;
            }
            let mut buf = [0_u8; 4];
            push_checked(&mut out, ch.encode_utf8(&mut buf), limits)?;
        }
        if replaced < max_replacements {
            push_checked(&mut out, new, limits)?;
        }
    } else {
        let mut rest = text;
        let mut replaced = 0_usize;
        while replaced < max_replacements {
            let Some(pos) = rest.find(old) else {
                break;
            };
            push_checked(&mut out, &rest[..pos], limits)?;
            push_checked(&mut out, new, limits)?;
            rest = &rest[pos + old.len()..];
            replaced += 1;
        }
        push_checked(&mut out, rest, limits)?;
    }

    Ok(wrap_str(out, safe))
}

fn str_join(s: &PyStr, args: &[Value], kwargs: &Map, limits: &Limits) -> Result<Value, Error> {
    expect_no_kwargs("join", kwargs)?;
    expect_arity("join", args, 1, 1)?;
    let items = collect_iterable(&args[0], limits)?;
    let sep = s.as_str();
    let mut out = String::new();
    let mut all_safe = s.is_safe();

    for (idx, item) in items.iter().enumerate() {
        let Some(piece) = item.as_pystr() else {
            return Err(Error::new(
                ErrorKind::Type,
                format!(
                    "sequence item {idx}: expected str instance, '{}' found",
                    item.kind_name()
                ),
            ));
        };
        if idx > 0 {
            push_checked(&mut out, sep, limits)?;
        }
        push_checked(&mut out, piece.as_str(), limits)?;
        all_safe &= piece.is_safe();
    }

    Ok(wrap_str(out, all_safe))
}

fn push_checked(out: &mut String, piece: &str, limits: &Limits) -> Result<(), Error> {
    let next_len = out
        .len()
        .checked_add(piece.len())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded, "string size overflow"))?;
    limits.check_repeated_bytes(next_len)?;
    out.push_str(piece);
    Ok(())
}

fn str_transform(
    s: &PyStr,
    name: &str,
    args: &[Value],
    kwargs: &Map,
    f: fn(&str) -> String,
) -> Result<Value, Error> {
    expect_no_kwargs(name, kwargs)?;
    expect_arity(name, args, 0, 0)?;
    Ok(wrap_str(f(s.as_str()), s.is_safe()))
}

fn str_predicate(
    s: &PyStr,
    name: &str,
    args: &[Value],
    kwargs: &Map,
    f: fn(&str) -> bool,
) -> Result<Value, Error> {
    expect_no_kwargs(name, kwargs)?;
    expect_arity(name, args, 0, 0)?;
    Ok(Value::Bool(f(s.as_str())))
}

fn str_find(s: &PyStr, from_right: bool, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    let name = if from_right { "rfind" } else { "find" };
    expect_no_kwargs(name, kwargs)?;
    expect_arity(name, args, 1, 3)?;
    let Some(sub) = args[0].as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!("must be str, not '{}'", args[0].kind_name()),
        ));
    };
    let start = parse_optional_index(name, args.get(1))?;
    let end = parse_optional_index(name, args.get(2))?;
    let text = s.as_str();
    let Some((char_start, slice)) = char_subslice_with_start(text, start, end) else {
        return Ok(Value::Int(-1));
    };
    let found_byte = if from_right {
        slice.rfind(sub)
    } else {
        slice.find(sub)
    };
    let Some(byte_pos) = found_byte else {
        return Ok(Value::Int(-1));
    };
    let char_offset = slice[..byte_pos].chars().count();
    Ok(Value::Int((char_start + char_offset) as i128))
}

fn str_count(s: &PyStr, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
    expect_no_kwargs("count", kwargs)?;
    expect_arity("count", args, 1, 3)?;
    let Some(sub) = args[0].as_str() else {
        return Err(Error::new(
            ErrorKind::Type,
            format!("must be str, not '{}'", args[0].kind_name()),
        ));
    };
    let start = parse_optional_index("count", args.get(1))?;
    let end = parse_optional_index("count", args.get(2))?;
    let Some(slice) = char_subslice(s.as_str(), start, end) else {
        return Ok(Value::Int(0));
    };
    let count = if sub.is_empty() {
        slice.chars().count() + 1
    } else {
        slice.matches(sub).count()
    };
    Ok(Value::Int(count as i128))
}

fn char_subslice(text: &str, start: Option<i128>, end: Option<i128>) -> Option<&str> {
    char_subslice_with_start(text, start, end).map(|(_, slice)| slice)
}

fn char_subslice_with_start(
    text: &str,
    start: Option<i128>,
    end: Option<i128>,
) -> Option<(usize, &str)> {
    let char_len = text.chars().count();
    let (s, e) = resolve_str_slice(char_len, start, end)?;
    let byte_start = char_to_byte_offset(text, s);
    let byte_end = char_to_byte_offset(text, e);
    Some((s, &text[byte_start..byte_end]))
}

fn char_to_byte_offset(text: &str, char_idx: usize) -> usize {
    if char_idx == 0 {
        return 0;
    }
    text.char_indices()
        .nth(char_idx)
        .map_or(text.len(), |(byte_idx, _)| byte_idx)
}

pub fn py_capitalize(text: &str) -> String {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(text.len());
    push_py_titlecase(&mut out, first);
    // Lowercase the full string so contextual final Greek sigma (Σ -> ς) sees
    // the preceding cased character, then append everything after the first char.
    let lowered = text.to_lowercase();
    let first_lower_len: usize = first.to_lowercase().map(char::len_utf8).sum();
    out.push_str(&lowered[first_lower_len..]);
    out
}

fn py_title(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let non_cased_end = rest
            .char_indices()
            .find(|&(_, c)| is_cased(c))
            .map_or(rest.len(), |(i, _)| i);
        if non_cased_end > 0 {
            out.push_str(&rest[..non_cased_end]);
            rest = &rest[non_cased_end..];
            continue;
        }
        let cased_end = rest
            .char_indices()
            .find(|&(_, c)| !is_cased(c))
            .map_or(rest.len(), |(i, _)| i);
        let run = &rest[..cased_end];
        let mut chars = run.chars();
        if let Some(first) = chars.next() {
            push_py_titlecase(&mut out, first);
            let lowered = run.to_lowercase();
            let first_lower_len: usize = first.to_lowercase().map(char::len_utf8).sum();
            out.push_str(&lowered[first_lower_len..]);
        }
        rest = &rest[cased_end..];
    }
    out
}

pub fn py_islower(text: &str) -> bool {
    let mut has_cased = false;
    for ch in text.chars() {
        if ch.is_uppercase() || is_titlecase_char(ch) {
            return false;
        }
        if ch.is_lowercase() {
            has_cased = true;
        }
    }
    has_cased
}

pub fn py_isupper(text: &str) -> bool {
    let mut has_cased = false;
    for ch in text.chars() {
        if ch.is_lowercase() || is_titlecase_char(ch) {
            return false;
        }
        if ch.is_uppercase() {
            has_cased = true;
        }
    }
    has_cased
}

fn is_cased(c: char) -> bool {
    c.is_lowercase() || c.is_uppercase() || is_titlecase_char(c)
}

/// All 31 Unicode General Category `Lt` (Titlecase Letter) characters.
fn is_titlecase_char(c: char) -> bool {
    matches!(
        c,
        '\u{01C5}'
            | '\u{01C8}'
            | '\u{01CB}'
            | '\u{01F2}'
            | '\u{1F88}'..='\u{1F8F}'
            | '\u{1F98}'..='\u{1F9F}'
            | '\u{1FA8}'..='\u{1FAF}'
            | '\u{1FBC}'
            | '\u{1FCC}'
            | '\u{1FFC}'
    )
}

/// Push Python 3's exact Unicode titlecase mapping for `c` (handling all 135
/// code points where Unicode Titlecase differs from `char::to_uppercase`).
fn push_py_titlecase(out: &mut String, c: char) {
    match c {
        '\u{00DF}' => out.push_str("Ss"),
        '\u{01C4}'..='\u{01C6}' => out.push('\u{01C5}'),
        '\u{01C7}'..='\u{01C9}' => out.push('\u{01C8}'),
        '\u{01CA}'..='\u{01CC}' => out.push('\u{01CB}'),
        '\u{01F1}'..='\u{01F3}' => out.push('\u{01F2}'),
        '\u{0587}' => out.push_str("\u{0535}\u{0582}"),
        '\u{10D0}'..='\u{10FA}' | '\u{10FD}'..='\u{10FF}' => out.push(c),
        '\u{1F80}'..='\u{1F87}' | '\u{1F90}'..='\u{1F97}' | '\u{1FA0}'..='\u{1FA7}' => {
            if let Some(titled) = char::from_u32(u32::from(c) + 8) {
                out.push(titled);
            }
        }
        '\u{1F88}'..='\u{1F8F}' | '\u{1F98}'..='\u{1F9F}' | '\u{1FA8}'..='\u{1FAF}' => {
            out.push(c);
        }
        '\u{1FB2}' => out.push_str("\u{1FBA}\u{0345}"),
        '\u{1FB3}' | '\u{1FBC}' => out.push('\u{1FBC}'),
        '\u{1FB4}' => out.push_str("\u{0386}\u{0345}"),
        '\u{1FB7}' => out.push_str("\u{0391}\u{0342}\u{0345}"),
        '\u{1FC2}' => out.push_str("\u{1FCA}\u{0345}"),
        '\u{1FC3}' | '\u{1FCC}' => out.push('\u{1FCC}'),
        '\u{1FC4}' => out.push_str("\u{0389}\u{0345}"),
        '\u{1FC7}' => out.push_str("\u{0397}\u{0342}\u{0345}"),
        '\u{1FF2}' => out.push_str("\u{1FFA}\u{0345}"),
        '\u{1FF3}' | '\u{1FFC}' => out.push('\u{1FFC}'),
        '\u{1FF4}' => out.push_str("\u{038F}\u{0345}"),
        '\u{1FF7}' => out.push_str("\u{03A9}\u{0342}\u{0345}"),
        '\u{FB00}' => out.push_str("Ff"),
        '\u{FB01}' => out.push_str("Fi"),
        '\u{FB02}' => out.push_str("Fl"),
        '\u{FB03}' => out.push_str("Ffi"),
        '\u{FB04}' => out.push_str("Ffl"),
        '\u{FB05}' | '\u{FB06}' => out.push_str("St"),
        '\u{FB13}' => out.push_str("\u{0544}\u{0576}"),
        '\u{FB14}' => out.push_str("\u{0544}\u{0565}"),
        '\u{FB15}' => out.push_str("\u{0544}\u{056B}"),
        '\u{FB16}' => out.push_str("\u{054E}\u{0576}"),
        '\u{FB17}' => out.push_str("\u{0544}\u{056D}"),
        other => {
            for upper in other.to_uppercase() {
                out.push(upper);
            }
        }
    }
}

/// Python `str.isdigit` for one character: decimal digits (`Nd`) plus
/// superscript/subscript/circled digits, excluding fractions and Roman numerals.
fn is_py_digit(c: char) -> bool {
    if c.is_ascii_digit() {
        return true;
    }
    if !c.is_numeric() {
        return false;
    }
    // Exclude common non-digit numeric categories (fractions, Roman numerals).
    !matches!(
        u32::from(c),
        0x00BC..=0x00BE
            | 0x2150..=0x218B
            | 0x2CFD
            | 0xA830..=0xA835
            | 0x10140..=0x1018A
    )
}
