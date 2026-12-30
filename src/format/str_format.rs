//! Python 3 `str.format(*args, **kwargs)` formatting engine.

#[cfg(test)]
mod tests;

use crate::error::{
    Error,
    ErrorKind,
};
use crate::format::{
    check_format_digit_sum,
    format_float_default,
    format_float_fixed,
    format_float_general,
    format_float_scientific,
    format_non_finite,
    format_u128_radix,
    group_digits,
    group_float_body,
    is_formatted_zero,
    push_checked,
    push_repeat_checked,
    py_ascii_with_limit,
    truncate_chars,
    zero_pad_float_body,
    zero_pad_grouped,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::ops;
use crate::pystr::{
    py_repr_with_limit,
    py_str_with_limit,
};
use crate::value::Value;

/// Tracks auto vs. manual positional field numbering across a `str.format` call
/// (including nested format spec fields) so mixing them is rejected.
#[derive(Default)]
struct Numbering {
    next_auto: usize,
    used_auto: bool,
    used_manual: bool,
}

impl Numbering {
    fn next_auto(&mut self) -> Result<usize, Error> {
        if self.used_manual {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "cannot switch from manual field specification to automatic field numbering",
            ));
        }
        self.used_auto = true;
        let idx = self.next_auto;
        self.next_auto += 1;
        Ok(idx)
    }

    fn record_manual(&mut self) -> Result<(), Error> {
        if self.used_auto {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "cannot switch from automatic field numbering to manual field specification",
            ));
        }
        self.used_manual = true;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Align {
    Left,
    Right,
    SignAware,
    Center,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sign {
    Plus,
    Minus,
    Space,
}

#[derive(Clone, Copy, Default)]
struct FormatSpec {
    fill: Option<char>,
    align: Option<Align>,
    sign: Option<Sign>,
    coerce_neg_zero: bool,
    alt: bool,
    zero_pad: bool,
    width: Option<usize>,
    grouping: Option<char>,
    precision: Option<usize>,
    ty: Option<char>,
}

/// Format `fmt` with positional `args` and keyword `kwargs` using Python 3's
/// `str.format` mini-language, bounded by `limits`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidOperation`], [`ErrorKind::Type`],
/// [`ErrorKind::Key`], [`ErrorKind::Index`], [`ErrorKind::MaxDepthExceeded`],
/// or [`ErrorKind::LimitExceeded`] on malformed format strings, missing
/// arguments, invalid specifiers, or resource-limit violations.
pub fn format_str(
    fmt: &str,
    args: &[Value],
    kwargs: &Map,
    limits: &Limits,
) -> Result<Value, Error> {
    check_format_digit_sum("str.format", fmt, limits)?;
    let mut numbering = Numbering::default();
    let out = format_str_inner(fmt, args, kwargs, &mut numbering, 0, limits)?;
    Ok(Value::str(out))
}

fn format_str_inner(
    fmt: &str,
    args: &[Value],
    kwargs: &Map,
    numbering: &mut Numbering,
    depth: usize,
    limits: &Limits,
) -> Result<String, Error> {
    limits.check_nesting_depth(depth)?;
    let mut out = String::new();
    let bytes = fmt.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    push_checked(&mut out, "{", limits)?;
                    i += 2;
                    continue;
                }
                let (field_body, next_idx) = extract_brace_field(fmt, i + 1)?;
                i = next_idx;
                let rendered = eval_field(field_body, args, kwargs, numbering, depth, limits)?;
                push_checked(&mut out, &rendered, limits)?;
            }
            b'}' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                    push_checked(&mut out, "}", limits)?;
                    i += 2;
                    continue;
                }
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "Single '}' encountered in format string",
                ));
            }
            _ => {
                let start = i;
                i += 1;
                while i < bytes.len() && bytes[i] != b'{' && bytes[i] != b'}' {
                    i += 1;
                }
                push_checked(&mut out, &fmt[start..i], limits)?;
            }
        }
    }

    Ok(out)
}

/// Extract the contents of a `{...}` replacement field starting right after
/// the opening `{`, allowing balanced nested `{...}` inside the format spec.
fn extract_brace_field(fmt: &str, start: usize) -> Result<(&str, usize), Error> {
    let bytes = fmt.as_bytes();
    let mut depth = 1_usize;
    let mut i = start;
    let mut seen_colon = false;

    while i < bytes.len() {
        match bytes[i] {
            b':' if depth == 1 => {
                seen_colon = true;
                i += 1;
            }
            b'{' => {
                if !seen_colon {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "unexpected '{' in field name",
                    ));
                }
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok((&fmt[start..i], i + 1));
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        "Single '{' encountered in format string",
    ))
}

fn eval_field(
    body: &str,
    args: &[Value],
    kwargs: &Map,
    numbering: &mut Numbering,
    depth: usize,
    limits: &Limits,
) -> Result<String, Error> {
    let (field_and_conv, raw_spec) = split_field_spec(body);
    let (field_name, conversion) = split_conversion(field_and_conv)?;

    let mut value = resolve_field_value(field_name, args, kwargs, numbering)?;

    if let Some(conv) = conversion {
        let converted = match conv {
            's' => py_str_with_limit(&value, limits.max_nesting_depth)?,
            'r' => py_repr_with_limit(&value, limits.max_nesting_depth)?,
            'a' => py_ascii_with_limit(&value, limits.max_nesting_depth)?,
            other => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("Unknown conversion specifier {other}"),
                ));
            }
        };
        value = Value::str(converted);
    }

    let expanded_spec = match raw_spec {
        None => String::new(),
        Some(spec) if spec.contains('{') || spec.contains('}') => {
            format_str_inner(spec, args, kwargs, numbering, depth + 1, limits)?
        }
        Some(spec) => spec.to_owned(),
    };

    format_value(&value, &expanded_spec, limits)
}

/// Split `body` at the first top-level `:` (ignoring `:` inside `[...]`).
fn split_field_spec(body: &str) -> (&str, Option<&str>) {
    let mut in_bracket = false;
    for (idx, b) in body.bytes().enumerate() {
        match b {
            b'[' => in_bracket = true,
            b']' => in_bracket = false,
            b':' if !in_bracket => return (&body[..idx], Some(&body[idx + 1..])),
            _ => {}
        }
    }
    (body, None)
}

/// Split optional `!s`/`!r`/`!a` conversion suffix from `field_and_conv`
/// (ignoring `!` inside `[...]`).
fn split_conversion(s: &str) -> Result<(&str, Option<char>), Error> {
    let mut in_bracket = false;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'[' => in_bracket = true,
            b']' => in_bracket = false,
            b'!' if !in_bracket => {
                let conv_str = &s[idx + 1..];
                let mut chars = conv_str.chars();
                let Some(ch) = chars.next() else {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "end of format while looking for conversion specifier",
                    ));
                };
                if chars.next().is_some() {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!("Unknown conversion specifier {conv_str}"),
                    ));
                }
                return Ok((&s[..idx], Some(ch)));
            }
            _ => {}
        }
    }
    Ok((s, None))
}

fn resolve_field_value(
    field_name: &str,
    args: &[Value],
    kwargs: &Map,
    numbering: &mut Numbering,
) -> Result<Value, Error> {
    let split_pos = field_name.find(['.', '[']).unwrap_or(field_name.len());
    let base = &field_name[..split_pos];
    let mut rest = &field_name[split_pos..];

    let mut value = if base.is_empty() {
        let idx = numbering.next_auto()?;
        args.get(idx).cloned().ok_or_else(|| {
            Error::new(
                ErrorKind::Index,
                format!("Replacement index {idx} out of range for positional args tuple"),
            )
        })?
    } else if base.bytes().all(|b| b.is_ascii_digit()) {
        numbering.record_manual()?;
        let idx: usize = base.parse().map_err(|_| {
            Error::new(
                ErrorKind::Index,
                format!("Replacement index {base} out of range"),
            )
        })?;
        args.get(idx).cloned().ok_or_else(|| {
            Error::new(
                ErrorKind::Index,
                format!("Replacement index {idx} out of range for positional args tuple"),
            )
        })?
    } else {
        kwargs
            .get_str(base)
            .cloned()
            .ok_or_else(|| Error::new(ErrorKind::Key, format!("'{base}'")))?
    };

    while !rest.is_empty() {
        if let Some(after_dot) = rest.strip_prefix('.') {
            let end = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
            let attr = &after_dot[..end];
            if attr.is_empty() {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "Empty attribute in format string",
                ));
            }
            let next = ops::get_attr(&value, attr);
            if next.is_undefined() {
                return Err(Error::new(
                    ErrorKind::Key,
                    format!("'{}' object has no attribute '{attr}'", value.kind_name()),
                ));
            }
            value = next;
            rest = &after_dot[end..];
        } else if let Some(after_bracket) = rest.strip_prefix('[') {
            let Some(close) = after_bracket.find(']') else {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "Missing ']' in format string",
                ));
            };
            let key_str = &after_bracket[..close];
            value = lookup_bracket(&value, key_str)?;
            rest = &after_bracket[close + 1..];
        } else {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "Only '.' or '[' may follow ']' in format field specification",
            ));
        }
    }

    Ok(value)
}

fn lookup_bracket(value: &Value, key_str: &str) -> Result<Value, Error> {
    let is_uint = !key_str.is_empty() && key_str.bytes().all(|b| b.is_ascii_digit());
    let key = if is_uint {
        let idx: i128 = key_str
            .parse()
            .map_err(|_| Error::new(ErrorKind::Index, format!("index '{key_str}' out of range")))?;
        Value::Int(idx)
    } else {
        Value::str(key_str)
    };

    match value {
        Value::Map(map) => map
            .lock()
            .get(&key)?
            .cloned()
            .ok_or_else(|| Error::new(ErrorKind::Key, format!("'{key_str}'"))),
        Value::Namespace(ns) => ns
            .get(key_str)
            .ok_or_else(|| Error::new(ErrorKind::Key, format!("'{key_str}'"))),
        Value::List(_)
        | Value::Tuple(_)
        | Value::GroupTuple(_)
        | Value::Str(_)
        | Value::Bytes(_)
        | Value::Range(_) => {
            let item = ops::get_item(value, &key)?;
            if item.is_undefined() {
                return Err(Error::new(
                    ErrorKind::Index,
                    format!("{} index out of range", value.kind_name()),
                ));
            }
            Ok(item)
        }
        other => Err(Error::new(
            ErrorKind::Type,
            format!("'{}' object is not subscriptable", other.kind_name()),
        )),
    }
}

fn parse_format_spec(spec: &str, limits: &Limits) -> Result<FormatSpec, Error> {
    let mut parsed = FormatSpec::default();
    let chars: Vec<char> = spec.chars().collect();
    let mut pos = 0;

    // [[fill]align]
    if pos + 1 < chars.len() && is_align(chars[pos + 1]) {
        parsed.fill = Some(chars[pos]);
        parsed.align = parse_align(chars[pos + 1]);
        pos += 2;
    } else if pos < chars.len() && is_align(chars[pos]) {
        parsed.align = parse_align(chars[pos]);
        pos += 1;
    }

    // [sign]
    if pos < chars.len() {
        match chars[pos] {
            '+' => {
                parsed.sign = Some(Sign::Plus);
                pos += 1;
            }
            '-' => {
                parsed.sign = Some(Sign::Minus);
                pos += 1;
            }
            ' ' => {
                parsed.sign = Some(Sign::Space);
                pos += 1;
            }
            _ => {}
        }
    }

    // [z]
    if pos < chars.len() && chars[pos] == 'z' {
        parsed.coerce_neg_zero = true;
        pos += 1;
    }

    // [#]
    if pos < chars.len() && chars[pos] == '#' {
        parsed.alt = true;
        pos += 1;
    }

    // [0]
    if pos < chars.len() && chars[pos] == '0' {
        parsed.zero_pad = true;
        pos += 1;
    }

    // [width]
    if pos < chars.len() && chars[pos].is_ascii_digit() {
        let mut width: usize = 0;
        while pos < chars.len() && chars[pos].is_ascii_digit() {
            let d = (chars[pos] as u8 - b'0') as usize;
            width = width.saturating_mul(10).saturating_add(d);
            pos += 1;
        }
        limits.check_width("str.format width", width)?;
        parsed.width = Some(width);
    }

    // [grouping_option]
    if pos < chars.len() && (chars[pos] == ',' || chars[pos] == '_') {
        parsed.grouping = Some(chars[pos]);
        pos += 1;
    }

    // [.precision]
    if pos < chars.len() && chars[pos] == '.' {
        pos += 1;
        if pos >= chars.len() || !chars[pos].is_ascii_digit() {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "Format specifier missing precision",
            ));
        }
        let mut prec: usize = 0;
        while pos < chars.len() && chars[pos].is_ascii_digit() {
            let d = (chars[pos] as u8 - b'0') as usize;
            prec = prec.saturating_mul(10).saturating_add(d);
            pos += 1;
        }
        parsed.precision = Some(prec);
    }

    // [type]
    if pos < chars.len() {
        parsed.ty = Some(chars[pos]);
        pos += 1;
    }

    if pos != chars.len() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("Invalid format specifier '{spec}'"),
        ));
    }

    Ok(parsed)
}

fn is_align(c: char) -> bool {
    matches!(c, '<' | '>' | '=' | '^')
}

fn parse_align(c: char) -> Option<Align> {
    match c {
        '<' => Some(Align::Left),
        '>' => Some(Align::Right),
        '=' => Some(Align::SignAware),
        '^' => Some(Align::Center),
        _ => None,
    }
}

fn format_value(value: &Value, spec_str: &str, limits: &Limits) -> Result<String, Error> {
    if spec_str.is_empty() {
        return py_str_with_limit(value, limits.max_nesting_depth);
    }
    let spec = parse_format_spec(spec_str, limits)?;

    match value {
        Value::Str(s) => format_str_value(s.as_str(), spec, limits),
        Value::Bool(b) => format_int_value(i128::from(*b), true, spec, limits),
        Value::Int(i) => format_int_value(*i, false, spec, limits),
        Value::Float(f) => format_float_value(*f, spec, limits),
        other => Err(Error::new(
            ErrorKind::Type,
            format!(
                "unsupported format string passed to {}.__format__",
                other.kind_name()
            ),
        )),
    }
}

fn format_str_value(text: &str, spec: FormatSpec, limits: &Limits) -> Result<String, Error> {
    if let Some(ty) = spec.ty {
        if ty != 's' {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("Unknown format code '{ty}' for object of type 'str'"),
            ));
        }
    }
    if spec.sign.is_some() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Sign not allowed in string format specifier",
        ));
    }
    if spec.coerce_neg_zero {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Negative zero coercion (z) not allowed in string format specifier",
        ));
    }
    if spec.alt {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Alternate form (#) not allowed in string format specifier",
        ));
    }
    if spec.align == Some(Align::SignAware) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "'=' alignment not allowed in string format specifier",
        ));
    }
    if let Some(g) = spec.grouping {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("Cannot specify '{g}' with 's'"),
        ));
    }

    let sliced = match spec.precision {
        Some(max_chars) => truncate_chars(text, max_chars),
        None => text,
    };
    let fill = spec.fill.unwrap_or(if spec.zero_pad { '0' } else { ' ' });
    apply_alignment(
        "",
        sliced,
        spec.width,
        spec.align.unwrap_or(Align::Left),
        fill,
        limits,
    )
}

fn format_int_value(
    n: i128,
    is_bool: bool,
    spec: FormatSpec,
    limits: &Limits,
) -> Result<String, Error> {
    let type_label = if is_bool { "bool" } else { "int" };
    if matches!(spec.ty, Some('e' | 'E' | 'f' | 'F' | 'g' | 'G' | '%')) {
        return format_float_value(n as f64, spec, limits);
    }

    if spec.precision.is_some() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Precision not allowed in integer format specifier",
        ));
    }
    if spec.coerce_neg_zero {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Negative zero coercion (z) not allowed in integer format specifier",
        ));
    }

    if spec.ty == Some('c') {
        if spec.sign.is_some() {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "Sign not allowed with integer format specifier 'c'",
            ));
        }
        if spec.alt {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "Alternate form (#) not allowed with integer format specifier 'c'",
            ));
        }
        if let Some(g) = spec.grouping {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("Cannot specify '{g}' with 'c'"),
            ));
        }
        let code = u32::try_from(n)
            .ok()
            .and_then(char::from_u32)
            .ok_or_else(|| {
                Error::new(ErrorKind::InvalidOperation, "%c arg not in range(0x110000)")
            })?;
        let mut buf = [0_u8; 4];
        let body = code.encode_utf8(&mut buf);
        let align = spec.align.unwrap_or(Align::Right);
        let fill = spec.fill.unwrap_or(if spec.zero_pad { '0' } else { ' ' });
        return apply_alignment("", body, spec.width, align, fill, limits);
    }

    let (radix, uppercase, alt_prefix, group_size) = match spec.ty {
        None | Some('d' | 'n') => (10_u32, false, "", 3_usize),
        Some('b') => (2_u32, false, "0b", 4_usize),
        Some('o') => (8_u32, false, "0o", 4_usize),
        Some('x') => (16_u32, false, "0x", 4_usize),
        Some('X') => (16_u32, true, "0X", 4_usize),
        Some(other) => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("Unknown format code '{other}' for object of type '{type_label}'"),
            ));
        }
    };

    if radix != 10 && spec.grouping == Some(',') {
        let ty = spec.ty.unwrap_or('d');
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("Cannot specify ',' with '{ty}'"),
        ));
    }
    if spec.ty == Some('n') && spec.grouping.is_some() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Cannot specify grouping with 'n'",
        ));
    }

    let sign_str = if n < 0 {
        "-"
    } else {
        match spec.sign {
            Some(Sign::Plus) => "+",
            Some(Sign::Space) => " ",
            None | Some(Sign::Minus) => "",
        }
    };

    let mut prefix = String::new();
    prefix.push_str(sign_str);
    if spec.alt && !alt_prefix.is_empty() {
        prefix.push_str(alt_prefix);
    }

    let raw_digits = format_u128_radix(n.unsigned_abs(), radix, uppercase);
    let use_zero_pad = spec.zero_pad && spec.align.is_none() && spec.fill.is_none();

    if use_zero_pad {
        let width = spec.width.unwrap_or(0);
        let body = zero_pad_grouped(
            &raw_digits,
            prefix.len(),
            width,
            spec.grouping.map(|g| (g, group_size)),
        );
        let mut out = String::new();
        push_checked(&mut out, &prefix, limits)?;
        push_checked(&mut out, &body, limits)?;
        return Ok(out);
    }

    let body = match spec.grouping {
        Some(sep) => group_digits(&raw_digits, sep, group_size),
        None => raw_digits,
    };
    let align = spec.align.unwrap_or(Align::Right);
    let fill = spec.fill.unwrap_or(if spec.zero_pad { '0' } else { ' ' });
    apply_alignment(&prefix, &body, spec.width, align, fill, limits)
}

fn format_float_value(f: f64, spec: FormatSpec, limits: &Limits) -> Result<String, Error> {
    if let Some(prec) = spec.precision {
        limits.check_format_precision("str.format precision", prec)?;
    }

    let uppercase = matches!(spec.ty, Some('E'..='G'));
    match spec.ty {
        None | Some('e' | 'E' | 'f' | 'F' | 'g' | 'G' | '%' | 'n') => {}
        Some(other) => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("Unknown format code '{other}' for object of type 'float'"),
            ));
        }
    }
    if spec.ty == Some('n') && spec.grouping.is_some() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Cannot specify grouping with 'n'",
        ));
    }

    let is_percent = spec.ty == Some('%');
    let effective = if is_percent { f * 100.0 } else { f };
    let mut is_neg = !effective.is_nan() && effective.is_sign_negative();

    let raw_body = if !effective.is_finite() {
        format_non_finite(effective, uppercase).to_owned()
    } else {
        let abs_val = effective.abs();
        let mut s = match spec.ty {
            None => format_float_default(abs_val, spec.precision, spec.alt),
            Some('f' | 'F') => format_float_fixed(abs_val, spec.precision.unwrap_or(6), spec.alt),
            Some('%') => format_float_fixed(abs_val, spec.precision.unwrap_or(6), spec.alt),
            Some('e' | 'E') => {
                format_float_scientific(abs_val, spec.precision.unwrap_or(6), uppercase, spec.alt)
            }
            Some('g' | 'G' | 'n') => {
                format_float_general(abs_val, spec.precision.unwrap_or(6), uppercase, spec.alt)
            }
            Some(_) => unreachable!("validated above"),
        };
        if is_percent {
            s.push('%');
        }
        s
    };

    if spec.coerce_neg_zero && is_neg && is_formatted_zero(&raw_body) {
        is_neg = false;
    }

    let sign_str = if is_neg {
        "-"
    } else {
        match spec.sign {
            Some(Sign::Plus) => "+",
            Some(Sign::Space) => " ",
            None | Some(Sign::Minus) => "",
        }
    };

    let use_zero_pad = spec.zero_pad && spec.align.is_none() && spec.fill.is_none();
    if use_zero_pad {
        let width = spec.width.unwrap_or(0);
        let body = if effective.is_finite() {
            zero_pad_float_body(&raw_body, sign_str.len(), width, spec.grouping)
        } else {
            // Python zero-pads inf/nan to width after sign.
            let pad = width.saturating_sub(sign_str.len() + raw_body.len());
            let mut s = String::with_capacity(pad + raw_body.len());
            for _ in 0..pad {
                s.push('0');
            }
            s.push_str(&raw_body);
            s
        };
        let mut out = String::new();
        push_checked(&mut out, sign_str, limits)?;
        push_checked(&mut out, &body, limits)?;
        return Ok(out);
    }

    let body = if effective.is_finite() {
        match spec.grouping {
            Some(sep) => group_float_body(&raw_body, sep),
            None => raw_body,
        }
    } else {
        raw_body
    };

    let align = spec.align.unwrap_or(Align::Right);
    let fill = spec.fill.unwrap_or(if spec.zero_pad { '0' } else { ' ' });
    apply_alignment(sign_str, &body, spec.width, align, fill, limits)
}

fn apply_alignment(
    prefix: &str,
    body: &str,
    width: Option<usize>,
    align: Align,
    fill: char,
    limits: &Limits,
) -> Result<String, Error> {
    let content_chars = prefix.chars().count() + body.chars().count();
    let pad = width.unwrap_or(0).saturating_sub(content_chars);
    let mut out = String::new();

    match align {
        Align::Left => {
            push_checked(&mut out, prefix, limits)?;
            push_checked(&mut out, body, limits)?;
            push_repeat_checked(&mut out, fill, pad, limits)?;
        }
        Align::Right => {
            push_repeat_checked(&mut out, fill, pad, limits)?;
            push_checked(&mut out, prefix, limits)?;
            push_checked(&mut out, body, limits)?;
        }
        Align::SignAware => {
            push_checked(&mut out, prefix, limits)?;
            push_repeat_checked(&mut out, fill, pad, limits)?;
            push_checked(&mut out, body, limits)?;
        }
        Align::Center => {
            let left = pad / 2;
            let right = pad - left;
            push_repeat_checked(&mut out, fill, left, limits)?;
            push_checked(&mut out, prefix, limits)?;
            push_checked(&mut out, body, limits)?;
            push_repeat_checked(&mut out, fill, right, limits)?;
        }
    }
    Ok(out)
}
