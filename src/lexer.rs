//! Jinja2 lexer with full whitespace control, `{% raw %}` blocks, and expression tokens.

#[cfg(test)]
mod tests;
mod tokens;

pub use tokens::{
    Keyword,
    Token,
    TokenKind,
    WhitespaceConfig,
};

use crate::error::{
    Error,
    ErrorKind,
    Span,
};
use crate::limits::Limits;
use crate::pystr::is_py_space;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripMod {
    Minus,
    Plus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagKind {
    Var,
    Block,
}

/// Tokenize a Jinja2 template source under the given whitespace configuration and size limits.
///
/// # Errors
///
/// Returns [`ErrorKind::TemplateTooLarge`] if `source.len()` exceeds
/// [`Limits::max_template_bytes`], or [`ErrorKind::Syntax`] with a [`Span`] on
/// malformed tags, strings, numbers, or unbalanced delimiters.
pub fn tokenize(
    source: &str,
    whitespace: WhitespaceConfig,
    limits: &Limits,
) -> Result<Vec<Token>, Error> {
    limits.check_template_bytes(source.len())?;

    let effective = if whitespace.keep_trailing_newline {
        source
    } else {
        strip_one_trailing_newline(source)
    };

    let mut lexer = Lexer {
        src: effective,
        pos: 0,
        line: 1,
        column: 1,
        line_starting: true,
        whitespace,
        tokens: Vec::new(),
    };
    lexer.scan_root()?;
    Ok(lexer.tokens)
}

fn strip_one_trailing_newline(s: &str) -> &str {
    if let Some(stripped) = s.strip_suffix("\r\n") {
        stripped
    } else if let Some(stripped) = s.strip_suffix('\n') {
        stripped
    } else if let Some(stripped) = s.strip_suffix('\r') {
        stripped
    } else {
        s
    }
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
    column: usize,
    line_starting: bool,
    whitespace: WhitespaceConfig,
    tokens: Vec<Token>,
}

impl<'a> Lexer<'a> {
    const fn current_span(&self) -> Span {
        Span::new(self.pos, self.line, self.column)
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn advance_len(&mut self, len: usize) {
        let slice = &self.src[self.pos..self.pos + len];
        let bytes = slice.as_bytes();
        let mut lines = 0usize;
        let mut last_nl_end = None;
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\r' {
                lines += 1;
                if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
                last_nl_end = Some(i);
            } else if bytes[i] == b'\n' {
                lines += 1;
                i += 1;
                last_nl_end = Some(i);
            } else {
                i += 1;
            }
        }
        if let Some(nl_end) = last_nl_end {
            self.line += lines;
            self.column = 1 + slice[nl_end..].chars().count();
        } else {
            self.column += slice.chars().count();
        }
        self.pos += len;
    }

    fn parse_strip_mod(after_delim: &str) -> (Option<StripMod>, usize) {
        let bytes = after_delim.as_bytes();
        match bytes.first().copied() {
            Some(b'-') => (Some(StripMod::Minus), 1),
            Some(b'+') => (Some(StripMod::Plus), 1),
            _ => (None, 0),
        }
    }

    fn scan_root(&mut self) -> Result<(), Error> {
        let mut text_start = self.pos;
        let mut text_span = self.current_span();

        while self.pos < self.src.len() {
            let Some(rel) = self.rest().find('{') else {
                self.advance_len(self.src.len() - self.pos);
                break;
            };

            self.advance_len(rel);
            let tag_start = self.pos;
            let open_span = self.current_span();
            let rest = self.rest();

            if let Some(after) = rest.strip_prefix("{#") {
                let (open_mod, mod_len) = Self::parse_strip_mod(after);
                let raw_text = &self.src[text_start..tag_start];
                self.emit_root_text(raw_text, text_span, open_mod, true);
                self.advance_len(2 + mod_len);
                self.scan_comment(open_span)?;
                text_start = self.pos;
                text_span = self.current_span();
                continue;
            }

            let (tag_kind, supports_lstrip, after) = if let Some(after) = rest.strip_prefix("{{") {
                (TagKind::Var, false, after)
            } else if let Some(after) = rest.strip_prefix("{%") {
                (TagKind::Block, true, after)
            } else {
                self.advance_len(1);
                continue;
            };

            if tag_kind == TagKind::Block {
                if let Some((open_mod, close_mod, raw_tag_len)) =
                    match_raw_directive(after, "raw", false)
                {
                    let raw_text = &self.src[text_start..tag_start];
                    self.emit_root_text(raw_text, text_span, open_mod, true);
                    self.advance_len(2 + raw_tag_len);
                    self.consume_close_ws(close_mod, false);
                    self.scan_raw(open_span)?;
                    text_start = self.pos;
                    text_span = self.current_span();
                    continue;
                }
            }

            let (open_mod, mod_len) = Self::parse_strip_mod(after);
            let raw_text = &self.src[text_start..tag_start];
            self.emit_root_text(raw_text, text_span, open_mod, supports_lstrip);

            let start_kind = match tag_kind {
                TagKind::Var => TokenKind::VarStart,
                TagKind::Block => TokenKind::BlockStart,
            };
            self.tokens.push(Token::new(start_kind, open_span));
            self.advance_len(2 + mod_len);

            self.scan_tag(tag_kind, open_span)?;
            text_start = self.pos;
            text_span = self.current_span();
        }

        let tail = &self.src[text_start..self.pos];
        if !tail.is_empty() {
            self.tokens
                .push(Token::new(TokenKind::Text(tail.to_owned()), text_span));
        }

        Ok(())
    }

    fn emit_root_text(
        &mut self,
        mut text: &str,
        text_span: Span,
        open_mod: Option<StripMod>,
        supports_lstrip: bool,
    ) {
        match open_mod {
            Some(StripMod::Minus) => {
                text = text.trim_end_matches(is_py_space);
            }
            Some(StripMod::Plus) => {}
            None => {
                if supports_lstrip && self.whitespace.lstrip_blocks {
                    let line_start = match text.rfind(['\n', '\r']) {
                        Some(idx) => Some(idx + 1),
                        None if self.line_starting => Some(0),
                        None => None,
                    };
                    if let Some(start) = line_start {
                        let tail = &text[start..];
                        if !tail.is_empty() && tail.chars().all(|c| c == ' ' || c == '\t') {
                            text = &text[..start];
                        }
                    }
                }
            }
        }
        if !text.is_empty() {
            self.tokens
                .push(Token::new(TokenKind::Text(text.to_owned()), text_span));
        }
    }

    fn consume_close_ws(&mut self, close_mod: Option<StripMod>, supports_trim: bool) {
        match close_mod {
            Some(StripMod::Minus) => {
                let mut len = 0usize;
                let mut last_was_nl = false;
                for ch in self.rest().chars() {
                    if !is_py_space(ch) {
                        break;
                    }
                    last_was_nl = ch == '\n' || ch == '\r';
                    len += ch.len_utf8();
                }
                if len > 0 {
                    self.advance_len(len);
                }
                self.line_starting = last_was_nl;
            }
            Some(StripMod::Plus) => {
                self.line_starting = false;
            }
            None => {
                if supports_trim && self.whitespace.trim_blocks {
                    let rest = self.rest();
                    if rest.starts_with("\r\n") {
                        self.advance_len(2);
                        self.line_starting = true;
                        return;
                    }
                    if rest.starts_with('\n') || rest.starts_with('\r') {
                        self.advance_len(1);
                        self.line_starting = true;
                        return;
                    }
                }
                self.line_starting = false;
            }
        }
    }

    fn scan_comment(&mut self, open_span: Span) -> Result<(), Error> {
        let content_start = self.pos;
        let Some(rel) = self.rest().find("#}") else {
            return Err(
                Error::new(ErrorKind::Syntax, "unclosed comment tag '{#'").with_span(open_span)
            );
        };
        let end_marker_pos = self.pos + rel;
        let close_mod = if end_marker_pos > content_start {
            match self.src.as_bytes()[end_marker_pos - 1] {
                b'-' => Some(StripMod::Minus),
                b'+' => Some(StripMod::Plus),
                _ => None,
            }
        } else {
            None
        };
        self.advance_len(rel + 2);
        self.consume_close_ws(close_mod, true);
        Ok(())
    }

    fn scan_raw(&mut self, open_span: Span) -> Result<(), Error> {
        let body_start = self.pos;
        let body_span = self.current_span();

        while self.pos < self.src.len() {
            let Some(rel) = self.rest().find("{%") else {
                break;
            };
            self.advance_len(rel);
            let end_tag_start = self.pos;
            if let Some((end_open_mod, end_close_mod, raw_end_len)) =
                match_raw_directive(&self.rest()[2..], "endraw", true)
            {
                let body = &self.src[body_start..end_tag_start];
                self.emit_root_text(body, body_span, end_open_mod, true);
                self.advance_len(2 + raw_end_len);
                self.consume_close_ws(end_close_mod, true);
                return Ok(());
            }
            self.advance_len(2);
        }

        Err(Error::new(
            ErrorKind::Syntax,
            "unclosed raw block; expected '{% endraw %}'",
        )
        .with_span(open_span))
    }

    fn scan_tag(&mut self, tag_kind: TagKind, open_span: Span) -> Result<(), Error> {
        let mut balancing: Vec<char> = Vec::new();
        let mut just_saw_str = false;

        loop {
            let ws_len: usize = self
                .rest()
                .chars()
                .take_while(|&c| is_py_space(c))
                .map(char::len_utf8)
                .sum();
            if ws_len > 0 {
                self.advance_len(ws_len);
            }

            if self.pos >= self.src.len() {
                let msg = match tag_kind {
                    TagKind::Var => "unclosed variable tag '{{'",
                    TagKind::Block => "unclosed block tag '{%'",
                };
                return Err(Error::new(ErrorKind::Syntax, msg).with_span(open_span));
            }

            if balancing.is_empty() {
                let rest = self.rest();
                match tag_kind {
                    TagKind::Var => {
                        if rest.starts_with("-}}") {
                            let span = self.current_span();
                            self.advance_len(3);
                            self.tokens.push(Token::new(TokenKind::VarEnd, span));
                            self.consume_close_ws(Some(StripMod::Minus), false);
                            return Ok(());
                        }
                        if rest.starts_with("}}") {
                            let span = self.current_span();
                            self.advance_len(2);
                            self.tokens.push(Token::new(TokenKind::VarEnd, span));
                            self.consume_close_ws(None, false);
                            return Ok(());
                        }
                    }
                    TagKind::Block => {
                        if rest.starts_with("-%}") {
                            let span = self.current_span();
                            self.advance_len(3);
                            self.tokens.push(Token::new(TokenKind::BlockEnd, span));
                            self.consume_close_ws(Some(StripMod::Minus), true);
                            return Ok(());
                        }
                        if rest.starts_with("+%}") {
                            let span = self.current_span();
                            self.advance_len(3);
                            self.tokens.push(Token::new(TokenKind::BlockEnd, span));
                            self.consume_close_ws(Some(StripMod::Plus), true);
                            return Ok(());
                        }
                        if rest.starts_with("%}") {
                            let span = self.current_span();
                            self.advance_len(2);
                            self.tokens.push(Token::new(TokenKind::BlockEnd, span));
                            self.consume_close_ws(None, true);
                            return Ok(());
                        }
                    }
                }
            }

            let tok_span = self.current_span();
            let first = self
                .rest()
                .chars()
                .next()
                .expect("pos < src.len() verified above");

            if first == '\'' || first == '"' {
                let s = self.scan_string(tok_span, first)?;
                if just_saw_str {
                    if let Some(Token {
                        kind: TokenKind::Str(prev),
                        ..
                    }) = self.tokens.last_mut()
                    {
                        prev.push_str(&s);
                    }
                } else {
                    self.tokens.push(Token::new(TokenKind::Str(s), tok_span));
                    just_saw_str = true;
                }
                continue;
            }

            just_saw_str = false;

            if first.is_ascii_digit() {
                let preceded_by_dot = self.pos > 0 && self.src.as_bytes()[self.pos - 1] == b'.';
                let kind = self.scan_number(tok_span, preceded_by_dot)?;
                self.tokens.push(Token::new(kind, tok_span));
                continue;
            }

            if first == '_' || first.is_alphabetic() {
                let kind = self.scan_ident_or_keyword();
                self.tokens.push(Token::new(kind, tok_span));
                continue;
            }

            let kind = self.scan_operator(tok_span, &mut balancing)?;
            self.tokens.push(Token::new(kind, tok_span));
        }
    }

    fn scan_string(&mut self, open_span: Span, quote: char) -> Result<String, Error> {
        self.advance_len(1);
        let mut out = String::new();

        while self.pos < self.src.len() {
            let rest = self.rest();
            let ch = rest.chars().next().expect("pos < src.len()");
            if ch == quote {
                self.advance_len(1);
                return Ok(out);
            }
            if ch == '\\' {
                let esc_span = self.current_span();
                self.advance_len(1);
                self.scan_escape_into(esc_span, &mut out)?;
                continue;
            }
            if let Some(seg_len) = rest.find([quote, '\\']) {
                out.push_str(&rest[..seg_len]);
                self.advance_len(seg_len);
            } else {
                return Err(Error::new(ErrorKind::Syntax, "unterminated string literal")
                    .with_span(open_span));
            }
        }

        Err(Error::new(ErrorKind::Syntax, "unterminated string literal").with_span(open_span))
    }

    fn scan_escape_into(&mut self, esc_span: Span, out: &mut String) -> Result<(), Error> {
        if self.pos >= self.src.len() {
            return Err(
                Error::new(ErrorKind::Syntax, "unterminated escape sequence").with_span(esc_span),
            );
        }
        let rest = self.rest();
        if rest.starts_with("\r\n") {
            self.advance_len(2);
            return Ok(());
        }
        let next = rest.chars().next().expect("pos < src.len()");
        if next == '\n' || next == '\r' {
            self.advance_len(1);
            return Ok(());
        }
        self.advance_len(next.len_utf8());
        match next {
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'a' => out.push('\x07'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0c'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'v' => out.push('\x0b'),
            'x' => out.push(self.scan_hex_escape(2, "\\xXX", esc_span)?),
            'u' => out.push(self.scan_hex_escape(4, "\\uXXXX", esc_span)?),
            'U' => out.push(self.scan_hex_escape(8, "\\UXXXXXXXX", esc_span)?),
            '0'..='7' => {
                let mut val = u32::from(next as u8 - b'0');
                for _ in 0..2 {
                    let Some(&b) = self.rest().as_bytes().first() else {
                        break;
                    };
                    if !(b'0'..=b'7').contains(&b) {
                        break;
                    }
                    val = val * 8 + u32::from(b - b'0');
                    self.advance_len(1);
                }
                let ch = char::from_u32(val).ok_or_else(|| {
                    Error::new(ErrorKind::Syntax, "invalid octal escape sequence")
                        .with_span(esc_span)
                })?;
                out.push(ch);
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
        Ok(())
    }

    fn scan_hex_escape(
        &mut self,
        digits: usize,
        label: &str,
        esc_span: Span,
    ) -> Result<char, Error> {
        let rest = self.rest();
        if rest.len() < digits {
            return Err(
                Error::new(ErrorKind::Syntax, format!("truncated {label} escape"))
                    .with_span(esc_span),
            );
        }
        let hex = &rest.as_bytes()[..digits];
        let mut val = 0u32;
        for &b in hex {
            let digit = match b {
                b'0'..=b'9' => u32::from(b - b'0'),
                b'a'..=b'f' => u32::from(b - b'a' + 10),
                b'A'..=b'F' => u32::from(b - b'A' + 10),
                _ => {
                    return Err(
                        Error::new(ErrorKind::Syntax, format!("invalid {label} escape"))
                            .with_span(esc_span),
                    );
                }
            };
            val = val * 16 + digit;
        }
        self.advance_len(digits);
        char::from_u32(val).ok_or_else(|| {
            Error::new(ErrorKind::Syntax, "illegal Unicode character in escape").with_span(esc_span)
        })
    }

    fn scan_number(&mut self, start_span: Span, preceded_by_dot: bool) -> Result<TokenKind, Error> {
        let bytes = self.rest().as_bytes();

        if !preceded_by_dot {
            let int_len = scan_radix_digits(bytes, is_dec_digit);
            let mut cursor = int_len;
            let mut is_float = false;

            if cursor < bytes.len() && bytes[cursor] == b'.' {
                let frac_len = scan_radix_digits(&bytes[cursor + 1..], is_dec_digit);
                if frac_len > 0 {
                    cursor += 1 + frac_len;
                    is_float = true;
                }
            }

            if cursor < bytes.len() && (bytes[cursor] == b'e' || bytes[cursor] == b'E') {
                let mut exp_cursor = cursor + 1;
                if exp_cursor < bytes.len()
                    && (bytes[exp_cursor] == b'+' || bytes[exp_cursor] == b'-')
                {
                    exp_cursor += 1;
                }
                let exp_len = scan_radix_digits(&bytes[exp_cursor..], is_dec_digit);
                if exp_len > 0 {
                    cursor = exp_cursor + exp_len;
                    is_float = true;
                }
            }

            if is_float {
                let raw = &self.rest()[..cursor];
                let val = parse_float_literal(raw, start_span)?;
                self.advance_len(cursor);
                return Ok(TokenKind::Float(val));
            }
        }

        if bytes.len() >= 3 && bytes[0] == b'0' {
            if let Some((radix, pred)) = radix_spec(bytes[1]) {
                let body_start = if bytes[2] == b'_' { 3 } else { 2 };
                let body_len = scan_radix_digits(&bytes[body_start..], pred);
                if body_len > 0 {
                    let total_len = body_start + body_len;
                    let raw = &self.rest()[2..total_len];
                    let val = parse_int_literal(raw, radix, start_span)?;
                    self.advance_len(total_len);
                    return Ok(TokenKind::Int(val));
                }
            }
        }

        if bytes[0] == b'0' {
            let len = scan_radix_digits(bytes, |b| b == b'0');
            self.advance_len(len);
            return Ok(TokenKind::Int(0));
        }

        let len = scan_radix_digits(bytes, is_dec_digit);
        let raw = &self.rest()[..len];
        let val = parse_int_literal(raw, 10, start_span)?;
        self.advance_len(len);
        Ok(TokenKind::Int(val))
    }

    fn scan_ident_or_keyword(&mut self) -> TokenKind {
        let len: usize = self
            .rest()
            .chars()
            .take_while(|&c| c == '_' || c.is_alphanumeric())
            .map(char::len_utf8)
            .sum();
        let word = &self.rest()[..len];
        let kind = match Keyword::from_str_exact(word) {
            Some(kw) => TokenKind::Keyword(kw),
            None => TokenKind::Ident(word.to_owned()),
        };
        self.advance_len(len);
        kind
    }

    fn scan_operator(&mut self, span: Span, balancing: &mut Vec<char>) -> Result<TokenKind, Error> {
        let rest = self.rest();
        if let Some((kind, len)) = two_char_operator(rest) {
            self.advance_len(len);
            return Ok(kind);
        }

        let ch = rest.chars().next().expect("pos < src.len()");
        let kind = match ch {
            '+' => TokenKind::Plus,
            '-' => TokenKind::Minus,
            '*' => TokenKind::Star,
            '/' => TokenKind::Slash,
            '%' => TokenKind::Percent,
            '~' => TokenKind::Tilde,
            '|' => TokenKind::Pipe,
            '=' => TokenKind::Assign,
            '<' => TokenKind::Lt,
            '>' => TokenKind::Gt,
            '.' => TokenKind::Dot,
            ',' => TokenKind::Comma,
            ':' => TokenKind::Colon,
            '(' => {
                balancing.push(')');
                TokenKind::LParen
            }
            '[' => {
                balancing.push(']');
                TokenKind::LBracket
            }
            '{' => {
                balancing.push('}');
                TokenKind::LBrace
            }
            ')' | ']' | '}' => {
                let Some(expected) = balancing.pop() else {
                    return Err(
                        Error::new(ErrorKind::Syntax, format!("unexpected '{ch}'")).with_span(span)
                    );
                };
                if expected != ch {
                    return Err(Error::new(
                        ErrorKind::Syntax,
                        format!("unexpected '{ch}', expected '{expected}'"),
                    )
                    .with_span(span));
                }
                match ch {
                    ')' => TokenKind::RParen,
                    ']' => TokenKind::RBracket,
                    '}' => TokenKind::RBrace,
                    _ => unreachable!(),
                }
            }
            other => {
                return Err(Error::new(
                    ErrorKind::Syntax,
                    format!("unexpected character '{other}'"),
                )
                .with_span(span));
            }
        };
        self.advance_len(1);
        Ok(kind)
    }
}

fn two_char_operator(rest: &str) -> Option<(TokenKind, usize)> {
    let bytes = rest.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let kind = match [bytes[0], bytes[1]] {
        [b'*', b'*'] => TokenKind::DoubleStar,
        [b'/', b'/'] => TokenKind::DoubleSlash,
        [b'=', b'='] => TokenKind::Eq,
        [b'!', b'='] => TokenKind::Ne,
        [b'<', b'='] => TokenKind::Le,
        [b'>', b'='] => TokenKind::Ge,
        _ => return None,
    };
    Some((kind, 2))
}

fn match_raw_directive(
    after_open: &str,
    keyword: &str,
    allow_close_plus: bool,
) -> Option<(Option<StripMod>, Option<StripMod>, usize)> {
    let (open_mod, mut idx) = Lexer::parse_strip_mod(after_open);
    while idx < after_open.len() {
        let ch = after_open[idx..].chars().next()?;
        if !is_py_space(ch) {
            break;
        }
        idx += ch.len_utf8();
    }
    if !after_open[idx..].starts_with(keyword) {
        return None;
    }
    idx += keyword.len();
    while idx < after_open.len() {
        let ch = after_open[idx..].chars().next()?;
        if !is_py_space(ch) {
            break;
        }
        idx += ch.len_utf8();
    }
    let tail = &after_open[idx..];
    if tail.starts_with("-%}") {
        Some((open_mod, Some(StripMod::Minus), idx + 3))
    } else if allow_close_plus && tail.starts_with("+%}") {
        Some((open_mod, Some(StripMod::Plus), idx + 3))
    } else if tail.starts_with("%}") {
        Some((open_mod, None, idx + 2))
    } else {
        None
    }
}

type DigitPred = fn(u8) -> bool;

fn radix_spec(prefix: u8) -> Option<(u32, DigitPred)> {
    match prefix {
        b'b' | b'B' => Some((2, is_bin_digit)),
        b'o' | b'O' => Some((8, is_oct_digit)),
        b'x' | b'X' => Some((16, is_hex_digit)),
        _ => None,
    }
}

fn scan_radix_digits(bytes: &[u8], pred: DigitPred) -> usize {
    if bytes.is_empty() || !pred(bytes[0]) {
        return 0;
    }
    let mut i = 1;
    while i < bytes.len() {
        if pred(bytes[i]) {
            i += 1;
        } else if bytes[i] == b'_' && i + 1 < bytes.len() && pred(bytes[i + 1]) {
            i += 2;
        } else {
            break;
        }
    }
    i
}

const fn is_dec_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

const fn is_bin_digit(b: u8) -> bool {
    matches!(b, b'0' | b'1')
}

const fn is_oct_digit(b: u8) -> bool {
    matches!(b, b'0'..=b'7')
}

const fn is_hex_digit(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

fn parse_int_literal(raw: &str, radix: u32, span: Span) -> Result<i128, Error> {
    if raw.contains('_') {
        let clean: String = raw.chars().filter(|&c| c != '_').collect();
        i128::from_str_radix(&clean, radix)
    } else {
        i128::from_str_radix(raw, radix)
    }
    .map_err(|_| {
        Error::new(ErrorKind::Syntax, "integer literal exceeds i128 range").with_span(span)
    })
}

fn parse_float_literal(raw: &str, span: Span) -> Result<f64, Error> {
    if raw.contains('_') {
        let clean: String = raw.chars().filter(|&c| c != '_').collect();
        clean.parse::<f64>()
    } else {
        raw.parse::<f64>()
    }
    .map_err(|_| Error::new(ErrorKind::Syntax, "invalid float literal").with_span(span))
}
