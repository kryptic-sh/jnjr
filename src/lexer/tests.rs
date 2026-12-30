use super::*;

fn kinds(source: &str, whitespace: WhitespaceConfig) -> Result<Vec<TokenKind>, Error> {
    let tokens = tokenize(source, whitespace, &Limits::default())?;
    Ok(tokens.into_iter().map(|t| t.kind).collect())
}

fn render_text_only(source: &str, whitespace: WhitespaceConfig) -> String {
    let tokens = tokenize(source, whitespace, &Limits::default()).expect("valid template");
    let mut out = String::new();
    for tok in tokens {
        if let TokenKind::Text(s) = tok.kind {
            out.push_str(&s);
        }
    }
    out
}

#[test]
fn whitespace_config_defaults_and_chat_template_match_spec() {
    assert_eq!(
        WhitespaceConfig::default(),
        WhitespaceConfig {
            trim_blocks: false,
            lstrip_blocks: false,
            keep_trailing_newline: false,
        }
    );
    assert_eq!(
        WhitespaceConfig::chat_template(),
        WhitespaceConfig {
            trim_blocks: true,
            lstrip_blocks: true,
            keep_trailing_newline: false,
        }
    );
}

#[test]
fn empty_and_plain_text_respect_keep_trailing_newline() {
    let default_ws = WhitespaceConfig::default();
    let keep_ws = WhitespaceConfig {
        keep_trailing_newline: true,
        ..default_ws
    };

    assert_eq!(kinds("", default_ws).unwrap(), vec![]);
    assert_eq!(
        kinds("hello", default_ws).unwrap(),
        vec![TokenKind::Text("hello".to_owned())]
    );
    assert_eq!(
        kinds("hello\n", default_ws).unwrap(),
        vec![TokenKind::Text("hello".to_owned())]
    );
    assert_eq!(
        kinds("hello\r\n", default_ws).unwrap(),
        vec![TokenKind::Text("hello".to_owned())]
    );
    assert_eq!(
        kinds("hello\n\n", default_ws).unwrap(),
        vec![TokenKind::Text("hello\n".to_owned())]
    );
    assert_eq!(kinds("\n", default_ws).unwrap(), vec![]);
    assert_eq!(
        kinds("hello\n", keep_ws).unwrap(),
        vec![TokenKind::Text("hello\n".to_owned())]
    );
    assert_eq!(
        kinds("hello\r\n", keep_ws).unwrap(),
        vec![TokenKind::Text("hello\r\n".to_owned())]
    );
}

#[test]
fn trim_blocks_strips_single_newline_after_block_and_comment_only() {
    let ws = WhitespaceConfig {
        trim_blocks: true,
        lstrip_blocks: false,
        keep_trailing_newline: true,
    };

    assert_eq!(render_text_only("{% if x %}\nhi{% endif %}\n", ws), "hi");
    assert_eq!(
        render_text_only("{% if x %}\r\nhi\r\n{% endif %}\r\n", ws),
        "hi\r\n"
    );
    assert_eq!(render_text_only("{% if x %}\n\nhi{% endif %}", ws), "\nhi");
    assert_eq!(render_text_only("{# note #}\nhi", ws), "hi");
    assert_eq!(render_text_only("{{ x }}\nhi", ws), "\nhi");
    assert_eq!(
        render_text_only("{% if x +%}\nhi{% endif +%}\n", ws),
        "\nhi\n"
    );
    assert_eq!(render_text_only("{# note +#}\nhi", ws), "\nhi");
}

#[test]
fn lstrip_blocks_strips_leading_indent_on_line_for_blocks_and_comments() {
    let ws = WhitespaceConfig {
        trim_blocks: false,
        lstrip_blocks: true,
        keep_trailing_newline: true,
    };

    assert_eq!(render_text_only("  \t{% if x %}b{% endif %}", ws), "b");
    assert_eq!(render_text_only("a\n  {% if x %}b{% endif %}", ws), "a\nb");
    assert_eq!(
        render_text_only("a\r\n\t {% if x %}b{% endif %}", ws),
        "a\r\nb"
    );
    assert_eq!(render_text_only("  {# c #}hi", ws), "hi");
    // Inline after text or variable or non-trimmed tag does not lstrip.
    assert_eq!(render_text_only("a  {% if x %}b{% endif %}", ws), "a  b");
    assert_eq!(
        render_text_only("  {# c #}  {% if x %}b{% endif %}", ws),
        "  b"
    );
    assert_eq!(
        render_text_only("  {{ x }}  {% if x %}b{% endif %}", ws),
        "    b"
    );
    // Plus modifier suppresses lstrip_blocks; variable tags never lstrip.
    assert_eq!(render_text_only("  {%+ if x %}b{% endif %}", ws), "  b");
    assert_eq!(render_text_only("  {#+ c +#}hi", ws), "  hi");
    assert_eq!(render_text_only("  {{ x }}", ws), "  ");
}

#[test]
fn chat_template_mode_chains_trim_blocks_and_lstrip_blocks_across_lines() {
    let ws = WhitespaceConfig::chat_template();
    let tpl = "A\n  {# header #}\n  {% if x %}\n  B\n  {% endif %}\nC\n";
    assert_eq!(render_text_only(tpl, ws), "A\n  B\nC");

    let plus_tpl = "A\n  {%+ if x +%}\nB\n  {%+ endif +%}\nC";
    assert_eq!(render_text_only(plus_tpl, ws), "A\n  \nB\n  \nC");
}

#[test]
fn minus_modifiers_strip_all_adjacent_whitespace_across_all_tag_kinds() {
    let ws = WhitespaceConfig::default();

    assert_eq!(render_text_only("a  \n\t {{- x -}} \n\t b", ws), "ab");
    assert_eq!(
        render_text_only("a \n {%- if x -%} \n b \n {%- endif -%} \n c", ws),
        "abc"
    );
    assert_eq!(render_text_only("a \n {#- comment -#} \n b", ws), "ab");

    // Degenerate `{-#}`, `{%-%}`, `{{-}}`: `-` belongs to opener, closer has no `-`.
    let keep_ws = WhitespaceConfig {
        keep_trailing_newline: true,
        ..WhitespaceConfig::chat_template()
    };
    assert_eq!(render_text_only("  {#-#}\nhi", keep_ws), "hi");
    assert_eq!(render_text_only("  {#+#}\nhi", keep_ws), "  hi");
    assert_eq!(render_text_only("  {#- -#}\nhi", keep_ws), "hi");
    assert_eq!(render_text_only("  {{-}}\nhi", keep_ws), "\nhi");
}

#[test]
fn raw_blocks_preserve_jinja_delimiters_and_honor_whitespace_control() {
    let default_ws = WhitespaceConfig::default();
    let chat_ws = WhitespaceConfig::chat_template();

    assert_eq!(
        kinds("{% raw %}{{ x }}{% if y %}{# z #}{% endraw %}", default_ws).unwrap(),
        vec![TokenKind::Text("{{ x }}{% if y %}{# z #}".to_owned())]
    );
    assert_eq!(
        kinds("{% raw %}a {% endraw foo %} b{% endraw %}", default_ws).unwrap(),
        vec![TokenKind::Text("a {% endraw foo %} b".to_owned())]
    );
    assert_eq!(
        kinds("{%raw%}x{%endraw%}", default_ws).unwrap(),
        vec![TokenKind::Text("x".to_owned())]
    );
    assert_eq!(
        kinds(
            "  {%- raw -%}\n  {{ x }}  \n  {%- endraw -%}\nnext",
            default_ws
        )
        .unwrap(),
        vec![
            TokenKind::Text("{{ x }}".to_owned()),
            TokenKind::Text("next".to_owned()),
        ]
    );
    assert_eq!(
        render_text_only("  {% raw %}\n  {{ x }}\n  {% endraw %}\nnext", chat_ws),
        "\n  {{ x }}\nnext"
    );
    assert_eq!(
        render_text_only("  {% raw -%}\n  {{ x }}\n  {% endraw %}\nnext", chat_ws),
        "{{ x }}\nnext"
    );
    assert_eq!(render_text_only("{% raw %}\n  {% endraw %}", chat_ws), "\n");
    assert_eq!(
        render_text_only(
            "  {%+ raw %}\n  {{ x }}\n  {%+ endraw +%}\nnext",
            WhitespaceConfig {
                keep_trailing_newline: true,
                ..chat_ws
            }
        ),
        "  \n  {{ x }}\n  \nnext"
    );

    // Extra arguments or `+%}` on `raw` are lexed as a regular block tag so the parser rejects them.
    assert_eq!(
        kinds("{% raw x %}", default_ws).unwrap(),
        vec![
            TokenKind::BlockStart,
            TokenKind::Keyword(Keyword::Raw),
            TokenKind::Ident("x".to_owned()),
            TokenKind::BlockEnd,
        ]
    );
    assert_eq!(
        kinds("{% raw +%}", default_ws).unwrap(),
        vec![
            TokenKind::BlockStart,
            TokenKind::Keyword(Keyword::Raw),
            TokenKind::BlockEnd,
        ]
    );
}

#[test]
fn string_literals_decode_escapes_and_concatenate_adjacent_literals() {
    let ws = WhitespaceConfig::default();

    assert_eq!(
        kinds(
            r#"{{ 'a\nb\rc\td\\\'\"\a\b\f\v\0\101\400\x4a\u03b1\U0001f600\q' }}"#,
            ws
        )
        .unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Str(
                "a\nb\rc\td\\'\"\x07\x08\x0c\x0b\0A\u{100}\x4a\u{3b1}\u{1f600}\\q".to_owned()
            ),
            TokenKind::VarEnd,
        ]
    );

    // Line continuations inside strings.
    assert_eq!(
        kinds("{{ 'ab\\\ncd\\\r\nef\\\rgh' }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Str("abcdefgh".to_owned()),
            TokenKind::VarEnd,
        ]
    );

    // Implicit adjacent concatenation (and triple-quote degeneracy matching Jinja2).
    assert_eq!(
        kinds("{{ 'hello' \" \" 'world' }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Str("hello world".to_owned()),
            TokenKind::VarEnd,
        ]
    );
    assert_eq!(
        kinds("{{ '''abc''' }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Str("abc".to_owned()),
            TokenKind::VarEnd,
        ]
    );
    // Raw prefix is NOT supported in Python Jinja2 (`r` is an identifier before a string).
    assert_eq!(
        kinds(r"{{ r'\n' }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Ident("r".to_owned()),
            TokenKind::Str("\n".to_owned()),
            TokenKind::VarEnd,
        ]
    );
}

#[test]
fn numeric_literals_handle_bases_underscores_floats_and_dot_indexing() {
    let ws = WhitespaceConfig::default();

    assert_eq!(
        kinds(
            "{{ 0 0_0 42 1_000_000 0b10_10 0B_11 0o7_7 0O_10 0x_ff 0X1A_2b }}",
            ws
        )
        .unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Int(0),
            TokenKind::Int(0),
            TokenKind::Int(42),
            TokenKind::Int(1_000_000),
            TokenKind::Int(0b1010),
            TokenKind::Int(0b11),
            TokenKind::Int(0o77),
            TokenKind::Int(0o10),
            TokenKind::Int(0xff),
            TokenKind::Int(0x1a2b),
            TokenKind::VarEnd,
        ]
    );

    assert_eq!(
        kinds("{{ 1.5 00.5 1e5 1E+5 1e-5 1_0.2_5e-1_0 }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Float(1.5),
            TokenKind::Float(0.5),
            TokenKind::Float(1e5),
            TokenKind::Float(1e5),
            TokenKind::Float(1e-5),
            TokenKind::Float(10.25e-10),
            TokenKind::VarEnd,
        ]
    );

    // `(?<!\.)` keeps tuple/list dot indexing `t.0.1` and `1.e5` attribute access intact.
    assert_eq!(
        kinds("{{ t.0.1 1.e5 1.attr .5 1. }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Ident("t".to_owned()),
            TokenKind::Dot,
            TokenKind::Int(0),
            TokenKind::Dot,
            TokenKind::Int(1),
            TokenKind::Int(1),
            TokenKind::Dot,
            TokenKind::Ident("e5".to_owned()),
            TokenKind::Int(1),
            TokenKind::Dot,
            TokenKind::Ident("attr".to_owned()),
            TokenKind::Dot,
            TokenKind::Int(5),
            TokenKind::Int(1),
            TokenKind::Dot,
            TokenKind::VarEnd,
        ]
    );

    // Leading zeros or incomplete underscores split just like Jinja2's regexes.
    assert_eq!(
        kinds("{{ 007 0x 1_ }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Int(0),
            TokenKind::Int(7),
            TokenKind::Int(0),
            TokenKind::Ident("x".to_owned()),
            TokenKind::Int(1),
            TokenKind::Ident("_".to_owned()),
            TokenKind::VarEnd,
        ]
    );
}

#[test]
fn keywords_identifiers_and_operators_tokenize_cleanly() {
    let ws = WhitespaceConfig::default();

    let all_keywords = "{% and or not in is if else elif endif for endfor break continue recursive \
        set endset macro endmacro call endcall with endwith filter endfilter generation \
        endgeneration raw endraw true True false False none None café _x1 %}";
    let toks = kinds(all_keywords, ws).unwrap();
    assert_eq!(
        toks,
        vec![
            TokenKind::BlockStart,
            TokenKind::Keyword(Keyword::And),
            TokenKind::Keyword(Keyword::Or),
            TokenKind::Keyword(Keyword::Not),
            TokenKind::Keyword(Keyword::In),
            TokenKind::Keyword(Keyword::Is),
            TokenKind::Keyword(Keyword::If),
            TokenKind::Keyword(Keyword::Else),
            TokenKind::Keyword(Keyword::Elif),
            TokenKind::Keyword(Keyword::EndIf),
            TokenKind::Keyword(Keyword::For),
            TokenKind::Keyword(Keyword::EndFor),
            TokenKind::Keyword(Keyword::Break),
            TokenKind::Keyword(Keyword::Continue),
            TokenKind::Keyword(Keyword::Recursive),
            TokenKind::Keyword(Keyword::Set),
            TokenKind::Keyword(Keyword::EndSet),
            TokenKind::Keyword(Keyword::Macro),
            TokenKind::Keyword(Keyword::EndMacro),
            TokenKind::Keyword(Keyword::Call),
            TokenKind::Keyword(Keyword::EndCall),
            TokenKind::Keyword(Keyword::With),
            TokenKind::Keyword(Keyword::EndWith),
            TokenKind::Keyword(Keyword::Filter),
            TokenKind::Keyword(Keyword::EndFilter),
            TokenKind::Keyword(Keyword::Generation),
            TokenKind::Keyword(Keyword::EndGeneration),
            TokenKind::Keyword(Keyword::Raw),
            TokenKind::Keyword(Keyword::EndRaw),
            TokenKind::Keyword(Keyword::True),
            TokenKind::Keyword(Keyword::PyTrue),
            TokenKind::Keyword(Keyword::False),
            TokenKind::Keyword(Keyword::PyFalse),
            TokenKind::Keyword(Keyword::None),
            TokenKind::Keyword(Keyword::PyNone),
            TokenKind::Ident("café".to_owned()),
            TokenKind::Ident("_x1".to_owned()),
            TokenKind::BlockEnd,
        ]
    );

    assert_eq!(Keyword::True.as_bool(), Some(true));
    assert_eq!(Keyword::PyFalse.as_bool(), Some(false));
    assert!(Keyword::PyNone.is_none());
    assert_eq!(TokenKind::Keyword(Keyword::PyTrue).as_name(), Some("True"));
    assert_eq!(TokenKind::Keyword(Keyword::True).as_name(), Some("true"));

    let ops = "{{ + - * ** / // % ~ | = == != < <= > >= . , : ([{}]) }}";
    assert_eq!(
        kinds(ops, ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Plus,
            TokenKind::Minus,
            TokenKind::Star,
            TokenKind::DoubleStar,
            TokenKind::Slash,
            TokenKind::DoubleSlash,
            TokenKind::Percent,
            TokenKind::Tilde,
            TokenKind::Pipe,
            TokenKind::Assign,
            TokenKind::Eq,
            TokenKind::Ne,
            TokenKind::Lt,
            TokenKind::Le,
            TokenKind::Gt,
            TokenKind::Ge,
            TokenKind::Dot,
            TokenKind::Comma,
            TokenKind::Colon,
            TokenKind::LParen,
            TokenKind::LBracket,
            TokenKind::LBrace,
            TokenKind::RBrace,
            TokenKind::RBracket,
            TokenKind::RParen,
            TokenKind::VarEnd,
        ]
    );

    // Nested braces without intervening space close inner dicts before `}}`.
    assert_eq!(
        kinds("{{ {'a': {'b': 1}}}}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::LBrace,
            TokenKind::Str("a".to_owned()),
            TokenKind::Colon,
            TokenKind::LBrace,
            TokenKind::Str("b".to_owned()),
            TokenKind::Colon,
            TokenKind::Int(1),
            TokenKind::RBrace,
            TokenKind::RBrace,
            TokenKind::VarEnd,
        ]
    );
}

#[test]
fn spans_track_byte_offsets_lines_and_unicode_columns() {
    let src = "héllo\r\n{{ x + 1 }}";
    let tokens = tokenize(src, WhitespaceConfig::default(), &Limits::default()).unwrap();
    assert_eq!(
        tokens,
        vec![
            Token::new(TokenKind::Text("héllo\r\n".to_owned()), Span::new(0, 1, 1)),
            Token::new(TokenKind::VarStart, Span::new(8, 2, 1)),
            Token::new(TokenKind::Ident("x".to_owned()), Span::new(11, 2, 4)),
            Token::new(TokenKind::Plus, Span::new(13, 2, 6)),
            Token::new(TokenKind::Int(1), Span::new(15, 2, 8)),
            Token::new(TokenKind::VarEnd, Span::new(17, 2, 10)),
        ]
    );
}

#[test]
fn syntax_errors_report_accurate_spans_and_limits_reject_oversized_templates() {
    let ws = WhitespaceConfig::default();

    let err = tokenize("hi\n{{ x", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(3, 2, 1)));

    let err = tokenize("{% if x", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(0, 1, 1)));

    let err = tokenize("a\n{# unclosed", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(2, 2, 1)));

    let err = tokenize("  {% raw %}abc", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(2, 1, 3)));

    let err = tokenize("{{ 'unterminated", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(3, 1, 4)));

    for bad_esc in [
        r"{{ '\x4' }}",
        r"{{ '\u004' }}",
        r"{{ '\U0000004' }}",
        r"{{ '\uD800' }}",
        r"{{ '\U00110000' }}",
    ] {
        let err = tokenize(bad_esc, ws, &Limits::default()).unwrap_err();
        assert_eq!(err.kind(), &ErrorKind::Syntax, "{bad_esc}");
        assert_eq!(err.span(), Some(Span::new(4, 1, 5)), "{bad_esc}");
    }

    let err = tokenize("{{ (1 }}", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(6, 1, 7)));

    let err = tokenize("{{ [1) }}", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(5, 1, 6)));

    let err = tokenize("{{ 1 ) }}", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(5, 1, 6)));

    let err = tokenize("{{ a @ b }}", ws, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(5, 1, 6)));

    let err = tokenize(
        "{{ 9999999999999999999999999999999999999999 }}",
        ws,
        &Limits::default(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(3, 1, 4)));

    let limits = Limits {
        max_template_bytes: 5,
        ..Limits::default()
    };
    assert!(tokenize("hello", ws, &limits).is_ok());
    let err = tokenize("hello!", ws, &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::TemplateTooLarge);
}

#[test]
fn float_overflow_and_plus_exponent_tokenize_cleanly() {
    let ws = WhitespaceConfig::default();
    assert_eq!(
        kinds("{{ 1e999 1_0.5_0e+2_0 }}", ws).unwrap(),
        vec![
            TokenKind::VarStart,
            TokenKind::Float(f64::INFINITY),
            TokenKind::Float(10.5e20),
            TokenKind::VarEnd,
        ]
    );
}

#[test]
fn chat_template_snippet_tokenizes_with_expected_whitespace() {
    let tpl = "\
  {% for msg in messages %}\n\
    {% if msg.role == 'assistant' %}\n\
      {% generation %}{{ msg.content }}{% endgeneration %}\n\
    {% endif %}\n\
  {% endfor %}\n";
    let tokens = tokenize(tpl, WhitespaceConfig::chat_template(), &Limits::default()).unwrap();
    let has_text = tokens.iter().any(|t| matches!(t.kind, TokenKind::Text(_)));
    assert!(!has_text);
    assert!(
        tokens
            .iter()
            .any(|t| t.kind == TokenKind::Keyword(Keyword::Generation))
    );
    assert!(
        tokens
            .iter()
            .any(|t| t.kind == TokenKind::Keyword(Keyword::EndGeneration))
    );
}
