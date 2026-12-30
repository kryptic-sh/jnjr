use crate::compiler::compile_source;
use crate::error::ErrorKind;
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;
use crate::map::Map;
use crate::value::Value;
use crate::vm::{
    DefaultHost,
    render,
};

fn eval(template: &str) -> String {
    eval_ctx(template, &Map::new(), &Limits::default()).unwrap()
}

fn eval_ctx(template: &str, ctx: &Map, limits: &Limits) -> Result<String, crate::error::Error> {
    let compiled = compile_source(template, WhitespaceConfig::default(), limits)?;
    render(&compiled, ctx, limits, &DefaultHost)
}

#[test]
fn string_filters_match_jinja2_semantics() {
    assert_eq!(eval("{{ 42 | string }}"), "42");
    assert_eq!(eval("{{ 'abc' | upper }}"), "ABC");
    assert_eq!(eval("{{ 'ABC' | lower }}"), "abc");
    assert_eq!(eval("{{ 'foo BAR' | capitalize }}"), "Foo bar");
    // Unicode titlecase on first character (German eszett -> Ss, Dz digraph -> ǅ).
    assert_eq!(eval("{{ '\u{00df}test' | capitalize }}"), "Sstest");
    assert_eq!(eval("{{ '\u{01f3}test' | capitalize }}"), "\u{01f2}test");
    // Jinja2 title splits on hyphens/whitespace/brackets, not underscores.
    assert_eq!(
        eval("{{ 'hello-world foo_bar' | title }}"),
        "Hello-World Foo_bar"
    );
    assert_eq!(eval("{{ '  hi  ' | trim }}"), "hi");
    assert_eq!(eval("{{ 'xxhixx' | trim('x') }}"), "hi");
    assert_eq!(eval("{{ 'a-b-c' | replace('-', ':') }}"), "a:b:c");
    assert_eq!(eval("{{ 'a-b-c' | replace('-', ':', 1) }}"), "a:b-c");
    assert_eq!(eval("{{ 'hi' | center(5) }}"), "  hi ");
    assert_eq!(eval("{{ 'hi' | center(6) }}"), "  hi  ");
    assert_eq!(eval("{{ 'a\nb\n\nc' | indent(2) }}"), "a\n  b\n\n  c");
    assert_eq!(
        eval("{{ 'a\nb\n\nc' | indent(2, true) }}"),
        "  a\n  b\n\n  c"
    );
    assert_eq!(
        eval("{{ 'a\nb\n\nc' | indent(2, false, true) }}"),
        "a\n  b\n  \n  c"
    );
    assert_eq!(eval("{{ 'a\nb\n' | indent(2) }}"), "a\n  b\n");
    assert_eq!(eval("{{ '' | indent(4, true, false) }}"), "    ");
    assert_eq!(eval("{{ 'a\n' | indent(4, false, true) }}"), "a\n    ");
    assert_eq!(eval("{{ '\n' | indent(4, true, true) }}"), "    \n    ");
    assert_eq!(eval("{{ 'a\r\nb' | indent(4) }}"), "a\n    b");
    assert_eq!(eval("{{ 'hello   world\tfoo' | wordcount }}"), "3");
    assert_eq!(
        eval("{{ '<p>hello <!-- c -->  <b>world</b></p>' | striptags }}"),
        "hello world"
    );
    assert_eq!(
        eval("{{ '<p>a &amp; b &#39;c&#39; &#x21;</p>' | striptags }}"),
        "a & b 'c' !"
    );
    assert_eq!(
        eval("{{ '<a href=\"x\">' | escape }}"),
        "&lt;a href=&#34;x&#34;&gt;"
    );
    assert_eq!(eval("{{ '<b>' | safe | escape }}"), "<b>");
    assert_eq!(eval("{{ ('<b>' | safe) is escaped }}"), "True");
    assert_eq!(
        eval("{{ 'hello world foo bar' | truncate(12) }}"),
        "hello..."
    );
    assert_eq!(
        eval("{{ 'hello world foo bar' | truncate(12, true) }}"),
        "hello wor..."
    );
    // Default leeway = 5 keeps length 11 string intact for length=10.
    assert_eq!(eval("{{ 'hello world' | truncate(10) }}"), "hello world");
    assert_eq!(
        eval("{{ 'hello world' | truncate(10, false, '...', 0) }}"),
        "hello..."
    );
    assert_eq!(eval("{{ 'a b/c?d=e' | urlencode }}"), "a%20b/c%3Fd%3De");
    assert_eq!(
        eval("{{ {'a': '1 2', 'b': 'c/d'} | urlencode }}"),
        "a=1+2&b=c%2Fd"
    );
}

#[test]
fn container_filters_match_jinja2_semantics() {
    assert_eq!(eval("{{ [1, 2, 3] | length }}"), "3");
    assert_eq!(eval("{{ [1, 2, 3] | count }}"), "3");
    assert_eq!(eval("{{ 'abc' | first }}"), "a");
    assert_eq!(eval("{{ [] | first is undefined }}"), "True");
    assert_eq!(eval("{{ [1, 2, 3] | last }}"), "3");
    assert_eq!(eval("{{ [] | last is undefined }}"), "True");
    assert_eq!(eval("{{ [1, 2, 3] | join(', ') }}"), "1, 2, 3");
    assert_eq!(
        eval("{{ [{'n': 'a'}, {'n': 'b'}] | join('-', attribute='n') }}"),
        "a-b"
    );
    assert_eq!(eval("{{ 'abc' | list }}"), "['a', 'b', 'c']");
    assert_eq!(eval("{{ 'abc' | reverse }}"), "cba");
    assert_eq!(eval("{{ [1, 2, 3] | reverse | list }}"), "[3, 2, 1]");
    assert_eq!(
        eval("{{ ([1, 2, 3] | reverse) is iterable and ([1, 2, 3] | reverse) is not sequence }}"),
        "True"
    );
    assert_eq!(eval("{{ ['b', 'A', 'c'] | sort }}"), "['A', 'b', 'c']");
    assert_eq!(
        eval("{{ ['b', 'A', 'c'] | sort(case_sensitive=true) }}"),
        "['A', 'b', 'c']"
    );
    assert_eq!(
        eval("{{ ['b', 'a', 'C'] | sort(reverse=true) }}"),
        "['C', 'b', 'a']"
    );
    assert_eq!(
        eval("{{ [{'k': 2}, {'k': 1}] | sort(attribute='k') }}"),
        "[{'k': 1}, {'k': 2}]"
    );
    // dictsort and items return (k, v) tuples.
    assert_eq!(
        eval("{{ {'b': 2, 'a': 1} | dictsort }}"),
        "[('a', 1), ('b', 2)]"
    );
    assert_eq!(
        eval("{{ {'b': 2, 'a': 1} | dictsort(by='value', reverse=true) }}"),
        "[('b', 2), ('a', 1)]"
    );
    assert_eq!(
        eval("{{ {'x': 1, 'y': 2} | items | list }}"),
        "[('x', 1), ('y', 2)]"
    );
    assert_eq!(
        eval("{{ ['a', 'A', 'b', 'a'] | unique | list }}"),
        "['a', 'b']"
    );
    assert_eq!(
        eval("{{ ['a', 'A', 'b'] | unique(case_sensitive=true) | list }}"),
        "['a', 'A', 'b']"
    );
    assert_eq!(eval("{{ [3, 1, 2] | min }}"), "1");
    assert_eq!(eval("{{ [3, 1, 2] | max }}"), "3");
    assert_eq!(eval("{{ [] | min is undefined }}"), "True");
    assert_eq!(eval("{{ [1, 2, 3] | sum }}"), "6");
    assert_eq!(eval("{{ [1, 2, 3] | sum(start=10) }}"), "16");
    assert_eq!(eval("{{ [{'n': 2}, {'n': 5}] | sum(attribute='n') }}"), "7");
    assert_eq!(eval("{{ {'a': 9} | attr('a') is undefined }}"), "True");
    assert_eq!(eval("{{ {'a': 9} | attr('get') is callable }}"), "True");
    assert_eq!(eval("{{ namespace(a=9) | attr('a') }}"), "9");
    assert_eq!(eval("{{ missing | default('fallback') }}"), "fallback");
    assert_eq!(eval("{{ '' | d('fallback', true) }}"), "fallback");
    assert_eq!(eval("{{ '' | d('fallback') }}"), "");

    let err = eval_ctx(
        "{{ ([1, 2, 3] | reverse) | length }}",
        &Map::new(),
        &Limits::default(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Type);
}

#[test]
fn functional_batch_slice_and_groupby_filters_work() {
    assert_eq!(eval("{{ ['a', 'b'] | map('upper') | list }}"), "['A', 'B']");
    assert_eq!(
        eval("{{ [{'a': 1}, {}] | map(attribute='a', default=0) | list }}"),
        "[1, 0]"
    );
    assert_eq!(eval("{{ [0, 1, '', 2] | select | list }}"), "[1, 2]");
    assert_eq!(eval("{{ [1, 2, 3, 4] | select('odd') | list }}"), "[1, 3]");
    assert_eq!(eval("{{ [1, 2, 3, 4] | reject('odd') | list }}"), "[2, 4]");
    assert_eq!(
        eval(
            "{{ [{'k': 'a', 'v': 1}, {'k': 'b', 'v': 2}] | selectattr('k', 'eq', 'b') | map(attribute='v') | list }}"
        ),
        "[2]"
    );
    assert_eq!(
        eval(
            "{{ [{'k': 'a', 'v': 1}, {'k': 'b', 'v': 2}] | rejectattr('k', 'eq', 'b') | map(attribute='v') | list }}"
        ),
        "[1]"
    );
    assert_eq!(
        eval("{{ [1, 2, 3, 4, 5] | batch(2, 0) | list }}"),
        "[[1, 2], [3, 4], [5, 0]]"
    );
    assert_eq!(
        eval("{{ [1, 2, 3, 4, 5] | slice(3, 0) | list }}"),
        "[[1, 2], [3, 4], [5, 0]]"
    );
    assert_eq!(
        eval(
            "{% set items = [{'k': 'b', 'v': 1}, {'k': 'a', 'v': 2}, {'k': 'b', 'v': 3}] %}{% for g, l in items | groupby('k') %}{{ g }}:{{ l | length }};{% endfor %}"
        ),
        "a:1;b:2;"
    );
    assert_eq!(
        eval(
            "{% set items = [{'k': 'b', 'v': 1}, {'k': 'a', 'v': 2}, {'k': 'b', 'v': 3}] %}{% for grp in items | groupby('k') %}{{ grp.grouper }}={{ grp.list | map(attribute='v') | list }};{% endfor %}"
        ),
        "a=[2];b=[1, 3];"
    );
    // Ordinary 2-tuples must NOT expose `.grouper` / `.list`.
    assert_eq!(eval("{{ (1, [2, 3]).grouper is undefined }}"), "True");
    assert_eq!(eval("{{ (1, [2, 3]).list is undefined }}"), "True");
    assert_eq!(
        eval("{% set pairs = {'a': [1, 2]} | items | list %}{{ pairs[0].grouper is undefined }}"),
        "True"
    );
    // GroupTuple remains a 2-element sequence equal to a plain 2-tuple.
    assert_eq!(
        eval(
            "{% set g = ([{'k': 'a'}] | groupby('k'))[0] %}{{ g is sequence }},{{ g | length }},{{ g == ('a', [{'k': 'a'}]) }}"
        ),
        "True,2,True"
    );
}

#[test]
fn output_growing_filters_enforce_resource_limits() {
    let limits = Limits {
        max_width: 16,
        max_repeated_bytes: 32,
        ..Limits::default()
    };

    let err = eval_ctx("{{ 'a' | center(32) }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_ctx("{{ 'a\nb' | indent(32) }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_ctx(
        "{{ 'aaaa' | replace('a', '0123456789') }}",
        &Map::new(),
        &limits,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_ctx("{{ [1, 2] | batch(32) | list }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_ctx("{{ [1, 2] | slice(32) | list }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let mut ctx = Map::new();
    ctx.insert_str("xs", Value::list(vec![Value::str("0123456789"); 4]));
    let err = eval_ctx("{{ xs | join('-') }}", &ctx, &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);
}
