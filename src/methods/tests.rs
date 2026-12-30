use crate::compiler::compile_source;
use crate::error::{
    Error,
    ErrorKind,
};
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;
use crate::map::Map;
use crate::value::{
    Callable,
    SharedList,
    Value,
};
use crate::vm::{
    DefaultHost,
    Host,
    render,
};

fn eval(template: &str) -> String {
    eval_with(template, &Map::new(), &Limits::default(), &DefaultHost).unwrap()
}

fn eval_with(template: &str, ctx: &Map, limits: &Limits, host: &dyn Host) -> Result<String, Error> {
    let compiled = compile_source(template, WhitespaceConfig::default(), limits)?;
    render(&compiled, ctx, limits, host)
}

#[test]
fn str_strip_variants_use_python_whitespace_and_optional_chars() {
    let mut ctx = Map::new();
    ctx.insert_str("s", Value::str(" \t\u{001c}\u{001f}hello\u{001d}\n "));
    assert_eq!(
        eval_with(
            "{{ s.strip() }}|{{ s.lstrip() | length if false else s.lstrip() }}|{{ s.rstrip() }}",
            &ctx,
            &Limits::default(),
            &DefaultHost,
        )
        .unwrap(),
        "hello|hello\u{001d}\n | \t\u{001c}\u{001f}hello"
    );
    assert_eq!(eval("{{ 'xyxhelloy'.strip('xy') }}"), "hello");
    assert_eq!(eval("{{ 'xyxhelloy'.lstrip('xy') }}"), "helloy");
    assert_eq!(eval("{{ 'xyxhelloy'.rstrip('xy') }}"), "xyxhello");
    assert_eq!(eval("{{ '  hi  '.strip(none) }}"), "hi");
}

#[test]
fn str_startswith_and_endswith_handle_tuples_and_slice_bounds() {
    assert_eq!(eval("{{ 'hello'.startswith('he') }}"), "True");
    assert_eq!(eval("{{ 'hello'.startswith(('ha', 'he')) }}"), "True");
    assert_eq!(eval("{{ 'hello'.startswith(()) }}"), "False");
    assert_eq!(eval("{{ 'hello'.startswith('ell', 1, 4) }}"), "True");
    assert_eq!(eval("{{ 'hello'.startswith('ell', 1, 3) }}"), "False");
    assert_eq!(eval("{{ 'hello'.startswith('lo', -2) }}"), "True");
    assert_eq!(eval("{{ 'hello'.startswith('', 5) }}"), "True");
    assert_eq!(eval("{{ 'hello'.startswith('', 100) }}"), "False");

    assert_eq!(eval("{{ 'hello'.endswith(('lo', 'no')) }}"), "True");
    assert_eq!(eval("{{ 'hello'.endswith('ll', 1, 4) }}"), "True");
    assert_eq!(eval("{{ 'hello'.endswith('', 5) }}"), "True");
    assert_eq!(eval("{{ 'hello'.endswith('', 100) }}"), "False");

    let err = eval_with(
        "{{ 'hello'.startswith((1,)) }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Type);
}

#[test]
fn str_split_rsplit_and_splitlines_match_python_semantics() {
    assert_eq!(eval("{{ ''.split() }}"), "[]");
    assert_eq!(eval("{{ '   '.split() }}"), "[]");
    assert_eq!(eval("{{ '  a  b  '.split(none, 0) }}"), "['a  b  ']");
    assert_eq!(
        eval("{{ '  a  b  c  '.split(none, 1) }}"),
        "['a', 'b  c  ']"
    );
    assert_eq!(eval("{{ '  a  b  '.rsplit(none, 0) }}"), "['  a  b']");
    assert_eq!(
        eval("{{ '  a  b  c  '.rsplit(none, 1) }}"),
        "['  a  b', 'c']"
    );
    assert_eq!(eval("{{ ''.split(',') }}"), "['']");
    assert_eq!(eval("{{ 'a,b,c'.split(',', 1) }}"), "['a', 'b,c']");
    assert_eq!(eval("{{ 'a,b,c'.rsplit(',', 1) }}"), "['a,b', 'c']");
    assert_eq!(eval("{{ 'aaa'.split('aa') }}"), "['', 'a']");
    assert_eq!(eval("{{ 'aaa'.rsplit('aa') }}"), "['a', '']");
    assert_eq!(
        eval("{{ 'a,b,c'.split(sep=',', maxsplit=1) }}"),
        "['a', 'b,c']"
    );

    let err = eval_with(
        "{{ 'abc'.split('') }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);

    let mut ctx = Map::new();
    ctx.insert_str(
        "lines",
        Value::str(
            "a\nb\r\nc\rd\u{000b}e\u{000c}f\u{001c}g\u{001d}h\u{001e}i\u{0085}j\u{2028}k\u{2029}l",
        ),
    );
    assert_eq!(
        eval_with(
            "{{ lines.splitlines() }}",
            &ctx,
            &Limits::default(),
            &DefaultHost,
        )
        .unwrap(),
        "['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l']"
    );
    assert_eq!(
        eval("{{ 'a\\r\\nb\\n'.splitlines(true) }}"),
        "['a\\r\\n', 'b\\n']"
    );
    assert_eq!(
        eval("{{ 'a\\nb'.splitlines(keepends=true) }}"),
        "['a\\n', 'b']"
    );
    assert_eq!(eval("{{ ''.splitlines() }}"), "[]");
    assert_eq!(eval("{{ '\\n'.splitlines() }}"), "['']");
}

#[test]
fn str_replace_and_join_enforce_repetition_limits() {
    assert_eq!(eval("{{ 'aaa'.replace('a', 'b') }}"), "bbb");
    assert_eq!(eval("{{ 'aaa'.replace('a', 'b', 2) }}"), "bba");
    assert_eq!(eval("{{ 'aaa'.replace('a', 'b', 0) }}"), "aaa");
    assert_eq!(eval("{{ 'ab'.replace('', '-') }}"), "-a-b-");
    assert_eq!(eval("{{ 'ab'.replace('', '-', 2) }}"), "-a-b");
    assert_eq!(eval("{{ ', '.join(['a', 'b', 'c']) }}"), "a, b, c");
    assert_eq!(eval("{{ '-'.join(('x', 'y')) }}"), "x-y");

    let err = eval_with(
        "{{ ','.join(['a', 1]) }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Type);

    let tight = Limits {
        max_repeated_bytes: 8,
        ..Limits::default()
    };
    let replace_err = eval_with(
        "{{ 'aaaa'.replace('a', 'xxxx') }}",
        &Map::new(),
        &tight,
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(replace_err.kind(), &ErrorKind::LimitExceeded);

    let join_err = eval_with(
        "{{ '---'.join(['aaa', 'bbb', 'ccc']) }}",
        &Map::new(),
        &tight,
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(join_err.kind(), &ErrorKind::LimitExceeded);
}

#[test]
fn str_case_search_and_predicates_match_python() {
    assert_eq!(eval("{{ 'Hello'.lower() }}"), "hello");
    assert_eq!(eval("{{ 'Hello'.upper() }}"), "HELLO");
    assert_eq!(eval("{{ 'hELLO'.capitalize() }}"), "Hello");
    assert_eq!(eval("{{ 'ßabc'.capitalize() }}"), "Ssabc");
    assert_eq!(eval("{{ 'ǆabc'.capitalize() }}"), "ǅabc");
    assert_eq!(
        eval("{{ \"they're bill's friends from the UK\".title() }}"),
        "They'Re Bill'S Friends From The Uk"
    );
    assert_eq!(eval("{{ '123abc DEF'.title() }}"), "123Abc Def");

    assert_eq!(eval("{{ 'héllo héllo'.find('é') }}"), "1");
    assert_eq!(eval("{{ 'héllo héllo'.rfind('é') }}"), "7");
    assert_eq!(eval("{{ 'abc'.find('', 3) }}"), "3");
    assert_eq!(eval("{{ 'abc'.find('', 4) }}"), "-1");
    assert_eq!(eval("{{ 'abc'.rfind('', 0, 2) }}"), "2");
    assert_eq!(eval("{{ 'banana'.count('an') }}"), "2");
    assert_eq!(eval("{{ 'abc'.count('') }}"), "4");
    assert_eq!(eval("{{ 'abc'.count('', 4) }}"), "0");

    assert_eq!(
        eval("{{ 'abc'.isalpha() }}|{{ 'a1'.isalpha() }}|{{ ''.isalpha() }}"),
        "True|False|False"
    );
    assert_eq!(
        eval("{{ '123'.isdigit() }}|{{ '²'.isdigit() }}|{{ '½'.isdigit() }}"),
        "True|True|False"
    );
    assert_eq!(
        eval("{{ 'a1'.isalnum() }}|{{ 'a!'.isalnum() }}"),
        "True|False"
    );
    assert_eq!(
        eval("{{ ' \\t\\n'.isspace() }}|{{ ''.isspace() }}"),
        "True|False"
    );
    assert_eq!(
        eval("{{ 'a1!'.islower() }}|{{ 'A1!'.islower() }}|{{ '1!'.islower() }}"),
        "True|False|False"
    );
    assert_eq!(
        eval("{{ 'A1!'.isupper() }}|{{ 'a1!'.isupper() }}|{{ '1!'.isupper() }}"),
        "True|False|False"
    );
}

#[test]
fn str_format_dispatches_through_host_hook() {
    struct NoopHost;
    impl Host for NoopHost {}

    struct FormatHost;

    impl Host for FormatHost {
        fn format_str(
            &self,
            format_str: &str,
            args: &[Value],
            _kwargs: &Map,
            _limits: &Limits,
        ) -> Result<Value, Error> {
            let mut out = format!("[custom] {format_str}");
            for arg in args {
                out = out.replacen("{}", &arg.to_string(), 1);
            }
            Ok(Value::str(out))
        }
    }

    let err = eval_with(
        "{{ 'hi {}'.format('world') }}",
        &Map::new(),
        &Limits::default(),
        &NoopHost,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);

    let default_ok = eval_with(
        "{{ 'hi {}'.format('world') }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap();
    assert_eq!(default_ok, "hi world");

    let ok = eval_with(
        "{{ 'hi {}'.format('world') }}",
        &Map::new(),
        &Limits::default(),
        &FormatHost,
    )
    .unwrap();
    assert_eq!(ok, "[custom] hi world");

    let bound_ok = eval_with(
        "{% set f = 'hi {}'.format %}{{ f('world') }}",
        &Map::new(),
        &Limits::default(),
        &FormatHost,
    )
    .unwrap();
    assert_eq!(bound_ok, "[custom] hi world");
}

#[test]
fn dict_methods_support_tuples_mutation_and_self_update() {
    assert_eq!(eval("{{ {'a': 1}.get('a') }}"), "1");
    assert_eq!(eval("{{ {'a': 1}.get('b') }}"), "None");
    assert_eq!(eval("{{ {'a': 1}.get('b', 42) }}"), "42");
    assert_eq!(eval("{{ {'a': 1, 'b': 2}.keys() }}"), "['a', 'b']");
    assert_eq!(eval("{{ {'a': 1, 'b': 2}.values() }}"), "[1, 2]");
    assert_eq!(
        eval("{{ {'a': 1, 'b': 2}.items() }}"),
        "[('a', 1), ('b', 2)]"
    );

    let tmpl = "{% set d = {'a': 1} %}\
        {% set c = d.copy() %}\
        {% set _ = d.update({'b': 2}, c=3) %}\
        {% set _ = d.update([('d', 4)]) %}\
        {% set _ = d.update(d) %}\
        {% set p = d.pop('b') %}\
        {% set pm = d.pop('missing', 99) %}\
        {% set sd1 = d.setdefault('a', 99) %}\
        {% set sd2 = d.setdefault('e', 5) %}\
        {{ c }}|{{ p }}|{{ pm }}|{{ sd1 }}|{{ sd2 }}|{{ d }}";
    assert_eq!(
        eval(tmpl),
        "{'a': 1}|2|99|1|5|{'a': 1, 'c': 3, 'd': 4, 'e': 5}"
    );

    let err = eval_with(
        "{{ {'a': 1}.pop('missing') }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Key);
}

#[test]
fn list_methods_support_in_place_mutation_and_stable_sort() {
    let tmpl = "{% set xs = [3, 1, 2] %}\
        {% set cp = xs.copy() %}\
        {% set _ = xs.append(4) %}\
        {% set _ = xs.extend((5, 6)) %}\
        {% set _ = xs.extend(xs) %}\
        {% set popped = xs.pop() %}\
        {% set popped0 = xs.pop(0) %}\
        {% set _ = xs.insert(-10, 0) %}\
        {% set _ = xs.insert(100, 9) %}\
        {{ cp }}|{{ popped }}|{{ popped0 }}|{{ xs.count(3) }}|{{ xs.index(2) }}|{{ xs.index(2, 3) }}";
    assert_eq!(eval(tmpl), "[3, 1, 2]|6|3|1|2|8");

    let rev_sort = "{% set xs = [3, 1, 2] %}\
        {% set _ = xs.reverse() %}\
        {% set rev = xs.copy() %}\
        {% set _ = xs.sort() %}\
        {% set asc = xs.copy() %}\
        {% set _ = xs.sort(reverse=true) %}\
        {{ rev }}|{{ asc }}|{{ xs }}";
    assert_eq!(eval(rev_sort), "[2, 1, 3]|[1, 2, 3]|[3, 2, 1]");

    let pop_empty = eval_with(
        "{{ [].pop() }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(pop_empty.kind(), &ErrorKind::Index);

    let missing_idx = eval_with(
        "{{ [1, 2].index(9) }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(missing_idx.kind(), &ErrorKind::InvalidOperation);

    let none_start = eval_with(
        "{{ [1, 2, 3].index(2, none) }}",
        &Map::new(),
        &Limits::default(),
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(none_start.kind(), &ErrorKind::Type);

    let shared = SharedList::new(vec![Value::Int(1), Value::str("a")]);
    let mut ctx = Map::new();
    ctx.insert_str("xs", Value::List(shared.clone()));
    let bad_sort =
        eval_with("{{ xs.sort() }}", &ctx, &Limits::default(), &DefaultHost).unwrap_err();
    assert_eq!(bad_sort.kind(), &ErrorKind::Type);
    assert_eq!(shared.snapshot(), vec![Value::Int(1), Value::str("a")]);

    let tight = Limits {
        max_repeated_bytes: std::mem::size_of::<Value>() * 4,
        ..Limits::default()
    };
    let extend_err = eval_with(
        "{% set xs = [1, 2, 3] %}{{ xs.extend(xs) }}",
        &Map::new(),
        &tight,
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(extend_err.kind(), &ErrorKind::LimitExceeded);

    let update_err = eval_with(
        "{% set d = {'a': 1, 'b': 2} %}{{ d.update({'c': 3}) }}",
        &Map::new(),
        &tight,
        &DefaultHost,
    )
    .unwrap_err();
    assert_eq!(update_err.kind(), &ErrorKind::LimitExceeded);
}

#[test]
fn dict_attribute_item_and_method_lookup_match_jinja2_resolution() {
    assert_eq!(eval("{{ {'a': 1}.a }}"), "1");
    assert_eq!(eval("{{ {'items': 'val'}['items'] }}"), "val");
    assert_eq!(eval("{{ {'items': 'val'}.items() }}"), "[('items', 'val')]");
    assert_eq!(eval("{{ {'keys': 1}.keys() }}"), "['keys']");
    assert_eq!(eval("{{ {'get': 1}.get('get') }}"), "1");
    assert_eq!(eval("{{ {'a': 1}['get'] }}"), "");

    // Bound method accessed via GetAttr can be stored and invoked later.
    assert_eq!(eval("{% set f = 'abc'.upper %}{{ f() }}"), "ABC");
    assert_eq!(
        eval("{% set d = {'items': 'val'} %}{% set f = d.items %}{{ f() }}"),
        "[('items', 'val')]"
    );

    // Non-method callable stored in a dict is still callable via attribute call,
    // while a key shadowing a built-in dict method is accessed via subscript.
    let mut d = Map::new();
    let fn_val = Value::Callable(Callable::native("custom", |_, _| Ok(Value::str("CALLED"))));
    d.insert_str("fn", fn_val.clone());
    d.insert_str("get", fn_val);
    let mut ctx = Map::new();
    ctx.insert_str("d", Value::map(d));
    assert_eq!(
        eval_with(
            "{{ d.fn() }}|{{ d['get']() }}|{{ d.get('fn')() }}",
            &ctx,
            &Limits::default(),
            &DefaultHost,
        )
        .unwrap(),
        "CALLED|CALLED|CALLED"
    );
}
