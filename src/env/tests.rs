use std::sync::Arc;
use std::thread;

use super::*;
use crate::error::ErrorKind;

#[test]
fn default_environment_uses_standard_jinja2_settings() {
    let env = Environment::new();
    assert!(!env.whitespace().trim_blocks);
    assert!(!env.whitespace().lstrip_blocks);
    assert!(!env.whitespace().keep_trailing_newline);
    assert!(!env.generation_tag());
    assert_eq!(env.limits(), Limits::default());

    let rendered = env
        .render_str("  {% if true %}\nhi\n  {% endif %}\n", &Context::new())
        .unwrap();
    assert_eq!(rendered, "  \nhi\n  ");
}

#[test]
fn chat_template_preset_enables_whitespace_trimming_and_generation_tag() {
    let env = Environment::chat_template();
    assert!(env.whitespace().trim_blocks);
    assert!(env.whitespace().lstrip_blocks);
    assert!(!env.whitespace().keep_trailing_newline);
    assert!(env.generation_tag());

    let tmpl = env
        .compile("  {% if true %}\n{% generation %}hello{% endgeneration %}\n  {% endif %}\n")
        .unwrap();
    let out = tmpl.render_with_spans(&Context::new()).unwrap();
    assert_eq!(out.text, "hello");
    assert_eq!(out.generation_spans, vec![0..5]);
}

#[test]
fn generation_tag_is_rejected_when_disabled() {
    let env = Environment::new();
    let err = env
        .compile("{% generation %}hi{% endgeneration %}")
        .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert!(err.message().contains("generation"));

    let err_end = env.compile("{% endgeneration %}").unwrap_err();
    assert_eq!(err_end.kind(), &ErrorKind::Syntax);

    // `generation` remains usable as a normal variable name when the tag is disabled.
    let ctx = Context::new().with("generation", "v1");
    assert_eq!(env.render_str("{{ generation }}", &ctx).unwrap(), "v1");
    assert_eq!(
        env.render_str("{% set generation = 'v2' %}{{ generation }}", &ctx)
            .unwrap(),
        "v2"
    );
}

#[test]
fn precedence_and_override_rules_hold_across_context_env_and_builtins() {
    let mut env = Environment::new();
    env.add_global("shared", "from_env")
        .add_function("clock", |_args, _kwargs| Ok(Value::str("env_clock")))
        // Override built-in global `range`.
        .add_function("range", |_args, _kwargs| Ok(Value::str("custom_range")))
        // Override built-in test `even`.
        .add_test("even", |val, _args, _kwargs, _limits| {
            Ok(val.as_int() == Some(7))
        });

    let tmpl = env
        .compile("{{ shared }}|{{ clock() }}|{{ range(3) }}|{{ 7 is even }}|{{ 2 is even }}")
        .unwrap();

    // Without context overrides, env globals/functions/tests win over built-ins.
    assert_eq!(
        tmpl.render(&Context::new()).unwrap(),
        "from_env|env_clock|custom_range|True|False"
    );

    // Per-render Context key and function override Environment globals/functions.
    let ctx = Context::new()
        .with("shared", "from_ctx")
        .with_fn("clock", |_args, _kwargs| Ok(Value::str("ctx_clock")));
    assert_eq!(
        tmpl.render(&ctx).unwrap(),
        "from_ctx|ctx_clock|custom_range|True|False"
    );
}

#[test]
fn environment_mutators_configure_whitespace_limits_and_generation_tag() {
    let mut env = Environment::new();
    let limits = Limits {
        max_fuel: 50,
        ..Limits::default()
    };
    env.set_trim_blocks(true)
        .set_lstrip_blocks(true)
        .set_keep_trailing_newline(true)
        .set_generation_tag(true)
        .set_limits(limits);

    assert!(env.whitespace().trim_blocks);
    assert!(env.whitespace().lstrip_blocks);
    assert!(env.whitespace().keep_trailing_newline);
    assert!(env.generation_tag());
    assert_eq!(env.limits().max_fuel, 50);

    let tmpl = env
        .compile_named("chat", "{% generation %}ok{% endgeneration %}!\n")
        .unwrap();
    assert_eq!(tmpl.name(), "chat");
    assert_eq!(tmpl.render(&Context::new()).unwrap(), "ok!\n");

    let loop_tmpl = env
        .compile("{% for i in range(100) %}{{ i }}{% endfor %}")
        .unwrap();
    assert_eq!(
        loop_tmpl.render(&Context::new()).unwrap_err().kind(),
        &ErrorKind::OutOfFuel
    );

    let generous = Limits::default();
    assert_eq!(
        loop_tmpl
            .render_with_limits(&Context::new(), generous)
            .unwrap()
            .len(),
        190
    );
}

#[test]
fn custom_globals_functions_filters_and_tests_extend_and_override_builtins() {
    let mut env = Environment::new();
    env.add_global("greeting", "hello")
        .add_function("double", |args, _kwargs| {
            let n = args.first().and_then(Value::as_int).unwrap_or(0);
            Ok(Value::Int(n * 2))
        })
        .add_filter("shout", |val, _args, _kwargs, _limits| {
            Ok(Value::str(format!("{}!", val.as_str().unwrap_or(""))))
        })
        .add_test("magic", |val, _args, _kwargs, _limits| {
            Ok(val.as_int() == Some(42))
        });

    let tmpl = env
        .compile(
            "{{ greeting | shout }} {{ double(21) }} \
             {{ 42 is magic }} {{ 'shout' is filter }} {{ 'magic' is test }} \
             {{ ['a', 'b'] | map('shout') | list }} \
             {{ [1, 42, 3] | select('magic') | list }}",
        )
        .unwrap();
    let rendered = tmpl.render(&Context::new()).unwrap();
    assert_eq!(rendered, "hello! 42 True True True ['a!', 'b!'] [42]");

    // Custom filter overrides built-in filter of the same name.
    env.add_filter("upper", |_val, _args, _kwargs, _limits| {
        Ok(Value::str("OVERRIDDEN"))
    });
    assert_eq!(
        env.render_str("{{ 'abc' | upper }}", &Context::new())
            .unwrap(),
        "OVERRIDDEN"
    );
}

#[test]
fn compiled_template_snapshots_environment_and_renders_concurrently_with_per_render_fns() {
    let mut env = Environment::chat_template();
    env.add_global("env_tag", "v1");
    let tmpl = Arc::new(
        env.compile("{{ env_tag }}|{{ strftime_now('%Y-%m-%d') }}|{{ user }}")
            .unwrap(),
    );

    // Mutating the environment afterwards does not affect already-compiled templates.
    env.add_global("env_tag", "v2");

    let handles: Vec<_> = (0..4)
        .map(|i| {
            let tmpl = Arc::clone(&tmpl);
            thread::spawn(move || {
                let date = format!("2026-01-0{}", i + 1);
                let ctx = Context::new().with("user", format!("u{i}")).with_fn(
                    "strftime_now",
                    move |args, _kwargs| {
                        let fmt = args.first().and_then(Value::as_str).unwrap_or("");
                        assert_eq!(fmt, "%Y-%m-%d");
                        Ok(Value::str(date.as_str()))
                    },
                );
                tmpl.render(&ctx).unwrap()
            })
        })
        .collect();

    let results: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(
        results,
        vec![
            "v1|2026-01-01|u0",
            "v1|2026-01-02|u1",
            "v1|2026-01-03|u2",
            "v1|2026-01-04|u3",
        ]
    );
}

#[test]
fn context_conversions_and_raise_exception_work() {
    let mut ctx = Context::new();
    assert!(ctx.is_empty());
    ctx.insert("a", 1_i64).insert("b", "two");
    assert_eq!(ctx.len(), 2);
    assert_eq!(ctx.get("a"), Some(&Value::Int(1)));

    let map: Map = ctx.clone().into();
    let roundtrip = Context::from(map);
    assert_eq!(roundtrip.get("b"), Some(&Value::str("two")));
    let as_val: Value = roundtrip.into();
    assert!(as_val.as_map().is_some());

    let env = Environment::chat_template();
    let err = env
        .render_str("{{ raise_exception('bad roles') }}", &Context::new())
        .unwrap_err();
    assert_eq!(err.raised_message(), Some("bad roles"));
}

#[cfg(feature = "serde")]
#[test]
fn context_serde_helpers_serialize_structs_and_reject_non_mappings() {
    use serde::ser::{
        Serialize,
        SerializeStruct,
        Serializer,
    };

    struct Payload {
        role: &'static str,
        count: i32,
    }

    impl Serialize for Payload {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut st = serializer.serialize_struct("Payload", 2)?;
            st.serialize_field("role", self.role)?;
            st.serialize_field("count", &self.count)?;
            st.end()
        }
    }

    let payload = Payload {
        role: "user",
        count: 3,
    };
    let ctx = Context::from_serialize(&payload).unwrap();
    let env = Environment::new();
    assert_eq!(
        env.render_str("{{ role }}:{{ count }}", &ctx).unwrap(),
        "user:3"
    );

    let ctx2 = Context::new().with_serialize("msg", &payload).unwrap();
    assert_eq!(
        env.render_str("{{ msg.role }}={{ msg.count }}", &ctx2)
            .unwrap(),
        "user=3"
    );

    let err = Context::from_serialize(&vec![1_i32, 2]).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Type);
}
