//! 840-row Python Jinja2 3.1.6 parity suite.
//!
//! Every row of `fixtures/jinja2_text.json` is a template, the variables it is
//! rendered with, and what Python Jinja2 3.1.6 printed (or that it raised).
//! Whole-template renders (such as Qwen3.5) are also verified byte-for-byte
//! against Python Jinja2 3.1.6.

#[cfg(not(feature = "serde"))]
use jnjr::Map;
use jnjr::{
    Context,
    Environment,
    ErrorKind,
    Value,
};
use serde_json::Value as JsonValue;

const FIXTURE: &str = include_str!("fixtures/jinja2_text.json");
const VARS_PREFIX: &str = "{% set v = tools %}";

/// Rows where `jnjr` intentionally rejects an adversarial input for safety
/// (matching `Limits::default()`), whereas unbounded Python Jinja2 accepts it.
const INTENTIONAL_SAFETY_LIMITS: &[(&str, ErrorKind)] = &[
    // Value nested 200 levels deep exceeds `Limits::default().max_nesting_depth` (128).
    (
        "{% set ns = namespace(x=[]) %}{% for i in range(200) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x | string | length }}",
        ErrorKind::MaxDepthExceeded,
    ),
    // 100,000,001-byte string repetition exceeds `Limits::default().max_repeated_bytes` (100,000,000).
    ("{{ ('x' * 100000001) | length }}", ErrorKind::LimitExceeded),
];

fn json_to_value(value: &JsonValue) -> Value {
    #[cfg(feature = "serde")]
    {
        jnjr::to_value(value).expect("serde_json::Value converts cleanly")
    }
    #[cfg(not(feature = "serde"))]
    {
        match value {
            JsonValue::Null => Value::None,
            JsonValue::Bool(b) => Value::Bool(*b),
            JsonValue::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::Int(i128::from(i))
                } else if let Some(u) = n.as_u64() {
                    Value::Int(i128::from(u))
                } else {
                    Value::Float(n.as_f64().expect("finite JSON float"))
                }
            }
            JsonValue::String(s) => Value::from(s.as_str()),
            JsonValue::Array(items) => Value::list(items.iter().map(json_to_value).collect()),
            JsonValue::Object(entries) => {
                let mut map = Map::new();
                for (k, v) in entries {
                    map.insert_str(k.as_str(), json_to_value(v));
                }
                Value::map(map)
            }
        }
    }
}

struct ChatInputs<'a> {
    messages: &'a JsonValue,
    tools: &'a JsonValue,
    bos_token: &'a str,
    eos_token: &'a str,
    add_generation_prompt: bool,
    enable_thinking: bool,
}

fn render_chat(
    env: &Environment,
    source: &str,
    inputs: &ChatInputs<'_>,
) -> Result<String, jnjr::Error> {
    let ctx = Context::new()
        .with("messages", json_to_value(inputs.messages))
        .with("tools", json_to_value(inputs.tools))
        .with("bos_token", inputs.bos_token)
        .with("eos_token", inputs.eos_token)
        .with("add_generation_prompt", inputs.add_generation_prompt)
        .with("enable_thinking", inputs.enable_thinking);
    env.render_str(source, &ctx)
}

#[test]
fn whole_templates_match_python_jinja2_byte_for_byte() {
    let doc: JsonValue = serde_json::from_str(FIXTURE).expect("fixture parses");
    let renders = doc["renders"].as_array().expect("renders array");
    assert!(!renders.is_empty());

    let env = Environment::chat_template();
    for case in renders {
        let name = case["template"].as_str().expect("template name");
        let source = match name {
            "qwen35_chat_template.jinja" => include_str!("fixtures/qwen35_chat_template.jinja"),
            other => panic!("unexpected template fixture: {other}"),
        };
        let got = render_chat(
            &env,
            source,
            &ChatInputs {
                messages: &case["messages"],
                tools: &case["tools"],
                bos_token: "<s>",
                eos_token: "</s>",
                add_generation_prompt: true,
                enable_thinking: true,
            },
        )
        .expect("whole template renders");
        let want = case["python"].as_str().expect("python expected output");
        assert_eq!(got, want, "template mismatch for {name}");
    }
}

#[test]
fn all_840_python_jinja2_rows_match_with_zero_unintended_gaps() {
    let doc: JsonValue = serde_json::from_str(FIXTURE).expect("fixture parses");
    let vars = &doc["vars"];
    let rows = doc["rows"].as_array().expect("rows array");
    assert_eq!(rows.len(), 840, "expected full 840-row Jinja2 3.1.6 oracle");

    let env = Environment::chat_template();
    let empty_messages = JsonValue::Array(Vec::new());
    let mut wrong = Vec::new();
    let mut safety_limits_seen = 0usize;

    let row_inputs = ChatInputs {
        messages: &empty_messages,
        tools: vars,
        bos_token: "",
        eos_token: "",
        add_generation_prompt: false,
        enable_thinking: true,
    };

    for (idx, row) in rows.iter().enumerate() {
        let template = row["template"].as_str().expect("template string");
        let expr = template.strip_prefix(VARS_PREFIX).unwrap_or(template);
        let result = render_chat(&env, template, &row_inputs);
        let got = result.as_ref().ok().map(String::as_str);
        let want = row
            .get("python")
            .map(|p| p.as_str().expect("python string"));

        if let Some((_, expected_kind)) = INTENTIONAL_SAFETY_LIMITS
            .iter()
            .find(|(limit_expr, _)| *limit_expr == expr)
        {
            safety_limits_seen += 1;
            match result {
                Ok(output) => {
                    wrong.push(format!(
                        "[row {idx}] {expr}\n  expected intentional safety limit {expected_kind:?}, got Ok({output:?})"
                    ));
                }
                Err(err) if err.kind() != expected_kind => {
                    wrong.push(format!(
                        "[row {idx}] {expr}\n  expected intentional safety limit {expected_kind:?}, got {:?} ({err})",
                        err.kind()
                    ));
                }
                Err(_) => {}
            }
            continue;
        }

        if got != want {
            let err_detail = result
                .as_ref()
                .err()
                .map(|e| format!(" ({e})"))
                .unwrap_or_default();
            wrong.push(format!(
                "[row {idx}] {expr}\n  got  {got:?}{err_detail}\n  want {want:?}"
            ));
        }
    }

    assert_eq!(
        safety_limits_seen,
        INTENTIONAL_SAFETY_LIMITS.len(),
        "every intentional safety limit entry must match a fixture row"
    );
    assert!(
        wrong.is_empty(),
        "{} / {} parity mismatches:\n{}",
        wrong.len(),
        rows.len(),
        wrong.join("\n")
    );
}
