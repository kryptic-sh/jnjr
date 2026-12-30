//! Real Hugging Face LLM chat template integration tests.
//!
//! Covers Qwen3, Qwen3.5, Llama-3.x, SmolLM3, LFM3, ERNIE 4.5, GPT-OSS
//! (Harmony), and Gemma 4 multi-turn tool-calling, reasoning/thinking blocks,
//! `{% generation %}` byte spans, and per-render `strftime_now` hooks.

#[cfg(not(feature = "serde"))]
use jnjr::Map;
use jnjr::{
    Context,
    Environment,
    Value,
};
use serde_json::{
    Value as JsonValue,
    json,
};

const QWEN3_TEMPLATE: &str = include_str!("fixtures/qwen3_chat_template.jinja");
const QWEN35_TEMPLATE: &str = include_str!("fixtures/qwen35_chat_template.jinja");
const LLAMA3_TEMPLATE: &str = include_str!("fixtures/llama3_chat_template.jinja");
const SMOLLM3_TEMPLATE: &str = include_str!("fixtures/smollm3_chat_template.jinja");
const LFM3_TEMPLATE: &str = include_str!("fixtures/lfm3_chat_template.jinja");
const ERNIE4_5_TEMPLATE: &str = include_str!("fixtures/ernie4_5_chat_template.jinja");
const GPT_OSS_TEMPLATE: &str = include_str!("fixtures/gpt_oss_chat_template.jinja");
const GPT_OSS_PROMPTS: &str = include_str!("fixtures/gpt_oss_prompts.json");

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

fn weather_tools() -> JsonValue {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] }
                },
                "required": ["city"]
            }
        }
    }])
}

fn chat_ctx(
    messages: &JsonValue,
    tools: &JsonValue,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> Context {
    Context::new()
        .with("messages", json_to_value(messages))
        .with("tools", json_to_value(tools))
        .with("bos_token", bos_token)
        .with("eos_token", eos_token)
        .with("add_generation_prompt", add_generation_prompt)
        .with("enable_thinking", enable_thinking)
}

#[test]
fn qwen3_renders_multi_turn_tools_and_thinking() {
    let env = Environment::chat_template();
    let template = env
        .compile_named("qwen3", QWEN3_TEMPLATE)
        .expect("qwen3 compiles");

    let messages = json!([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should call get_weather for Paris.",
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": {"city": "Paris", "unit": "celsius"}
                }
            }]
        },
        {"role": "tool", "content": "{\"temp\": 22, \"sky\": \"sunny\"}"}
    ]);

    let tools = weather_tools();
    let thinking_on = template
        .render(&chat_ctx(&messages, &tools, "", "<|im_end|>", true, true))
        .expect("qwen3 renders with thinking on");
    assert!(thinking_on.contains("<tools>"), "{thinking_on}");
    assert!(
        thinking_on.contains("\"name\": \"get_weather\""),
        "{thinking_on}"
    );
    assert!(
        thinking_on.contains("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"unit\": \"celsius\"}}\n</tool_call>"),
        "{thinking_on}"
    );
    assert!(
        thinking_on
            .contains("<tool_response>\n{\"temp\": 22, \"sky\": \"sunny\"}\n</tool_response>"),
        "{thinking_on}"
    );
    assert!(
        thinking_on.ends_with("<|im_start|>assistant\n"),
        "{thinking_on}"
    );

    let thinking_off = template
        .render(&chat_ctx(&messages, &tools, "", "<|im_end|>", true, false))
        .expect("qwen3 renders with thinking off");
    assert!(
        thinking_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "{thinking_off}"
    );
}

#[test]
fn qwen35_renders_multi_turn_xml_tool_calls_and_thinking() {
    let env = Environment::chat_template();
    let template = env
        .compile_named("qwen35", QWEN35_TEMPLATE)
        .expect("qwen35 compiles");

    let messages = json!([
        {"role": "user", "content": "Check Paris weather with metric=true"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Calling get_weather now.",
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": {
                        "city": "Paris",
                        "metric": true,
                        "precision": 1e16,
                        "extra": null
                    }
                }
            }]
        },
        {"role": "tool", "content": "22C sunny"}
    ]);

    let out = template
        .render(&chat_ctx(
            &messages,
            &weather_tools(),
            "<s>",
            "</s>",
            true,
            true,
        ))
        .expect("qwen35 renders");

    assert!(out.contains("<function=get_weather>"), "{out}");
    assert!(
        out.contains("<parameter=city>\nParis\n</parameter>"),
        "{out}"
    );
    assert!(
        out.contains("<parameter=metric>\nTrue\n</parameter>"),
        "{out}"
    );
    assert!(
        out.contains("<parameter=precision>\n1e+16\n</parameter>"),
        "{out}"
    );
    assert!(
        out.contains("<parameter=extra>\nNone\n</parameter>"),
        "{out}"
    );
    assert!(
        out.contains("<tool_response>\n22C sunny\n</tool_response>"),
        "{out}"
    );
    assert!(out.ends_with("<|im_start|>assistant\n<think>\n"), "{out}");
}

#[test]
fn llama3_renders_tools_roundtrip_and_per_render_strftime_now() {
    let env = Environment::chat_template();
    let template = env
        .compile_named("llama3", LLAMA3_TEMPLATE)
        .expect("llama3 compiles");

    let msgs = json!([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "type": "function",
                "function": { "name": "get_weather", "arguments": { "city": "Paris" } }
            }]
        },
        {"role": "tool", "content": "sunny, 24C"}
    ]);

    let ctx_first = chat_ctx(
        &msgs,
        &weather_tools(),
        "<|begin_of_text|>",
        "<|eot_id|>",
        true,
        true,
    )
    .with_fn("strftime_now", |args, _kwargs| {
        assert_eq!(args.len(), 1);
        assert_eq!(args[0].as_str(), Some("%d %b %Y"));
        Ok(Value::from("05 Jul 2024"))
    });
    let out_first = template.render(&ctx_first).expect("llama3 renders");
    assert!(out_first.starts_with("<|begin_of_text|>"), "{out_first}");
    assert!(
        out_first.contains("Today Date: 05 Jul 2024\n"),
        "{out_first}"
    );
    assert!(out_first.contains("Environment: ipython"), "{out_first}");
    assert!(out_first.contains("\n    \"function\": {"), "{out_first}");
    assert!(
        out_first.contains("{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}"),
        "{out_first}"
    );
    assert!(
        out_first.contains("<|start_header_id|>ipython<|end_header_id|>"),
        "{out_first}"
    );
    assert!(out_first.contains("sunny, 24C"), "{out_first}");
    assert!(
        out_first.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"),
        "{out_first}"
    );

    // Same compiled Template rendered with a different per-render clock closure.
    let ctx_second = chat_ctx(
        &json!([{"role": "user", "content": "Hi"}]),
        &JsonValue::Null,
        "<|begin_of_text|>",
        "<|eot_id|>",
        true,
        true,
    )
    .with_fn("strftime_now", |_args, _kwargs| {
        Ok(Value::from("14 Nov 2023"))
    });
    let out_second = template.render(&ctx_second).expect("second render");
    assert!(
        out_second.contains("Today Date: 14 Nov 2023\n"),
        "{out_second}"
    );
    assert!(!out_second.contains("05 Jul 2024"), "{out_second}");
}

#[test]
fn smollm3_renders_with_trimmed_comment_lines_and_no_think() {
    let env = Environment::chat_template();
    let msgs = json!([
        {
            "role": "system",
            "content": "You are a helpful AI assistant named SmolLM, trained by Hugging Face.                  /system_override /no_think",
        },
        {"role": "user", "content": "The capital of France is"}
    ]);
    let ctx = chat_ctx(&msgs, &JsonValue::Null, "", "<|im_end|>", true, true);
    let out = env
        .render_str(SMOLLM3_TEMPLATE, &ctx)
        .expect("smollm3 renders");
    assert_eq!(
        out,
        "<|im_start|>system\n\
         You are a helpful AI assistant named SmolLM, trained by Hugging Face.<|im_end|>\n\
         <|im_start|>user\n\
         The capital of France is<|im_end|>\n\
         <|im_start|>assistant\n\
         <think>\n\n</think>\n"
    );
}

#[test]
fn lfm3_renders_exact_output_and_generation_spans() {
    let env = Environment::chat_template();
    let template = env
        .compile_named("lfm3", LFM3_TEMPLATE)
        .expect("lfm3 compiles");
    let msgs = json!([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi, who are you?"},
        {"role": "assistant", "content": "I am LFM."},
        {"role": "user", "content": "北京在哪里？"}
    ]);
    let conversation = "<|startoftext|><|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
                        <|im_start|>user\nHi, who are you?<|im_end|>\n\
                        <|im_start|>assistant\n<think></think>I am LFM.<|im_end|>\n\
                        <|im_start|>user\n北京在哪里？<|im_end|>\n\
                        <|im_start|>assistant\n";

    for (thinking, tail) in [(true, "<think>"), (false, "<think></think>")] {
        let ctx = chat_ctx(
            &msgs,
            &JsonValue::Null,
            "<|startoftext|>",
            "<|im_end|>",
            true,
            thinking,
        );
        let out = template.render_with_spans(&ctx).expect("lfm3 renders");
        assert_eq!(
            out.text,
            format!("{conversation}{tail}"),
            "thinking={thinking}"
        );
        assert!(
            !out.generation_spans.is_empty(),
            "LFM3 template wraps assistant output in {{% generation %}}"
        );
        let generated_slices: Vec<&str> = out
            .generation_spans
            .iter()
            .map(|r| &out.text[r.clone()])
            .collect();
        assert!(
            generated_slices.iter().any(|s| s.contains("I am LFM.")),
            "expected assistant turn inside generation span: {generated_slices:?}"
        );
    }
}

#[test]
fn ernie4_5_renders_exact_cjk_multi_turn_reference() {
    let env = Environment::chat_template();
    let msgs = json!([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi, who are you?"},
        {"role": "assistant", "content": "I am ERNIE."},
        {"role": "user", "content": "北京在哪里？"}
    ]);
    let ctx = chat_ctx(&msgs, &JsonValue::Null, "<s>", "</s>", true, true);
    let out = env
        .render_str(ERNIE4_5_TEMPLATE, &ctx)
        .expect("ernie4.5 renders");
    assert_eq!(
        out,
        "<|begin_of_sentence|>You are a helpful assistant.\n\
         User: Hi, who are you?\n\
         Assistant: I am ERNIE.<|end_of_sentence|>\
         User: 北京在哪里？\n\
         Assistant: "
    );
}

fn adapt_harmony_inputs(messages: &JsonValue, tools: &JsonValue) -> (JsonValue, JsonValue) {
    let mut adapted_messages = messages.clone();
    if let Some(arr) = adapted_messages.as_array_mut() {
        for msg in arr {
            if let Some(obj) = msg.as_object_mut() {
                if let Some(calls) = obj.get_mut("tool_calls").and_then(JsonValue::as_array_mut) {
                    for call in calls {
                        if let Some(args_str) = call["function"]["arguments"].as_str() {
                            call["function"]["arguments"] =
                                serde_json::from_str(args_str).expect("valid JSON tool arguments");
                        }
                    }
                }
                if let Some(reasoning) = obj.remove("reasoning_content") {
                    if reasoning.as_str().is_some_and(|s| !s.is_empty()) {
                        obj.insert("thinking".to_owned(), reasoning);
                        if obj.contains_key("tool_calls") {
                            obj.remove("content");
                        }
                    }
                }
            }
        }
    }

    let mut adapted_tools = tools.clone();
    if let Some(arr) = adapted_tools.as_array_mut() {
        for tool in arr {
            if let Some(func) = tool.get_mut("function").and_then(JsonValue::as_object_mut) {
                func.entry("description")
                    .or_insert_with(|| JsonValue::String(String::new()));
            }
        }
    }

    (adapted_messages, adapted_tools)
}

#[test]
fn gpt_oss_harmony_prompts_match_reference_fixture_byte_for_byte() {
    let cases: Vec<JsonValue> =
        serde_json::from_str(GPT_OSS_PROMPTS).expect("gpt_oss_prompts.json parses");
    assert!(!cases.is_empty());

    let env = Environment::chat_template();
    let template = env
        .compile_named("gpt_oss", GPT_OSS_TEMPLATE)
        .expect("gpt_oss compiles");

    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        let (messages, tools) = adapt_harmony_inputs(&case["messages"], &case["tools"]);
        let mut ctx = Context::new()
            .with("messages", json_to_value(&messages))
            .with("tools", json_to_value(&tools))
            .with("add_generation_prompt", true)
            .with_fn("strftime_now", |_args, _kwargs| {
                Ok(Value::from("2026-01-02"))
            });
        if let Some(effort) = case["effort"].as_str() {
            ctx.insert("reasoning_effort", effort);
        }
        let got = template
            .render(&ctx)
            .unwrap_or_else(|e| panic!("gpt_oss case '{name}' failed: {e}"));
        let want = case["prompt"].as_str().expect("expected prompt");
        assert_eq!(got, want, "gpt_oss mismatch on case '{name}'");
    }
}

#[test]
fn gemma4_renders_pipe_marker_tools_channels_and_generation_spans() {
    // Exercises Gemma 4's signature chat-template idioms:
    // - recursive macro formatting values with `<|"|>` string delimiters
    // - Python `str()` + `| upper` on list types (`["string", "null"]` -> `['STRING', 'NULL']`)
    // - `<|channel>thought...<channel|>` reasoning blocks
    // - `<|tool_call>call:NAME{...}<tool_call|>` and `<|tool_response>` turns
    // - native `{% generation %}...{% endgeneration %}` spans
    const GEMMA4_TEMPLATE: &str = r#"{{- bos_token -}}
{%- macro format_arg(v) -%}
    {%- if v is string -%}
        {{- '<|"|>' ~ v ~ '<|"|>' -}}
    {%- elif v is mapping -%}
        {{- '{' -}}
        {%- for k, val in v | dictsort -%}
            {{- k ~ ':' ~ format_arg(val) -}}
            {%- if not loop.last -%},{%- endif -%}
        {%- endfor -%}
        {{- '}' -}}
    {%- elif v is iterable -%}
        {{- '[' -}}
        {%- for item in v -%}
            {{- format_arg(item) -}}
            {%- if not loop.last -%},{%- endif -%}
        {%- endfor -%}
        {{- ']' -}}
    {%- elif v is boolean -%}
        {{- 'true' if v else 'false' -}}
    {%- elif v is none -%}
        {{- 'null' -}}
    {%- else -%}
        {{- v -}}
    {%- endif -%}
{%- endmacro -%}
{%- if tools -%}
    {{- '<|turn>system\n' -}}
    {%- for tool in tools -%}
        {{- '<|tool_decl>' ~ tool.function.name ~ '{' -}}
        {%- for pname, pspec in tool.function.parameters.properties | dictsort -%}
            {{- pname ~ ':' ~ (pspec.type | upper) -}}
            {%- if not loop.last -%},{%- endif -%}
        {%- endfor -%}
        {{- '}<tool_decl|>' -}}
    {%- endfor -%}
    {{- '<turn|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        {{- '<|turn>user\n' ~ message.content ~ '<turn|>\n' -}}
    {%- elif message.role == 'assistant' -%}
        {{- '<|turn>model\n' -}}
        {%- generation -%}
            {%- if message.reasoning_content is defined and message.reasoning_content -%}
                {{- '<|channel>thought\n' ~ message.reasoning_content ~ '<channel|>' -}}
            {%- endif -%}
            {%- if message.tool_calls is defined and message.tool_calls -%}
                {%- for tc in message.tool_calls -%}
                    {{- '<|tool_call>call:' ~ tc.function.name ~ format_arg(tc.function.arguments) ~ '<tool_call|>' -}}
                {%- endfor -%}
            {%- endif -%}
            {{- message.content -}}
        {%- endgeneration -%}
        {{- '<turn|>\n' -}}
    {%- elif message.role == 'tool' -%}
        {{- '<|turn>user\n<|tool_response>' ~ message.content ~ '<tool_response|><turn|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|turn>model\n' -}}
    {%- if enable_thinking -%}
        {{- '<|channel>thought\n' -}}
    {%- endif -%}
{%- endif -%}"#;

    let env = Environment::chat_template();
    let template = env
        .compile_named("gemma4", GEMMA4_TEMPLATE)
        .expect("gemma4 compiles");

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": ["string", "null"]},
                    "limit": {"type": "integer"}
                }
            }
        }
    }]);
    let messages = json!([
        {"role": "user", "content": "Find Rust docs"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Need to call lookup.",
            "tool_calls": [{
                "function": {
                    "name": "lookup",
                    "arguments": {"query": "Rust", "limit": 3}
                }
            }]
        },
        {"role": "tool", "content": "doc.rust-lang.org"}
    ]);

    let out = template
        .render_with_spans(&chat_ctx(&messages, &tools, "<bos>", "<eos>", true, true))
        .expect("gemma4 renders");

    let expected = "<bos><|turn>system\n\
        <|tool_decl>lookup{limit:INTEGER,query:['STRING', 'NULL']}<tool_decl|><turn|>\n\
        <|turn>user\nFind Rust docs<turn|>\n\
        <|turn>model\n\
        <|channel>thought\nNeed to call lookup.<channel|>\
        <|tool_call>call:lookup{limit:3,query:<|\"|>Rust<|\"|>}<tool_call|><turn|>\n\
        <|turn>user\n<|tool_response>doc.rust-lang.org<tool_response|><turn|>\n\
        <|turn>model\n<|channel>thought\n";

    assert_eq!(out.text, expected);
    assert_eq!(out.generation_spans.len(), 1);
    assert_eq!(
        &out.text[out.generation_spans[0].clone()],
        "<|channel>thought\nNeed to call lookup.<channel|><|tool_call>call:lookup{limit:3,query:<|\"|>Rust<|\"|>}<tool_call|>"
    );
}
