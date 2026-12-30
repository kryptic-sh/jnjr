# jnjr

Pure-Rust, fuel-bounded, Python-semantics Jinja2 engine for LLM chat templates.

- **Pure Rust & safe:** `#![forbid(unsafe_code)]`, zero C/C++ build
  dependencies, zero default runtime dependencies, MSRV 1.85 / Rust 2024.
- **Python 3 / Jinja2 3.1.6 parity:** verified against an 840-row Python Jinja2
  3.1.6 oracle (838 functional rows matching byte-for-byte with 0 unintended
  gaps, plus 2 intentional safety-limit rejections) and real Hugging Face chat
  templates (Qwen3, Qwen3.5, Llama-3.x, SmolLM3, LFM3, ERNIE 4.5, GPT-OSS /
  Harmony, and Gemma 4).
- **Safe for untrusted templates:** iterative / depth-bounded compilation and
  bytecode VM execution with configurable per-render resource `Limits`.
- **Cache once, render concurrently:** compiled `Template` values are immutable
  and `Send + Sync`, with per-render `Context` bindings and closures (such as
  `strftime_now`) requiring no thread-local state.

## Quickstart

```rust
use jnjr::{Context, Environment, Value};

fn main() -> Result<(), jnjr::Error> {
    let env = Environment::chat_template();
    let template = env.compile(
        "{%- for msg in messages -%}\
         <|{{ msg.role }}|>{{ msg.content }}<|end|>\n\
         {% endfor -%}\
         {%- if add_generation_prompt -%}\
         <|assistant|>{% generation %}Date: {{ strftime_now('%Y-%m-%d') }}{% endgeneration %}\
         {%- endif -%}",
    )?;

    let mut msg = jnjr::Map::new();
    msg.insert_str("role", Value::from("user"));
    msg.insert_str("content", Value::from("Hello!"));

    let ctx = Context::new()
        .with("messages", Value::list(vec![Value::map(msg)]))
        .with("add_generation_prompt", true)
        .with_fn("strftime_now", |_args, _kwargs| Ok(Value::from("2026-01-02")));

    let text = template.render(&ctx)?;
    assert_eq!(text, "<|user|>Hello!<|end|>\n<|assistant|>Date: 2026-01-02");

    let output = template.render_with_spans(&ctx)?;
    assert_eq!(output.generation_spans.len(), 1);
    assert_eq!(
        &output.text[output.generation_spans[0].clone()],
        "Date: 2026-01-02"
    );
    Ok(())
}
```

## Feature flags

| Feature | Default | Description                                                                                 |
| ------- | ------- | ------------------------------------------------------------------------------------------- |
| `serde` | off     | Adds `to_value`, `to_value_with_limits`, `Context::insert_serialize`, and `from_serialize`. |

With default features disabled (`default = []`), `jnjr` has **zero** runtime
dependencies.

## Python Jinja2 3.1.6 parity highlights

- **Native Python `str()` / `repr()` everywhere:** including the `~` string
  concatenation operator on floats and template-constructed containers, even-tie
  shortest-digits `float_repr`, CPython `unicode_repr` (with full Python 3
  `isprintable()` coverage), and CPython `str.isspace`.
- **Distinct Python value types:** `Tuple`, `Range`, insertion-ordered `Map`,
  mutable `Namespace`, and lazy `Iterator` (`reverse`, `map`) so `dictsort`,
  `items`, slicing, `is sequence`, and `is iterable` match Python Jinja2 3.1.6.
- **Exact Python precedence & arithmetic:** `-v.e16` parses as `-(v.e16)`,
  `2 ** -1` evaluates to `0.5`, `1 / 0` raises `ErrorKind::ZeroDivision`, and
  `1 < nan` is `false`.
- **Native formatting & JSON:** Python `str.format` (`!s`/`!r`/`!a`, format
  mini-language), printf `| format` / `%` (`%r`, mapping keys), and `tojson`
  matching Python `json.dumps(ensure_ascii=False)` (both filter and global).
- **Native `{% generation %}...{% endgeneration %}`:** first-class Hugging Face
  assistant-span tracking via `Template::render_with_spans`, without pre-compile
  source rewriting.
- **Typed `raise_exception`:** surfaces as `ErrorKind::Raised(String)` distinct
  from syntax, runtime, and resource-limit errors.

## Safety guarantees (`Limits`)

Every compile and render enforces explicit budgets from `jnjr::Limits`:

- `max_template_bytes` (`256 KiB` default): caps template source size
  (`ErrorKind::TemplateTooLarge`).
- `max_fuel` (`100_000_000` default): bounds VM instructions per render
  (`ErrorKind::OutOfFuel`).
- `max_ast_depth`, `max_call_depth`, `max_nesting_depth` (`128` default):
  prevents stack overflow on deeply nested syntax, recursive macros/loops, and
  deeply nested or cyclic values (`ErrorKind::MaxDepthExceeded`). Flat `elif`,
  unary, and binary operator chains are parsed and compiled iteratively.
- `max_output_bytes` (`100_000_000` default): caps rendered output length
  (`ErrorKind::OutputLimitExceeded`).
- `max_repeated_bytes`, `max_width`, `max_format_number_sum`,
  `max_format_precision`: bounds `*` repetition, `replace`, `list.extend`,
  `center`, `indent`, `lipsum`, `tojson(indent=...)`, `str.format`, and printf
  formatting (`ErrorKind::LimitExceeded`).

## License

MIT. See [LICENSE](LICENSE).
