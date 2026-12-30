# Core Jinja2 engine plan

Pure-Rust, fuel-bounded, Python-semantics Jinja2 engine for LLM chat templates,
replacing `minijinja` and `minijinja-contrib` in `infr` (`infr-chat`) and
serving standalone Rust consumers.

## Goals

- Pure Rust, `#![forbid(unsafe_code)]`, minimal dependencies, zero C/C++ build
  dependencies, MSRV 1.85 / Rust 2024.
- First-class **Python 3 / Jinja2 3.1.6 semantics** matching Hugging Face
  `transformers`'s `apply_chat_template` (`ImmutableSandboxedEnvironment`),
  eliminating the `minijinja` workarounds and gaps tracked in `infr-chat`:
  1. **Native Python `str()` / `repr()` everywhere**, including the `~` string
     concatenation operator on floats and template-constructed containers
     (closing `infr`'s `chat-template-python-gaps.md` `~` float gap without
     `PyContainer` object wrappers).
  2. **Real Python value types**: distinct `Tuple`, `Range`, insertion-ordered
     `Map`, mutable `Namespace`, and lazy `Iterator` values so `(1, 2)`,
     `range(3)`, `dictsort`, `items`, list slicing (`is sequence`), and
     `reverse`/`map` (`is iterable and not sequence`) match Python exactly.
  3. **Exact Python operator precedence and arithmetic**: `-v.e16` parses as
     `-(v.e16)`, `2 ** -1` evaluates to `0.5`, `1 / 0` raises a division-by-zero
     error, and `1 < nan` is `false`.
  4. **Native Python `str.format` and printf `| format` / `%`** with `!r`/`!s`/
     `!a`/`%r`, shortest round-trip float `repr` on spec-only fields, bool
     formatting under `,`, and rejection of integer precision or specs on
     `None`/containers.
  5. **Native `{% generation %}...{% endgeneration %}`** block support (HF
     `AssistantTracker` tag) with proper macro-like scope and syntax validation,
     eliminating pre-compile source rewriting.
  6. **Iterative / depth-bounded compilation and bytecode VM execution** with
     per-render fuel, call depth, nesting depth, output size, width, and
     repetition budgets (`Limits`), eliminating any need for a 16+ MiB compile
     thread to prevent stack overflows on adversarial templates.
- `Send + Sync` compiled `Template` cached once per model and rendered cheaply
  and concurrently across requests, with typed `Error::Raised(String)` for
  `raise_exception` and per-render host context (no `thread_local!` clock hacks
  needed for `strftime_now`).

## Requirements audited from `infr-chat`

Audited from
`infr/crates/infr-chat/src/{template,pystr,pynum,pyformat,pyvalue,tojson,generation}.rs`,
`template_tests.rs`, `tests/jinja2_text.rs`, `tests/fixtures/jinja2_text.json`
(840 Python Jinja2 3.1.6 oracle rows + whole-template Qwen3.5 render), shipped
model templates (`qwen3`, `qwen35`, `llama3`, `smollm3`, `lfm3`, `ernie4_5`,
`gpt_oss`), and `infr/docs/backlog/chat-template-python-gaps.md`:

- **Environment & whitespace defaults:** `trim_blocks = true`,
  `lstrip_blocks = true`, `keep_trailing_newline = false` (dropping one trailing
  newline), full `{%-`, `-%}`, `{%+`, `+%}`, `{{-`, `-}}`, `{#-`, `-#}`
  whitespace control, and `{% raw %}...{% endraw %}`.
- **Statements & control flow:** `if`/`elif`/`else`/`endif`, `for`/`else`/
  `endfor` (with `if` guard, tuple unpacking, `recursive`, full `loop.*`
  variables, `{% break %}` and `{% continue %}`), `set`/`endset` (including
  `{% set ns.attr = ... %}`), `macro`/`endmacro`, `call`/`endcall` (with
  `caller()`, `varargs`, `kwargs`), `with`/`endwith`, `filter`/`endfilter`, and
  `generation`/`endgeneration`.
- **Values & formatting:** Python `str()`/`repr()` (`True`, `False`, `None`,
  even-tie shortest `float_repr` with `-4 < point <= 16` fixed threshold and
  `e±XX`, CPython `unicode_repr` single/double quoting and `is_printable`,
  CPython `str.isspace` including `U+001C..=U+001F`), insertion-order-preserving
  maps, and `tojson` matching Python `json.dumps(ensure_ascii=False)` (default
  separators `", "` / `": "`, `","` when indented, no HTML escaping, custom
  `separators`, `indent`, `ensure_ascii`, `sort_keys`, non-string key
  formatting, available as both filter and global function).
- **Filters:** `abs`, `attr`, `batch`, `capitalize`, `center`, `default`/`d`,
  `dictsort`, `escape`/`e`, `first`, `float`, `format`, `groupby`, `indent`,
  `int`, `items`, `join`, `last`, `length`/`count`, `list`, `lower`, `map`,
  `max`, `min`, `reject`, `rejectattr`, `replace`, `reverse`, `round`, `safe`,
  `select`, `selectattr`, `slice`, `sort`, `string`, `striptags`, `sum`,
  `title`, `tojson`, `trim`, `truncate`, `unique`, `upper`, `urlencode`,
  `wordcount`.
- **Tests:** `boolean`, `callable`, `defined`, `divisibleby`, `eq`/`equalto`,
  `escaped`, `even`, `false`, `float`, `ge`, `gt`, `in`, `integer`, `iterable`,
  `le`, `lower`, `lt`, `mapping`, `ne`, `none`, `number`, `odd`, `sameas`,
  `sequence`, `string`, `true`, `undefined`, `upper`.
- **Python methods:**
  - `str`: `strip`, `lstrip`, `rstrip`, `startswith`, `endswith` (including
    tuple arguments), `split`, `rsplit`, `splitlines`, `replace`, `join`,
    `lower`, `upper`, `title`, `capitalize`, `find`, `rfind`, `count`,
    `isalpha`, `isdigit`, `isalnum`, `isspace`, `islower`, `isupper`, `format`.
  - `dict`: `get`, `keys`, `values`, `items`, `copy`, `update`, `pop`,
    `setdefault`.
  - `list`: `append`, `extend`, `pop`, `insert`, `copy`, `count`, `index`,
    `reverse`, `sort`.
  - Dict key vs. method resolution matching Jinja2 (e.g., dicts containing keys
    named `"items"`, `"keys"`, or `"get"`).
- **Globals:** `range`, `namespace`, `dict`, `cycler`, `joiner`, `lipsum`,
  `tojson`, `raise_exception` (surfaced distinctly from engine faults), plus
  extensible host globals/functions (such as `strftime_now` with a per-render
  clock).
- **Untrusted-template safety limits:**
  - Template source size (`256 KiB` default).
  - Per-render fuel budget (`100_000_000` default).
  - Compile AST depth, runtime call/frame depth, and value nesting depth (`128`
    default).
  - Output buffer size cap, string/list repetition cap (`100_000_000` bytes
    default), width cap (`1024` default for `tojson(indent=)`, `indent`,
    `center`, `batch`, `slice`), format-string digit-run sum (`1 << 20`) and
    numeric precision cap (`u16::MAX - 3`).

## Slices

### 1. Core types, errors, `Limits`, `Value`, and Python `str`/`repr` (done)

- Typed `Error` and `ErrorKind` (`src/error.rs`) implementing
  `std::error::Error` with optional `Span` (line/column) and `source()`:
  `Syntax`, `Undefined`, `Type`, `ZeroDivision`, `Index`, `Key`,
  `InvalidOperation`, `Raised(String)`, `TemplateTooLarge`, `OutOfFuel`,
  `MaxDepthExceeded`, `OutputLimitExceeded`, `LimitExceeded`.
- `Limits` (`src/limits.rs`): compile-time and render-time resource budgets with
  safe defaults matching `infr-chat` (`max_template_bytes`, `max_fuel`,
  `max_ast_depth`, `max_call_depth`, `max_nesting_depth`, `max_output_bytes`,
  `max_width`, `max_format_number_sum`, `max_format_precision`,
  `max_repeated_bytes`).
- Insertion-ordered map (`src/map.rs`) and `Value` (`src/value.rs`):
  `Undefined`, `None`, `Bool`, `Int(i128)`, `Float(f64)`, `Str(Arc<str>)` (with
  safe-string wrapper), `List`, `Tuple`, `Map`, `Range`, `Namespace`,
  `Iterator`, and `Callable` / `Macro`.
- Python text formatting (`src/pystr.rs`): `py_str`, `py_repr`, even-tie
  shortest-digits `float_repr`, CPython `unicode_repr` with `is_printable`,
  exact `is_py_space` (`str.isspace`), and nesting-depth enforcement.

### 2. Lexer and Jinja2 whitespace control (done)

- Lexer (`src/lexer.rs`): tokenizes raw text, `{{ ... }}`, `{% ... %}`,
  `{# ... #}`, and `{% raw %}...{% endraw %}` with exact byte spans and 1-based
  line/column numbers.
- Full whitespace control: `WhitespaceConfig` (`trim_blocks`, `lstrip_blocks`,
  `keep_trailing_newline`, `Default` and `chat_template()`), and per-tag `-` /
  `+` modifiers on all three tag kinds.
- Expression tokens: all Jinja2/Python keywords, identifiers, single/double
  quoted strings (with escapes and implicit adjacent concatenation), integer
  literals (decimal, `0x`, `0o`, `0b`, `_` separators), float literals, and
  operators.

### 3. Iterative / depth-bounded parser and AST (done)

- AST definitions (`src/ast.rs`) and parser (`src/parser.rs`) enforcing
  `Limits::max_ast_depth` with iterative parsing for operator precedence
  (Pratt), unary runs, and `elif` chains so 256 KiB pathological chains compile
  safely on a normal thread stack.
- Exact Python/Jinja2 precedence: unary `-`/`+` looser than attribute/subscript/
  call and right-hand `**` (`-v.e16` = `-(v.e16)`, `2 ** -1` = `0.5`), chained
  comparisons, ternary `a if c else b`, `in`/`not in`, `is`/`is not`, `~`, `|`.
- Statement parsing: `if`/`elif`/`else`, `for`/`else` (with `if` filter, tuple
  unpacking, `recursive`, `break`, `continue`), `set` (simple, tuple, `ns.attr`,
  block `set`/`endset`), `macro`/`endmacro`, `call`/`endcall`, `with`/`endwith`,
  `filter`/`endfilter`, and native `generation`/ `endgeneration` (rejecting
  arguments and mismatched nesting).

### 4. Bytecode compiler, operators, and fuel-bounded VM (done)

- Bytecode instruction set and compiler (`src/compiler.rs`): compiles AST into
  immutable, `Send + Sync` `CompiledTemplate` chunks (main body + nested macro/
  caller chunks).
- Iterative stack VM (`src/vm.rs`): executes bytecode with explicit frame stack,
  per-instruction fuel metering (`OutOfFuel`), call-depth limit
  (`MaxDepthExceeded`), and output-buffer byte cap (`OutputLimitExceeded`).
- Python expression semantics (`src/ops.rs`): `~` via `py_str` on all values,
  arithmetic (`+`, `-`, `*` with bounded repetition, `/` with `ZeroDivision`,
  `//`, `%`, `**`), comparisons (NaN always false, sequence ordering), `in`/
  `not in`, negative indexing, and slicing (returning `List`/`Tuple`/`Str`).
- Runtime scoping: lexical frames, `loop` object (`index`, `index0`, `revindex`,
  `revindex0`, `first`, `last`, `length`, `previtem`, `nextitem`, `depth`,
  `depth0`, `cycle`, `changed`, recursive call), `break`/`continue` validation,
  mutable `namespace` attribute assignment, macros with defaults/`varargs`/
  `kwargs`/`caller()`, and scoped `generation` blocks.

### 5. Python value methods (`str`, `dict`, `list`) (done)

- Native method dispatch (`src/methods.rs`):
  - `str`: `strip`, `lstrip`, `rstrip`, `startswith`, `endswith` (including
    tuple of prefixes/suffixes), `split`, `rsplit`, `splitlines`, `replace`,
    `join`, `lower`, `upper`, `title`, `capitalize`, `find`, `rfind`, `count`,
    `isalpha`, `isdigit`, `isalnum`, `isspace`, `islower`, `isupper`, `format`.
  - `dict`: `get`, `keys`, `values`, `items` (returning `(k, v)` tuples),
    `copy`, `update`, `pop`, `setdefault`.
  - `list`: `append`, `extend`, `pop`, `insert`, `copy`, `count`, `index`,
    `reverse`, `sort`.
- Jinja2 attribute/item lookup resolution: dict keys take priority for item
  access and attribute access with fallback to methods (and method calls on
  dicts containing keys named `"items"`, `"keys"`, or `"get"`).

### 6. Built-in Jinja2 filters, tests, and globals (done)

- Numeric filters (`src/pynum.rs`): `int(default=0, base=10)`,
  `float(default=0.0)`, `round(precision=0, method='common'|'ceil'|'floor')`
  with exact round-half-to-even, `abs`.
- String & container filters (`src/filters.rs`): `string`, `upper`, `lower`,
  `capitalize` (with Unicode titlecase for first character), `title`, `trim`,
  `replace` (with `count`), `center`, `indent`, `wordcount`, `striptags`,
  `escape`/`e`, `safe`, `truncate`, `urlencode`, `length`/`count`, `first`,
  `last`, `join`, `list`, `reverse` (lazy iterator), `sort`, `dictsort`
  (returning `(k, v)` tuples), `items` (returning `(k, v)` tuples), `unique`,
  `min`, `max`, `sum`, `map` (lazy iterator), `select`, `reject`, `selectattr`,
  `rejectattr`, `attr`, `batch`, `slice`, `groupby`, `default`/`d`.
- Built-in tests (`src/tests.rs`): `defined`, `undefined`, `none`, `boolean`,
  `true`, `false`, `integer`, `float`, `number`, `string`, `mapping`,
  `sequence`, `iterable`, `callable`, `escaped`, `even`, `odd`, `divisibleby`,
  `eq`/`equalto`, `ne`, `lt`, `le`, `gt`, `ge`, `in`, `lower`, `upper`,
  `sameas`, `filter`, `test`.
- Built-in globals (`src/globals.rs`): `range`, `namespace`, `dict`, `cycler`,
  `joiner`, `lipsum`, `raise_exception` (returns `Error::Raised`).

### 7. Python `str.format`, printf `| format` / `%`, and `tojson` (done)

- `str.format` engine (`src/format/str_format.rs`): full Python format
  mini-language, `!s`/`!r`/`!a` conversions, positional/auto/named fields,
  attribute/index lookups, `float_repr` for spec-only float fields, bool as int
  under `,`, rejecting precision on ints and specs on `None`/containers, bounded
  by `Limits`.
- Printf `| format` and `%` operator (`src/format/printf.rs`): positional and
  `%(name)s` mapping conversions, `%s`/`%r`/`%d`/`%i`/`%u`/`%o`/`%x`/`%X`/
  `%e`/`%E`/`%f`/`%F`/`%g`/`%G`/`%c`/`%%`, exact argument-count and mixed
  pos/kwarg checks, bounded by `Limits`.
- `tojson` filter and global function (`src/tojson.rs`): insertion-order
  preserving JSON writer with Python `json.dumps` separators (`", "` / `": "`,
  `","` when indented), no HTML escaping, `ensure_ascii`, `indent` (bounded),
  `separators`, `sort_keys`, Python `float_repr` (`NaN`/`Infinity`/`-Infinity`),
  non-string key formatting, `NESTING_MAX` guard, filter rejecting `Undefined`
  and function emitting `null`.

### 8. Public `Environment` / `Template` API and `serde` integration (done)

- Public facade (`src/lib.rs`, `src/env.rs`):
  - `Environment` configuration (`trim_blocks`, `lstrip_blocks`,
    `keep_trailing_newline`, `limits`, `generation_tag`, custom
    functions/filters/tests) and `Environment::chat_template()` preset.
  - `Template` (`Send + Sync`), `Context` builder, and per-render state/hooks so
    callers pass per-render globals (such as `strftime_now` bound to a fixed or
    live clock) without thread-local state.
- Optional `serde` feature (`src/serde_bridge.rs`): direct conversion from
  `serde_json::Value` / `Serialize` types into `jnjr::Value` preserving map
  insertion order.

### 9. Python Jinja2 3.1.6 parity suite, HF templates, and adversarial tests (done)

- 840-row Python Jinja2 3.1.6 parity suite (`tests/jinja2_parity.rs`), verifying
  zero unintended gaps across `~` on floats and template-built containers,
  tuples, ranges, list slicing `is sequence`, operator precedence,
  `%r`/`!r`/`!s`, `capitalize` titlecase, `int`/`float`/`round`, and `tojson`.
- Real HF model chat template suite (`tests/chat_templates.rs`): Qwen3, Qwen3.5,
  Llama-3.x, SmolLM3, LFM3, Ernie 4.5, GPT-OSS/Harmony, and Gemma 4 multi-turn
  tool-calling + reasoning renders.
- Adversarial & resource-limit suite (`tests/limits.rs`): runaway loops
  (`OutOfFuel`), 256 KiB deep operator/`elif`/unary chains on a default stack,
  macro recursion, cyclic/deeply nested values, output-size bombs, string
  repetition bombs, and width/precision bombs.
- Micro-benchmarks for compile latency and per-turn render latency on large HF
  tool-calling templates.
