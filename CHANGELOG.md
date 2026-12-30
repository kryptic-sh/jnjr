# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- 840-row Python Jinja2 3.1.6 parity test suite (`tests/jinja2_parity.rs`, 100%
  parity with 0 unintended gaps), real HuggingFace chat template test suite
  (`tests/chat_templates.rs`), adversarial resource-limit test suite
  (`tests/limits.rs`), Python 3 `isprintable()` Unicode range table, and
  doctest-verified `README.md` quickstart.
- Public `Send + Sync` `Environment`, `Template`, and `Context` facade (`env`:
  `Environment::new()`, `Environment::chat_template()`, configurable whitespace/
  limits/`generation_tag`, custom globals/functions/filters/tests, per-render
  callable globals without thread-locals, `render_with_spans`), plus optional
  `serde` feature (`serde_bridge`: direct `serde::Serializer` into `Value`
  preserving map/struct insertion order under `Limits`, zero default deps).
- Python `str.format` mini-language (`format::str_format`), printf `| format` /
  `%` operator (`format::printf`), and insertion-order preserving `tojson`
  filter & global function (`tojson`: Python `json.dumps` separators, no HTML
  escaping, `ensure_ascii`, `indent`, `separators`, `sort_keys`, `float_repr` /
  `NaN`/`Infinity`, cycle detection, `Limits` enforcement), wired into
  `DefaultHost`.
- Built-in Jinja2 numeric filters (`pynum`: `int`, `float`, exact decimal
  `round` with half-to-even/ceil/floor, `abs`), string/container/functional
  filters (`filters`: `string`, `upper`, `lower`, `capitalize`, `title`, `trim`,
  `replace`, `center`, `indent`, `wordcount`, `striptags` with HTML entity
  decoding, `escape`/`e`, `safe`, `truncate`, `urlencode`, `length`/`count`,
  `first`, `last`, `join`, `list`, `reverse`, `sort`, `dictsort`, `items`,
  `unique`, `min`, `max`, `sum`, `map`, `select`, `reject`, `selectattr`,
  `rejectattr`, `attr`, `batch`, `slice`, `groupby` with `GroupTuple`,
  `default`/`d`), built-in tests (`tests`), and built-in globals (`globals`:
  `range`, `namespace`, `dict`, `cycler`, `joiner`, `lipsum`, `raise_exception`,
  dispatched with active render `Limits`), wired into `DefaultHost`.
- Native Python 3 value methods (`methods`: 24 `str` methods with `is_py_space`
  and Unicode titlecase `capitalize`, 8 `dict` methods with `items()` returning
  tuples and deadlock-safe `update`, 9 `list` methods with iterative stable
  merge `sort` and deadlock-safe `extend`, bounded by
  `Limits::max_repeated_bytes`), `Host::format_str` hook,
  `Callable::BoundMethod` dispatch, and Python Jinja2 3.1.6 `getattr` lookup
  resolution.
- Bytecode compiler (`compiler::compile`, `CompiledTemplate`), Python expression
  semantics (`ops`, including `~` via `py_str`, floor `//`, divisor-sign `%`,
  bounded `**`, NaN/sequence/chained comparisons, negative indexing, and step
  slicing), and iterative fuel/depth/output-bounded stack VM (`vm::render`,
  `vm::render_with_spans`, `Host`, `LoopContext`, `Namespace` mutation,
  macros/`caller()`, and scoped `generation` blocks).
- Iterative, depth-bounded Jinja2 Pratt parser and AST (`ast`, `parser::parse`)
  with iterative `Drop`, exact Python/Jinja2 3.1.6 precedence (`|` between `*`
  and unary `+`/`-`, `**` right-associative with right-hand unary, bare `is`
  test arguments limited to primary + postfix, `min_bp`-guarded prefix `not`),
  statement parsing (`if`/`elif`/`else`, `for`/`else`, `set`, `macro`, `call`,
  `with`, `filter`, and native `generation`/`endgeneration`), and
  `Limits::max_ast_depth` enforcement.
- Jinja2 lexer (`lexer::tokenize`) with `WhitespaceConfig` (`Default` and
  `chat_template()`), `trim_blocks`/`lstrip_blocks`/`keep_trailing_newline` and
  `-`/`+` tag modifiers, `{% raw %}...{% endraw %}`, Python string escapes with
  adjacent string concatenation, integer/float literals, operators, and
  span-annotated `Syntax` / `TemplateTooLarge` errors.
- Core engine types (`Error`, `ErrorKind`, `Span`, `Limits`), deterministic
  insertion-ordered `Map`, Python-semantics `Value` types, and Python 3 `py_str`
  / `py_repr` / even-tie `float_repr` / `is_py_space` formatting.

## [0.0.0] - 2026-12-30

### Added

- Initial crate scaffold reserving `jnjr` on crates.io.

[Unreleased]: https://github.com/kryptic-sh/jnjr/compare/v0.1.0...HEAD
[0.1.0]:
  https://github.com/kryptic-sh/jnjr/compare/743953798b624c8cce0e7f3a4599ebbf42fe7453...v0.1.0
[0.0.0]:
  https://github.com/kryptic-sh/jnjr/commit/743953798b624c8cce0e7f3a4599ebbf42fe7453
