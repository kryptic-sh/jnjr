# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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
