//! Public [`Environment`], [`Template`], and [`Context`] facade for compiling
//! and rendering Jinja2 templates.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use crate::compiler::{
    CompiledTemplate,
    compile_named_source,
};
use crate::error::{
    Error,
    ErrorKind,
};
use crate::filters;
use crate::format;
use crate::globals;
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;
use crate::map::Map;
use crate::parser::ParseOptions;
#[cfg(feature = "serde")]
use crate::serde_bridge;
use crate::tests as builtin_tests;
use crate::value::{
    Callable,
    Value,
};
use crate::vm::{
    Host,
    RenderOutput,
    render_with_spans as vm_render_with_spans,
};

/// Callback signature for a custom Jinja2 filter registered on an [`Environment`].
pub type FilterFn =
    Arc<dyn Fn(Value, &[Value], &Map, &Limits) -> Result<Value, Error> + Send + Sync>;

/// Callback signature for a custom Jinja2 test registered on an [`Environment`].
pub type TestFn = Arc<dyn Fn(&Value, &[Value], &Map, &Limits) -> Result<bool, Error> + Send + Sync>;

/// Immutable snapshot of custom globals, filters, and tests captured when a
/// [`Template`] is compiled.
#[derive(Clone, Default)]
struct EnvHost {
    globals: HashMap<Arc<str>, Value>,
    filters: HashMap<Arc<str>, FilterFn>,
    tests: HashMap<Arc<str>, TestFn>,
}

impl fmt::Debug for EnvHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnvHost")
            .field("globals", &self.globals.keys().collect::<Vec<_>>())
            .field("filters", &self.filters.keys().collect::<Vec<_>>())
            .field("tests", &self.tests.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Host for EnvHost {
    fn get_global(&self, name: &str) -> Option<Value> {
        if let Some(val) = self.globals.get(name) {
            return Some(val.clone());
        }
        globals::get_builtin_global(name)
    }

    fn call_filter(
        &self,
        name: &str,
        value: Value,
        args: &[Value],
        kwargs: &Map,
        limits: &Limits,
    ) -> Result<Value, Error> {
        if let Some(custom) = self.filters.get(name) {
            return custom(value, args, kwargs, limits);
        }
        filters::call_builtin_filter(name, value, args, kwargs, limits, self).unwrap_or_else(|| {
            Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("unknown filter '{name}'"),
            ))
        })
    }

    fn call_test(
        &self,
        name: &str,
        value: &Value,
        args: &[Value],
        kwargs: &Map,
        limits: &Limits,
    ) -> Result<bool, Error> {
        if let Some(custom) = self.tests.get(name) {
            return custom(value, args, kwargs, limits);
        }
        builtin_tests::call_builtin_test(name, value, args, kwargs, limits, self).unwrap_or_else(
            || {
                Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("unknown test '{name}'"),
                ))
            },
        )
    }

    fn has_filter(&self, name: &str) -> bool {
        self.filters.contains_key(name) || filters::has_builtin_filter(name)
    }

    fn has_test(&self, name: &str) -> bool {
        self.tests.contains_key(name) || builtin_tests::has_builtin_test(name)
    }

    fn format_printf(
        &self,
        format_str: &str,
        rhs: &Value,
        limits: &Limits,
    ) -> Result<Value, Error> {
        format::format_printf(format_str, rhs, limits)
    }

    fn format_str(
        &self,
        format_str: &str,
        args: &[Value],
        kwargs: &Map,
        limits: &Limits,
    ) -> Result<Value, Error> {
        format::format_str(format_str, args, kwargs, limits)
    }
}

/// Configurable Jinja2 compilation environment (`Send + Sync`).
///
/// Use [`Self::new`] for standard Jinja2 3.1.6 defaults or
/// [`Self::chat_template`] for Hugging Face / `llama.cpp` chat template
/// defaults (`trim_blocks = true`, `lstrip_blocks = true`,
/// `keep_trailing_newline = false`, `generation_tag = true`, safe [`Limits`]).
#[derive(Debug, Clone)]
pub struct Environment {
    whitespace: WhitespaceConfig,
    limits: Limits,
    generation_tag: bool,
    host: EnvHost,
}

impl Default for Environment {
    fn default() -> Self {
        Self::new()
    }
}

impl Environment {
    /// Create a new environment with standard Jinja2 3.1.6 defaults
    /// (`trim_blocks = false`, `lstrip_blocks = false`,
    /// `keep_trailing_newline = false`, `generation_tag = false`, default [`Limits`]).
    #[must_use]
    pub fn new() -> Self {
        Self {
            whitespace: WhitespaceConfig::default(),
            limits: Limits::default(),
            generation_tag: false,
            host: EnvHost::default(),
        }
    }

    /// Create an environment configured for Hugging Face / `llama.cpp` LLM chat
    /// templates (`trim_blocks = true`, `lstrip_blocks = true`,
    /// `keep_trailing_newline = false`, `generation_tag = true`, safe [`Limits`]).
    #[must_use]
    pub fn chat_template() -> Self {
        Self {
            whitespace: WhitespaceConfig::chat_template(),
            limits: Limits::default(),
            generation_tag: true,
            host: EnvHost::default(),
        }
    }

    /// Set whether a single trailing newline after `{% ... %}` and `{# ... #}` is stripped.
    pub fn set_trim_blocks(&mut self, enabled: bool) -> &mut Self {
        self.whitespace.trim_blocks = enabled;
        self
    }

    /// Set whether leading horizontal whitespace before `{% ... %}` and `{# ... #}` is stripped.
    pub fn set_lstrip_blocks(&mut self, enabled: bool) -> &mut Self {
        self.whitespace.lstrip_blocks = enabled;
        self
    }

    /// Set whether a single trailing newline at the end of a template is preserved.
    pub fn set_keep_trailing_newline(&mut self, enabled: bool) -> &mut Self {
        self.whitespace.keep_trailing_newline = enabled;
        self
    }

    /// Replace the full [`WhitespaceConfig`] for templates compiled by this environment.
    pub fn set_whitespace(&mut self, whitespace: WhitespaceConfig) -> &mut Self {
        self.whitespace = whitespace;
        self
    }

    /// Return the current [`WhitespaceConfig`].
    #[must_use]
    pub const fn whitespace(&self) -> WhitespaceConfig {
        self.whitespace
    }

    /// Set the compile-time and default render-time resource [`Limits`].
    pub fn set_limits(&mut self, limits: Limits) -> &mut Self {
        self.limits = limits;
        self
    }

    /// Return the current resource [`Limits`].
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Enable or disable the Hugging Face `{% generation %}...{% endgeneration %}` block tag.
    pub fn set_generation_tag(&mut self, enabled: bool) -> &mut Self {
        self.generation_tag = enabled;
        self
    }

    /// Whether the `{% generation %}` block tag is currently enabled.
    #[must_use]
    pub const fn generation_tag(&self) -> bool {
        self.generation_tag
    }

    /// Register a global value visible to all templates compiled by this environment.
    ///
    /// Overrides any built-in global with the same name. Per-render bindings in
    /// [`Context`] still take precedence over environment globals.
    pub fn add_global(&mut self, name: impl Into<Arc<str>>, value: impl Into<Value>) -> &mut Self {
        self.host.globals.insert(name.into(), value.into());
        self
    }

    /// Register a native Rust global function visible to all templates compiled
    /// by this environment.
    ///
    /// Overrides any built-in global with the same name. For per-render state
    /// (such as `strftime_now` bound to a request clock), prefer
    /// [`Context::insert_fn`].
    pub fn add_function<F>(&mut self, name: impl Into<Arc<str>>, func: F) -> &mut Self
    where
        F: Fn(&[Value], &Map) -> Result<Value, Error> + Send + Sync + 'static,
    {
        let key: Arc<str> = name.into();
        let callable = Callable::native(Arc::clone(&key), func);
        self.host.globals.insert(key, Value::Callable(callable));
        self
    }

    /// Register a custom Jinja2 filter (`value | name(...)`).
    ///
    /// Overrides any built-in filter with the same name, and is recognized by
    /// `is filter` and functional filters such as `| map("name")`.
    pub fn add_filter<F>(&mut self, name: impl Into<Arc<str>>, filter: F) -> &mut Self
    where
        F: Fn(Value, &[Value], &Map, &Limits) -> Result<Value, Error> + Send + Sync + 'static,
    {
        self.host.filters.insert(name.into(), Arc::new(filter));
        self
    }

    /// Register a custom Jinja2 test (`value is name(...)`).
    ///
    /// Overrides any built-in test with the same name, and is recognized by
    /// `is test` and functional filters such as `| select("name")`.
    pub fn add_test<F>(&mut self, name: impl Into<Arc<str>>, test: F) -> &mut Self
    where
        F: Fn(&Value, &[Value], &Map, &Limits) -> Result<bool, Error> + Send + Sync + 'static,
    {
        self.host.tests.insert(name.into(), Arc::new(test));
        self
    }

    /// Compile a template source string into an immutable, `Send + Sync` [`Template`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::TemplateTooLarge`], [`ErrorKind::MaxDepthExceeded`],
    /// [`ErrorKind::Syntax`], or [`ErrorKind::LimitExceeded`] if compilation fails.
    pub fn compile(&self, source: &str) -> Result<Template, Error> {
        self.compile_named("<template>", source)
    }

    /// Compile a named template source string into an immutable, `Send + Sync` [`Template`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::TemplateTooLarge`], [`ErrorKind::MaxDepthExceeded`],
    /// [`ErrorKind::Syntax`], or [`ErrorKind::LimitExceeded`] if compilation fails.
    pub fn compile_named(&self, name: &str, source: &str) -> Result<Template, Error> {
        let options = ParseOptions {
            generation_tag: self.generation_tag,
        };
        let compiled = compile_named_source(name, source, self.whitespace, &self.limits, options)?;
        Ok(Template {
            name: Arc::from(name),
            compiled,
            host: Arc::new(self.host.clone()),
            limits: self.limits,
        })
    }

    /// Compile and immediately render a template source string with `ctx`.
    ///
    /// # Errors
    ///
    /// Returns any compile-time or render-time [`Error`].
    pub fn render_str(&self, source: &str, ctx: &Context) -> Result<String, Error> {
        let template = self.compile(source)?;
        template.render(ctx)
    }
}

/// Immutable, `Send + Sync`, cheaply cloneable compiled Jinja2 template.
///
/// A [`Template`] captures the bytecode, resource [`Limits`], and registered
/// globals/filters/tests of the [`Environment`] that compiled it. It can be
/// cached once per model and rendered concurrently across threads with
/// per-render [`Context`] bindings.
#[derive(Debug, Clone)]
pub struct Template {
    name: Arc<str>,
    compiled: CompiledTemplate,
    host: Arc<EnvHost>,
    limits: Limits,
}

impl Template {
    /// Name assigned to this template (`"<template>"` unless compiled via
    /// [`Environment::compile_named`]).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Default render-time resource [`Limits`] captured from the compiling [`Environment`].
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Borrow the underlying compiled bytecode representation.
    #[must_use]
    pub const fn compiled(&self) -> &CompiledTemplate {
        &self.compiled
    }

    /// Render this template with `ctx` under its default [`Limits`].
    ///
    /// # Errors
    ///
    /// Returns any runtime or resource-limit [`Error`] (including
    /// [`ErrorKind::Raised`] from `raise_exception`).
    pub fn render(&self, ctx: &Context) -> Result<String, Error> {
        self.render_with_spans_and_limits(ctx, self.limits)
            .map(|out| out.text)
    }

    /// Render this template with `ctx`, returning both the rendered text and
    /// any `{% generation %}...{% endgeneration %}` byte spans.
    ///
    /// # Errors
    ///
    /// Returns any runtime or resource-limit [`Error`].
    pub fn render_with_spans(&self, ctx: &Context) -> Result<RenderOutput, Error> {
        self.render_with_spans_and_limits(ctx, self.limits)
    }

    /// Render this template with `ctx` using an explicit per-render [`Limits`] override.
    ///
    /// # Errors
    ///
    /// Returns any runtime or resource-limit [`Error`].
    pub fn render_with_limits(&self, ctx: &Context, limits: Limits) -> Result<String, Error> {
        self.render_with_spans_and_limits(ctx, limits)
            .map(|out| out.text)
    }

    /// Render this template with `ctx` and an explicit per-render [`Limits`]
    /// override, returning both the rendered text and `{% generation %}` byte spans.
    ///
    /// # Errors
    ///
    /// Returns any runtime or resource-limit [`Error`].
    pub fn render_with_spans_and_limits(
        &self,
        ctx: &Context,
        limits: Limits,
    ) -> Result<RenderOutput, Error> {
        vm_render_with_spans(&self.compiled, ctx.as_map(), &limits, self.host.as_ref())
    }
}

/// Per-render template variable and callable context (`Send + Sync`).
///
/// Bindings in a [`Context`] take precedence over [`Environment`] globals and
/// built-in globals, making [`Self::insert_fn`] ideal for per-render hooks such
/// as `strftime_now` bound to a request clock without thread-local state.
#[derive(Debug, Clone, Default)]
pub struct Context {
    values: Map,
}

impl Context {
    /// Create an empty render context.
    #[must_use]
    pub const fn new() -> Self {
        Self { values: Map::new() }
    }

    /// Insert or replace a variable binding in place.
    pub fn insert(&mut self, key: impl Into<Arc<str>>, value: impl Into<Value>) -> &mut Self {
        self.values.insert_str(key, value.into());
        self
    }

    /// Builder-style variant of [`Self::insert`].
    #[must_use]
    pub fn with(mut self, key: impl Into<Arc<str>>, value: impl Into<Value>) -> Self {
        self.insert(key, value);
        self
    }

    /// Insert or replace a per-render callable global function in place.
    pub fn insert_fn<F>(&mut self, name: impl Into<Arc<str>>, func: F) -> &mut Self
    where
        F: Fn(&[Value], &Map) -> Result<Value, Error> + Send + Sync + 'static,
    {
        let key: Arc<str> = name.into();
        let callable = Callable::native(Arc::clone(&key), func);
        self.values.insert_str(key, Value::Callable(callable));
        self
    }

    /// Builder-style variant of [`Self::insert_fn`].
    #[must_use]
    pub fn with_fn<F>(mut self, name: impl Into<Arc<str>>, func: F) -> Self
    where
        F: Fn(&[Value], &Map) -> Result<Value, Error> + Send + Sync + 'static,
    {
        self.insert_fn(name, func);
        self
    }

    /// Look up a binding by string key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.values.get_str(key)
    }

    /// Number of top-level bindings in this context.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether this context has no bindings.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Borrow the underlying insertion-ordered [`Map`].
    #[must_use]
    pub const fn as_map(&self) -> &Map {
        &self.values
    }

    /// Consume this context and return its underlying [`Map`].
    #[must_use]
    pub fn into_map(self) -> Map {
        self.values
    }

    /// Serialize `value` into a [`Value`] using [`Limits::default`] and insert it under `key`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::LimitExceeded`],
    /// [`ErrorKind::Type`], or [`ErrorKind::InvalidOperation`] on
    /// serialization failure.
    #[cfg(feature = "serde")]
    pub fn insert_serialize<T: serde::Serialize + ?Sized>(
        &mut self,
        key: impl Into<Arc<str>>,
        value: &T,
    ) -> Result<&mut Self, Error> {
        let converted = serde_bridge::to_value(value)?;
        self.values.insert_str(key, converted);
        Ok(self)
    }

    /// Serialize `value` under explicit [`Limits`] and insert it under `key`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::LimitExceeded`],
    /// [`ErrorKind::Type`], or [`ErrorKind::InvalidOperation`] on
    /// serialization failure.
    #[cfg(feature = "serde")]
    pub fn insert_serialize_with_limits<T: serde::Serialize + ?Sized>(
        &mut self,
        key: impl Into<Arc<str>>,
        value: &T,
        limits: &Limits,
    ) -> Result<&mut Self, Error> {
        let converted = serde_bridge::to_value_with_limits(value, limits)?;
        self.values.insert_str(key, converted);
        Ok(self)
    }

    /// Builder-style variant of [`Self::insert_serialize`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::LimitExceeded`],
    /// [`ErrorKind::Type`], or [`ErrorKind::InvalidOperation`] on
    /// serialization failure.
    #[cfg(feature = "serde")]
    pub fn with_serialize<T: serde::Serialize + ?Sized>(
        mut self,
        key: impl Into<Arc<str>>,
        value: &T,
    ) -> Result<Self, Error> {
        self.insert_serialize(key, value)?;
        Ok(self)
    }

    /// Build a [`Context`] from a serializable struct or map using [`Limits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Type`] if `value` does not serialize to a mapping,
    /// or [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::LimitExceeded`], or
    /// [`ErrorKind::InvalidOperation`] on serialization failure.
    #[cfg(feature = "serde")]
    pub fn from_serialize<T: serde::Serialize + ?Sized>(value: &T) -> Result<Self, Error> {
        Self::from_serialize_with_limits(value, &Limits::default())
    }

    /// Build a [`Context`] from a serializable struct or map under explicit [`Limits`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Type`] if `value` does not serialize to a mapping,
    /// or [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::LimitExceeded`], or
    /// [`ErrorKind::InvalidOperation`] on serialization failure.
    #[cfg(feature = "serde")]
    pub fn from_serialize_with_limits<T: serde::Serialize + ?Sized>(
        value: &T,
        limits: &Limits,
    ) -> Result<Self, Error> {
        let converted = serde_bridge::to_value_with_limits(value, limits)?;
        match converted {
            Value::Map(shared) => {
                let mut map = Map::new();
                for (k, v) in shared.snapshot_entries() {
                    map.insert(k, v)?;
                }
                Ok(Self { values: map })
            }
            other => Err(Error::new(
                ErrorKind::Type,
                format!(
                    "context must serialize to a mapping, got '{}'",
                    other.kind_name()
                ),
            )),
        }
    }
}

impl From<Map> for Context {
    fn from(values: Map) -> Self {
        Self { values }
    }
}

impl From<Context> for Map {
    fn from(ctx: Context) -> Self {
        ctx.values
    }
}

impl From<Context> for Value {
    fn from(ctx: Context) -> Self {
        Self::map(ctx.values)
    }
}

// Compile-time guarantees that Environment, Template, and Context can be
// shared and rendered concurrently across threads.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Environment>();
    assert_send_sync::<Template>();
    assert_send_sync::<Context>();
};
