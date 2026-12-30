//! Iterative, fuel-bounded stack VM for executing [`CompiledTemplate`] bytecode.

mod exec;
#[cfg(test)]
mod tests;

use std::ops::Range as StdRange;
use std::sync::Arc;

use crate::compiler::{
    ArgKind,
    ArgSpec,
    Chunk,
    CompiledTemplate,
    MacroDef,
};
use crate::error::{
    Error,
    ErrorKind,
    Span,
};
use crate::filters;
use crate::format;
use crate::globals;
use crate::limits::Limits;
use crate::map::Map;
use crate::methods;
use crate::ops;
use crate::pystr::py_str_with_limit;
use crate::tests as builtin_tests;
use crate::value::{
    Callable,
    LoopContext,
    Range,
    Value,
};

/// Extensibility hook for filters, tests, globals, value methods, and `%`
/// printf formatting.
///
/// Built-in implementations are provided by later engine layers (methods,
/// filters, tests, globals, printf) and custom host environments without
/// modifying the VM loop.
pub trait Host {
    /// Resolve a global variable name when not found in template scopes or the
    /// render context.
    fn get_global(&self, name: &str) -> Option<Value> {
        let _ = name;
        None
    }

    /// Apply a Jinja2 filter (`value | name(args...)`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if the filter is unknown, or
    /// any error produced by the filter.
    fn call_filter(
        &self,
        name: &str,
        value: Value,
        args: &[Value],
        kwargs: &Map,
        limits: &Limits,
    ) -> Result<Value, Error> {
        let _ = (value, args, kwargs, limits);
        Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("unknown filter '{name}'"),
        ))
    }

    /// Apply a Jinja2 test (`value is [not] name(args...)`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if the test is unknown, or any
    /// error produced by the test.
    fn call_test(
        &self,
        name: &str,
        value: &Value,
        args: &[Value],
        kwargs: &Map,
        limits: &Limits,
    ) -> Result<bool, Error> {
        let _ = (value, args, kwargs, limits);
        Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("unknown test '{name}'"),
        ))
    }

    /// Whether a filter named `name` is registered on this host (used by `is filter`).
    fn has_filter(&self, name: &str) -> bool {
        let _ = name;
        false
    }

    /// Whether a test named `name` is registered on this host (used by `is test`).
    fn has_test(&self, name: &str) -> bool {
        let _ = name;
        false
    }

    /// Invoke a method on a runtime value (`receiver.method(args...)`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if the method does not exist on
    /// `receiver`, or any error produced by the method.
    fn call_method(
        &self,
        receiver: &Value,
        method: &str,
        args: &[Value],
        kwargs: &Map,
        limits: &Limits,
    ) -> Result<Value, Error> {
        let _ = (args, kwargs, limits);
        Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("'{}' object has no method '{method}'", receiver.kind_name()),
        ))
    }

    /// Format a string using the Python printf `%` operator (`format_str % rhs`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if string `%` formatting is not
    /// installed on this host, or any formatting error.
    fn format_printf(
        &self,
        format_str: &str,
        rhs: &Value,
        limits: &Limits,
    ) -> Result<Value, Error> {
        let _ = (format_str, rhs, limits);
        Err(Error::new(
            ErrorKind::InvalidOperation,
            "string '%' formatting is not configured on this host",
        ))
    }

    /// Format a string using Python `str.format(*args, **kwargs)`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if `str.format` is not installed
    /// on this host, or any formatting error.
    fn format_str(
        &self,
        format_str: &str,
        args: &[Value],
        kwargs: &Map,
        limits: &Limits,
    ) -> Result<Value, Error> {
        let _ = (format_str, args, kwargs, limits);
        Err(Error::new(
            ErrorKind::InvalidOperation,
            "str.format() is not configured on this host",
        ))
    }
}

/// Default [`Host`] providing all built-in Jinja2 filters, tests, and globals.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultHost;

impl Host for DefaultHost {
    fn get_global(&self, name: &str) -> Option<Value> {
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
        filters::has_builtin_filter(name)
    }

    fn has_test(&self, name: &str) -> bool {
        builtin_tests::has_builtin_test(name)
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

/// Rendered template text paired with any `{% generation %}...{% endgeneration %}`
/// byte ranges in `text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderOutput {
    /// Final rendered UTF-8 text.
    pub text: String,
    /// Byte ranges in [`Self::text`] emitted inside top-level `{% generation %}` blocks.
    pub generation_spans: Vec<StdRange<usize>>,
}

/// Execute a [`CompiledTemplate`] and return its rendered text.
///
/// # Errors
///
/// Returns runtime errors such as [`ErrorKind::OutOfFuel`],
/// [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::OutputLimitExceeded`],
/// [`ErrorKind::ZeroDivision`], [`ErrorKind::Type`], or [`ErrorKind::Raised`].
pub fn render(
    template: &CompiledTemplate,
    context: &Map,
    limits: &Limits,
    host: &dyn Host,
) -> Result<String, Error> {
    render_with_spans(template, context, limits, host).map(|out| out.text)
}

/// Execute a [`CompiledTemplate`] and return both rendered text and
/// `{% generation %}` byte spans.
///
/// # Errors
///
/// Returns any runtime or resource-limit error encountered during execution.
pub fn render_with_spans(
    template: &CompiledTemplate,
    context: &Map,
    limits: &Limits,
    host: &dyn Host,
) -> Result<RenderOutput, Error> {
    let mut vm = Vm::new(template, context, limits, host);
    vm.run()?;
    let text = vm.output_stack.pop().unwrap_or_default();
    Ok(RenderOutput {
        text,
        generation_spans: vm.generation_spans,
    })
}

pub(crate) enum LoopSource {
    Items(Vec<Value>),
    Range(Range),
}

impl LoopSource {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Items(items) => items.len(),
            Self::Range(r) => usize::try_from(r.len_u128()).unwrap_or(usize::MAX),
        }
    }

    pub(crate) fn get(&self, idx: usize) -> Option<Value> {
        match self {
            Self::Items(items) => items.get(idx).cloned(),
            Self::Range(r) => ops::range_get(r, idx as i128).map(Value::Int),
        }
    }
}

pub(crate) struct FilterPass {
    pub(crate) source: LoopSource,
    pub(crate) next_idx: usize,
    pub(crate) current: Option<Value>,
    pub(crate) kept: Vec<Value>,
}

pub(crate) struct LoopFrame {
    pub(crate) source: LoopSource,
    pub(crate) next_idx: usize,
    pub(crate) iterated: bool,
    pub(crate) ctx: LoopContext,
}

pub(crate) struct CallFrame {
    pub(crate) chunk_id: usize,
    pub(crate) ip: usize,
    pub(crate) scopes: Vec<Map>,
    pub(crate) loops: Vec<LoopFrame>,
    pub(crate) filter_passes: Vec<FilterPass>,
    /// Whether returning from this frame pops a capture buffer and pushes it as a `Value::Str`.
    pub(crate) capture_output: bool,
    /// `loop.depth0` for a recursive loop chunk (0 at top-level).
    pub(crate) recursive_depth0: usize,
}

pub(crate) struct Vm<'a> {
    pub(crate) template: &'a CompiledTemplate,
    pub(crate) context: &'a Map,
    pub(crate) limits: &'a Limits,
    pub(crate) host: &'a dyn Host,
    pub(crate) fuel_remaining: u64,
    pub(crate) stack: Vec<Value>,
    pub(crate) frames: Vec<CallFrame>,
    pub(crate) output_stack: Vec<String>,
    pub(crate) generation_starts: Vec<Option<usize>>,
    pub(crate) generation_spans: Vec<StdRange<usize>>,
}

impl<'a> Vm<'a> {
    fn new(
        template: &'a CompiledTemplate,
        context: &'a Map,
        limits: &'a Limits,
        host: &'a dyn Host,
    ) -> Self {
        let root_frame = CallFrame {
            chunk_id: 0,
            ip: 0,
            scopes: vec![Map::new()],
            loops: Vec::new(),
            filter_passes: Vec::new(),
            capture_output: false,
            recursive_depth0: 0,
        };
        Self {
            template,
            context,
            limits,
            host,
            fuel_remaining: limits.max_fuel,
            stack: Vec::with_capacity(64),
            frames: vec![root_frame],
            output_stack: vec![String::new()],
            generation_starts: Vec::new(),
            generation_spans: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn consume_fuel(&mut self, span: Span) -> Result<(), Error> {
        if self.fuel_remaining == 0 {
            return Err(Error::new(
                ErrorKind::OutOfFuel,
                format!(
                    "template execution exceeded fuel budget of {} instructions",
                    self.limits.max_fuel
                ),
            )
            .with_span(span));
        }
        self.fuel_remaining -= 1;
        Ok(())
    }

    #[inline]
    pub(crate) fn pop_stack(&mut self, span: Span) -> Result<Value, Error> {
        self.stack.pop().ok_or_else(|| {
            Error::new(ErrorKind::InvalidOperation, "VM value stack underflow").with_span(span)
        })
    }

    #[inline]
    pub(crate) fn current_chunk(&self) -> &'a Chunk {
        let frame = self.frames.last().expect("VM always has an active frame");
        &self.template.chunks()[frame.chunk_id]
    }

    pub(crate) fn write_output(&mut self, text: &str, span: Span) -> Result<(), Error> {
        let buf = self
            .output_stack
            .last_mut()
            .expect("VM always has an active output buffer");
        let new_len = buf.len().checked_add(text.len()).ok_or_else(|| {
            Error::new(ErrorKind::OutputLimitExceeded, "output size overflow").with_span(span)
        })?;
        self.limits
            .check_output_bytes(new_len)
            .map_err(|e| e.with_span(span))?;
        buf.push_str(text);
        Ok(())
    }

    pub(crate) fn write_value(&mut self, val: &Value, span: Span) -> Result<(), Error> {
        match val {
            Value::Undefined => Ok(()),
            Value::Str(s) => self.write_output(s.as_str(), span),
            other => {
                let text = py_str_with_limit(other, self.limits.max_nesting_depth)
                    .map_err(|e| e.with_span(span))?;
                self.write_output(&text, span)
            }
        }
    }

    pub(crate) fn load_var(&self, name: &str) -> Value {
        let frame = self.frames.last().expect("VM always has an active frame");
        // 1. Innermost to outermost lexical scopes in the current frame.
        for scope in frame.scopes.iter().rev() {
            if let Some(val) = scope.get_str(name) {
                return val.clone();
            }
        }
        // 2. Template root scope (top-level `{% set %}` and `{% macro %}` definitions),
        //    so macros can call themselves recursively and call sibling macros.
        if self.frames.len() > 1 {
            if let Some(root_scope) = self.frames[0].scopes.first() {
                if let Some(val) = root_scope.get_str(name) {
                    return val.clone();
                }
            }
        }
        // 3. Caller-provided render context.
        if let Some(val) = self.context.get_str(name) {
            return val.clone();
        }
        // 4. Host globals.
        if let Some(val) = self.host.get_global(name) {
            return val;
        }
        Value::Undefined
    }

    pub(crate) fn store_var(&mut self, name: Arc<str>, value: Value) {
        let frame = self
            .frames
            .last_mut()
            .expect("VM always has an active frame");
        let scope = frame
            .scopes
            .last_mut()
            .expect("frame always has at least one scope");
        scope.insert_str(name, value);
    }

    /// Snapshot visible non-root lexical bindings for closures (`{% call %}` bodies
    /// and recursive loops).
    pub(crate) fn capture_locals(&self) -> Arc<[(Arc<str>, Value)]> {
        let frame = self.frames.last().expect("VM always has an active frame");
        let start_idx = if self.frames.len() == 1 { 1 } else { 0 };
        if frame.scopes.len() <= start_idx {
            return Arc::from([]);
        }
        let mut merged = Map::new();
        for scope in &frame.scopes[start_idx..] {
            for (k, v) in scope.iter() {
                if let Some(key_str) = k.as_str() {
                    merged.insert_str(key_str, v.clone());
                }
            }
        }
        let pairs: Vec<(Arc<str>, Value)> = merged
            .into_iter()
            .filter_map(|(k, v)| k.as_str().map(|s| (Arc::from(s), v)))
            .collect();
        Arc::from(pairs)
    }

    /// Convert a runtime [`Value`] into a [`LoopSource`] for `for` loops.
    pub(crate) fn value_to_loop_source(
        &mut self,
        value: Value,
        span: Span,
    ) -> Result<LoopSource, Error> {
        match value {
            Value::Undefined => Ok(LoopSource::Items(Vec::new())),
            Value::Range(r) => Ok(LoopSource::Range(r)),
            Value::List(list) => Ok(LoopSource::Items(list.snapshot())),
            Value::Tuple(items) => Ok(LoopSource::Items(items.to_vec())),
            Value::GroupTuple(group) => Ok(LoopSource::Items(group.as_slice().to_vec())),
            Value::Str(s) => {
                let items = s
                    .as_str()
                    .chars()
                    .map(|c| {
                        let mut buf = [0_u8; 4];
                        let txt = c.encode_utf8(&mut buf);
                        if s.is_safe() {
                            Value::safe_str(txt)
                        } else {
                            Value::str(txt)
                        }
                    })
                    .collect();
                Ok(LoopSource::Items(items))
            }
            Value::Bytes(bytes) => {
                let items = bytes.iter().map(|&b| Value::Int(i128::from(b))).collect();
                Ok(LoopSource::Items(items))
            }
            Value::Map(map) => {
                // Python/Jinja2 iterates dictionary keys in insertion order.
                let items = map.lock().keys().cloned().collect();
                Ok(LoopSource::Items(items))
            }
            Value::Iterator(iter) => {
                let mut items = Vec::new();
                while let Some(item) = iter.next_item().map_err(|e| e.with_span(span))? {
                    self.consume_fuel(span)?;
                    items.push(item);
                }
                Ok(LoopSource::Items(items))
            }
            other => Err(Error::new(
                ErrorKind::Type,
                format!("'{}' object is not iterable", other.kind_name()),
            )
            .with_span(span)),
        }
    }

    /// Pop and unpack call arguments according to `spec`.
    pub(crate) fn pop_call_args(
        &mut self,
        spec: &ArgSpec,
        names: &[Arc<str>],
        span: Span,
    ) -> Result<(Vec<Value>, Map), Error> {
        let count = spec.args.len();
        if self.stack.len() < count {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "VM stack underflow in call args",
            )
            .with_span(span));
        }
        let start = self.stack.len() - count;
        let raw_values: Vec<Value> = self.stack.drain(start..).collect();
        let mut pos = Vec::new();
        let mut kwargs = Map::new();

        for (kind, val) in spec.args.iter().zip(raw_values) {
            match *kind {
                ArgKind::Positional => pos.push(val),
                ArgKind::Keyword(name_idx) => {
                    let key = &names[name_idx as usize];
                    if kwargs.get_str(key).is_some() {
                        return Err(Error::new(
                            ErrorKind::Type,
                            format!("got multiple values for keyword argument '{key}'"),
                        )
                        .with_span(span));
                    }
                    kwargs.insert_str(Arc::clone(key), val);
                }
                ArgKind::StarArgs => {
                    let source = self.value_to_loop_source(val, span)?;
                    match source {
                        LoopSource::Items(items) => pos.extend(items),
                        LoopSource::Range(r) => {
                            let len = r.len_u128();
                            let len_usize = usize::try_from(len).map_err(|_| {
                                Error::new(
                                    ErrorKind::LimitExceeded,
                                    "star-arg range exceeds platform limit",
                                )
                                .with_span(span)
                            })?;
                            for i in 0..len_usize {
                                self.consume_fuel(span)?;
                                if let Some(v) = ops::range_get(&r, i as i128) {
                                    pos.push(Value::Int(v));
                                }
                            }
                        }
                    }
                }
                ArgKind::KwArgs => {
                    let entries = match val {
                        Value::Map(map) => map.snapshot_entries(),
                        other => {
                            return Err(Error::new(
                                ErrorKind::Type,
                                format!(
                                    "argument after ** must be a mapping, not '{}'",
                                    other.kind_name()
                                ),
                            )
                            .with_span(span));
                        }
                    };
                    for (k, v) in entries {
                        let Some(key_str) = k.as_str() else {
                            return Err(Error::new(
                                ErrorKind::Type,
                                format!("keywords must be strings, not '{}'", k.kind_name()),
                            )
                            .with_span(span));
                        };
                        if kwargs.get_str(key_str).is_some() {
                            return Err(Error::new(
                                ErrorKind::Type,
                                format!("got multiple values for keyword argument '{key_str}'"),
                            )
                            .with_span(span));
                        }
                        kwargs.insert_str(key_str, v);
                    }
                }
            }
        }
        Ok((pos, kwargs))
    }

    /// Pop `num_defaults` values from the stack and construct a macro [`Value`].
    pub(crate) fn build_macro_value(
        &mut self,
        def: &MacroDef,
        num_defaults: u32,
        span: Span,
    ) -> Result<Value, Error> {
        let n = num_defaults as usize;
        if self.stack.len() < n {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "VM stack underflow building macro defaults",
            )
            .with_span(span));
        }
        let start = self.stack.len() - n;
        let mut raw_defaults = self.stack.drain(start..);
        let mut aligned = Vec::with_capacity(def.params.len());
        for param in &def.params {
            if param.has_default {
                aligned.push(raw_defaults.next());
            } else {
                aligned.push(None);
            }
        }
        drop(raw_defaults);
        let captured = if def.capture_locals {
            self.capture_locals()
        } else {
            Arc::from([])
        };
        Ok(Value::Callable(Callable::macro_def(
            Arc::clone(&def.name),
            def.chunk_id,
            Arc::from(aligned),
            captured,
        )))
    }

    /// Invoke any callable value (`Callable::Native`, `Callable::Macro`, or recursive `Value::Loop`).
    pub(crate) fn invoke_callable(
        &mut self,
        callee: Value,
        pos_args: Vec<Value>,
        kw_args: Map,
        caller: Option<Value>,
        span: Span,
    ) -> Result<(), Error> {
        match callee {
            Value::Callable(Callable::Native { func, .. }) => {
                let mut kw = kw_args;
                if let Some(c) = caller {
                    kw.insert_str("caller", c);
                }
                let result = func(&pos_args, &kw).map_err(|e| e.with_span(span))?;
                self.stack.push(result);
                Ok(())
            }
            Value::Callable(Callable::Macro {
                name,
                chunk_id,
                defaults,
                captured,
            }) => self.push_macro_frame(
                &name, chunk_id, &defaults, &captured, pos_args, kw_args, caller, span,
            ),
            Value::Callable(Callable::BoundMethod { receiver, method }) => {
                let mut kw = kw_args;
                if let Some(c) = caller {
                    kw.insert_str("caller", c);
                }
                let result = methods::call_builtin_method(
                    &receiver,
                    &method,
                    &pos_args,
                    &kw,
                    self.limits,
                    self.host,
                )
                .unwrap_or_else(|| {
                    Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!("'{}' object has no method '{method}'", receiver.kind_name()),
                    ))
                })
                .map_err(|e| e.with_span(span))?;
                self.stack.push(result);
                Ok(())
            }
            Value::Callable(Callable::BuiltinGlobal { name }) => {
                let mut kw = kw_args;
                if let Some(c) = caller {
                    kw.insert_str("caller", c);
                }
                let result = globals::call_builtin_global(&name, &pos_args, &kw, self.limits)
                    .unwrap_or_else(|| {
                        Err(Error::new(
                            ErrorKind::InvalidOperation,
                            format!("unknown built-in global '{name}'"),
                        ))
                    })
                    .map_err(|e| e.with_span(span))?;
                self.stack.push(result);
                Ok(())
            }
            Value::Loop(loop_ctx) => {
                let Some((chunk_id, next_depth0, captured)) = loop_ctx.recursive_target() else {
                    return Err(Error::new(
                        ErrorKind::Type,
                        "'LoopContext' object is not callable (loop is not declared recursive)",
                    )
                    .with_span(span));
                };
                if pos_args.len() != 1 || !kw_args.is_empty() {
                    return Err(Error::new(
                        ErrorKind::Type,
                        format!(
                            "recursive loop() takes exactly 1 positional argument ({} given)",
                            pos_args.len()
                        ),
                    )
                    .with_span(span));
                }
                self.limits
                    .check_call_depth(self.frames.len())
                    .map_err(|e| e.with_span(span))?;
                let mut base_scope = Map::new();
                for (k, v) in captured.iter() {
                    base_scope.insert_str(Arc::clone(k), v.clone());
                }
                self.stack.push(
                    pos_args
                        .into_iter()
                        .next()
                        .expect("checked pos_args.len() == 1"),
                );
                self.output_stack.push(String::new());
                self.frames.push(CallFrame {
                    chunk_id,
                    ip: 0,
                    scopes: vec![base_scope],
                    loops: Vec::new(),
                    filter_passes: Vec::new(),
                    capture_output: true,
                    recursive_depth0: next_depth0,
                });
                Ok(())
            }
            other => Err(Error::new(
                ErrorKind::Type,
                format!("'{}' object is not callable", other.kind_name()),
            )
            .with_span(span)),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "binds macro parameters, defaults, captured locals, varargs, kwargs, and caller"
    )]
    fn push_macro_frame(
        &mut self,
        name: &str,
        chunk_id: usize,
        defaults: &[Option<Value>],
        captured: &[(Arc<str>, Value)],
        pos_args: Vec<Value>,
        kw_args: Map,
        caller: Option<Value>,
        span: Span,
    ) -> Result<(), Error> {
        self.limits
            .check_call_depth(self.frames.len())
            .map_err(|e| e.with_span(span))?;

        let param_names = self.find_macro_param_names(chunk_id);
        let mut scope = Map::new();
        for (k, v) in captured {
            scope.insert_str(Arc::clone(k), v.clone());
        }

        let mut bound = vec![false; param_names.len()];
        let mut varargs = Vec::new();
        for (i, val) in pos_args.into_iter().enumerate() {
            if i < param_names.len() {
                scope.insert_str(Arc::clone(&param_names[i]), val);
                bound[i] = true;
            } else {
                varargs.push(val);
            }
        }

        let mut extra_kwargs = Map::new();
        let mut caller_val = caller;
        for (k, v) in kw_args {
            if let Some(key_str) = k.as_str() {
                if let Some(idx) = param_names.iter().position(|p| p.as_ref() == key_str) {
                    if bound[idx] {
                        return Err(Error::new(
                            ErrorKind::Type,
                            format!("macro '{name}' got multiple values for argument '{key_str}'"),
                        )
                        .with_span(span));
                    }
                    scope.insert_str(Arc::clone(&param_names[idx]), v);
                    bound[idx] = true;
                } else if key_str == "caller" && caller_val.is_none() {
                    caller_val = Some(v);
                } else {
                    extra_kwargs.insert_str(key_str, v);
                }
            }
        }

        for (i, param_name) in param_names.iter().enumerate() {
            if !bound[i] {
                let default_val = defaults
                    .get(i)
                    .and_then(|d| d.clone())
                    .unwrap_or(Value::Undefined);
                scope.insert_str(Arc::clone(param_name), default_val);
            }
        }

        if !param_names.iter().any(|p| p.as_ref() == "varargs") {
            scope.insert_str("varargs", Value::tuple(varargs));
        }
        if !param_names.iter().any(|p| p.as_ref() == "kwargs") {
            scope.insert_str("kwargs", Value::map(extra_kwargs));
        }
        if let Some(c) = caller_val {
            scope.insert_str("caller", c);
        }

        self.output_stack.push(String::new());
        self.frames.push(CallFrame {
            chunk_id,
            ip: 0,
            scopes: vec![scope],
            loops: Vec::new(),
            filter_passes: Vec::new(),
            capture_output: true,
            recursive_depth0: 0,
        });
        Ok(())
    }

    fn find_macro_param_names(&self, target_chunk_id: usize) -> Vec<Arc<str>> {
        for chunk in self.template.chunks() {
            for def in &chunk.macros {
                if def.chunk_id == target_chunk_id {
                    return def.params.iter().map(|p| Arc::clone(&p.name)).collect();
                }
            }
        }
        Vec::new()
    }
}
