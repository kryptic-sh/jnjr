//! Iterative VM instruction dispatch loop.

use std::sync::Arc;

use crate::compiler::Op;
use crate::error::{
    Error,
    ErrorKind,
    Span,
};
use crate::map::Map;
use crate::methods;
use crate::ops;
use crate::value::{
    LoopContext,
    Value,
};
use crate::vm::{
    CallFrame,
    FilterPass,
    LoopFrame,
    LoopSource,
    Vm,
};

impl Vm<'_> {
    /// Execute bytecode iteratively until the root frame returns.
    pub(crate) fn run(&mut self) -> Result<(), Error> {
        while !self.frames.is_empty() {
            let (op, span) = {
                let frame = self.frames.last_mut().expect("checked non-empty");
                let chunk = &self.template.chunks()[frame.chunk_id];
                if frame.ip >= chunk.code.len() {
                    // Implicit return if a chunk ends without an explicit Return.
                    (Op::Return, Span::new(0, 1, 1))
                } else {
                    let ip = frame.ip;
                    frame.ip += 1;
                    (chunk.code[ip], chunk.spans[ip])
                }
            };

            self.consume_fuel(span)?;
            self.step(op, span)?;
        }
        Ok(())
    }

    fn step(&mut self, op: Op, span: Span) -> Result<(), Error> {
        match op {
            Op::LoadConst(idx) => {
                let val = self.current_chunk().constants[idx as usize].to_value();
                self.stack.push(val);
            }
            Op::LoadUndefined => self.stack.push(Value::Undefined),
            Op::Pop => {
                self.pop_stack(span)?;
            }
            Op::Dup => {
                let top = self.stack.last().cloned().ok_or_else(|| {
                    Error::new(ErrorKind::InvalidOperation, "VM stack underflow on Dup")
                        .with_span(span)
                })?;
                self.stack.push(top);
            }
            Op::DupUnder => {
                let len = self.stack.len();
                if len < 2 {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "VM stack underflow on DupUnder",
                    )
                    .with_span(span));
                }
                let top = self.stack[len - 1].clone();
                self.stack.insert(len - 2, top);
            }
            Op::EmitText(idx) => {
                let text = match &self.current_chunk().constants[idx as usize] {
                    crate::compiler::ConstValue::Str(s) => Arc::clone(s),
                    _ => {
                        return Err(Error::new(
                            ErrorKind::InvalidOperation,
                            "EmitText constant is not a string",
                        )
                        .with_span(span));
                    }
                };
                self.write_output(&text, span)?;
            }
            Op::EmitValue => {
                let val = self.pop_stack(span)?;
                self.write_value(&val, span)?;
            }
            Op::LoadVar(idx) => {
                let name = Arc::clone(&self.current_chunk().names[idx as usize]);
                let val = self.load_var(&name);
                self.stack.push(val);
            }
            Op::StoreVar(idx) => {
                let name = Arc::clone(&self.current_chunk().names[idx as usize]);
                let val = self.pop_stack(span)?;
                self.store_var(name, val);
            }
            Op::SetNsAttr { ns, attr } => {
                let ns_name = Arc::clone(&self.current_chunk().names[ns as usize]);
                let attr_name = Arc::clone(&self.current_chunk().names[attr as usize]);
                let val = self.pop_stack(span)?;
                let target = self.load_var(&ns_name);
                match target {
                    Value::Namespace(namespace) => namespace.set(attr_name, val),
                    Value::Undefined => {
                        return Err(Error::new(
                            ErrorKind::Undefined,
                            format!(
                                "cannot assign attribute '{attr_name}' on undefined '{ns_name}'"
                            ),
                        )
                        .with_span(span));
                    }
                    other => {
                        return Err(Error::new(
                            ErrorKind::Type,
                            format!(
                                "cannot assign attribute '{attr_name}' on '{}' object (expected Namespace)",
                                other.kind_name()
                            ),
                        )
                        .with_span(span));
                    }
                }
            }
            Op::PushScope => {
                self.frames
                    .last_mut()
                    .expect("active frame")
                    .scopes
                    .push(Map::new());
            }
            Op::PopScope => {
                let frame = self.frames.last_mut().expect("active frame");
                if frame.scopes.len() <= 1 {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "VM scope stack underflow",
                    )
                    .with_span(span));
                }
                frame.scopes.pop();
            }
            Op::BuildList(count) => {
                let items = self.drain_top(count as usize, span)?;
                self.stack.push(Value::list(items));
            }
            Op::BuildTuple(count) => {
                let items = self.drain_top(count as usize, span)?;
                self.stack.push(Value::tuple(items));
            }
            Op::BuildMap(count) => {
                let pairs = self.drain_top((count as usize) * 2, span)?;
                let mut map = Map::with_capacity(count as usize);
                let mut iter = pairs.into_iter();
                while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                    map.insert(k, v).map_err(|e| e.with_span(span))?;
                }
                self.stack.push(Value::map(map));
            }
            Op::Unpack(count) => {
                let val = self.pop_stack(span)?;
                self.exec_unpack(val, count as usize, span)?;
            }
            Op::UnaryNot => {
                let val = self.pop_stack(span)?;
                self.stack.push(ops::unary_not(&val));
            }
            Op::UnaryNeg => {
                let val = self.pop_stack(span)?;
                let out = ops::unary_neg(&val).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::UnaryPos => {
                let val = self.pop_stack(span)?;
                let out = ops::unary_pos(&val).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::BinConcat => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = ops::concat(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::BinAdd => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = ops::add(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::BinSub => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = ops::sub(&lhs, &rhs).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::BinMul => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = ops::mul(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::BinDiv => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = ops::div(&lhs, &rhs).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::BinFloorDiv => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = ops::floor_div(&lhs, &rhs).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::BinMod => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = if let Some(fmt_str) = lhs.as_str() {
                    self.host
                        .format_printf(fmt_str, &rhs, self.limits)
                        .map_err(|e| e.with_span(span))?
                } else {
                    ops::modulo(&lhs, &rhs).map_err(|e| e.with_span(span))?
                };
                self.stack.push(out);
            }
            Op::BinPow => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let out = ops::pow(&lhs, &rhs).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::CmpEq => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::cmp_eq(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(res));
            }
            Op::CmpNe => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::cmp_ne(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(res));
            }
            Op::CmpLt => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::cmp_lt(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(res));
            }
            Op::CmpLe => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::cmp_le(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(res));
            }
            Op::CmpGt => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::cmp_gt(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(res));
            }
            Op::CmpGe => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::cmp_ge(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(res));
            }
            Op::CmpIn => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::contains(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(res));
            }
            Op::CmpNotIn => {
                let (lhs, rhs) = self.pop_pair(span)?;
                let res = ops::contains(&lhs, &rhs, self.limits).map_err(|e| e.with_span(span))?;
                self.stack.push(Value::Bool(!res));
            }
            Op::GetAttr(idx) => {
                let attr = Arc::clone(&self.current_chunk().names[idx as usize]);
                let obj = self.pop_stack(span)?;
                if obj.is_undefined() {
                    return Err(Error::new(
                        ErrorKind::Undefined,
                        format!("cannot access attribute '{attr}' on undefined value"),
                    )
                    .with_span(span));
                }
                self.stack.push(ops::get_attr(&obj, &attr));
            }
            Op::GetItem => {
                let index = self.pop_stack(span)?;
                let obj = self.pop_stack(span)?;
                let out = ops::get_item(&obj, &index).map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::Slice => {
                let step = self.pop_stack(span)?;
                let stop = self.pop_stack(span)?;
                let start = self.pop_stack(span)?;
                let obj = self.pop_stack(span)?;
                let out = ops::slice_value(&obj, Some(&start), Some(&stop), Some(&step))
                    .map_err(|e| e.with_span(span))?;
                self.stack.push(out);
            }
            Op::Jump(target) => {
                self.frames.last_mut().expect("active frame").ip = target as usize;
            }
            Op::JumpIfFalse(target) => {
                let cond = self.pop_stack(span)?;
                if !cond.is_truthy() {
                    self.frames.last_mut().expect("active frame").ip = target as usize;
                }
            }
            Op::JumpIfFalseOrPop(target) => {
                let is_truthy = self
                    .stack
                    .last()
                    .ok_or_else(|| {
                        Error::new(ErrorKind::InvalidOperation, "VM stack underflow")
                            .with_span(span)
                    })?
                    .is_truthy();
                if !is_truthy {
                    self.frames.last_mut().expect("active frame").ip = target as usize;
                } else {
                    self.stack.pop();
                }
            }
            Op::JumpIfTrueOrPop(target) => {
                let is_truthy = self
                    .stack
                    .last()
                    .ok_or_else(|| {
                        Error::new(ErrorKind::InvalidOperation, "VM stack underflow")
                            .with_span(span)
                    })?
                    .is_truthy();
                if is_truthy {
                    self.frames.last_mut().expect("active frame").ip = target as usize;
                } else {
                    self.stack.pop();
                }
            }
            Op::PushFilterIter => {
                let iterable = self.pop_stack(span)?;
                let source = self.value_to_loop_source(iterable, span)?;
                self.frames
                    .last_mut()
                    .expect("active frame")
                    .filter_passes
                    .push(FilterPass {
                        source,
                        next_idx: 0,
                        current: None,
                        kept: Vec::new(),
                    });
            }
            Op::FilterIterNext(done_target) => {
                let frame = self.frames.last_mut().expect("active frame");
                let pass = frame.filter_passes.last_mut().expect("active filter pass");
                if let Some(item) = pass.source.get(pass.next_idx) {
                    pass.next_idx += 1;
                    pass.current = Some(item.clone());
                    self.stack.push(item);
                } else {
                    frame.ip = done_target as usize;
                }
            }
            Op::FilterIterKeep => {
                let cond = self.pop_stack(span)?;
                let frame = self.frames.last_mut().expect("active frame");
                let pass = frame.filter_passes.last_mut().expect("active filter pass");
                if let Some(item) = pass.current.take() {
                    if cond.is_truthy() {
                        pass.kept.push(item);
                    }
                }
            }
            Op::FinishFilterIter => {
                let pass = self
                    .frames
                    .last_mut()
                    .expect("active frame")
                    .filter_passes
                    .pop()
                    .expect("active filter pass");
                self.stack.push(Value::list(pass.kept));
            }
            Op::PushLoop { recursive_chunk } => {
                let iterable = self.pop_stack(span)?;
                let source = self.value_to_loop_source(iterable, span)?;
                let len = source.len();
                let depth0 = self.frames.last().expect("active frame").recursive_depth0;
                let captured = if recursive_chunk.is_some() {
                    self.capture_locals()
                } else {
                    Arc::from([])
                };
                let ctx =
                    LoopContext::new(len, depth0, recursive_chunk.map(|id| id as usize), captured);
                let frame = self.frames.last_mut().expect("active frame");
                frame.loops.push(LoopFrame {
                    source,
                    next_idx: 0,
                    iterated: false,
                    ctx,
                });
            }
            Op::LoopNext(done_target) => {
                let frame = self.frames.last_mut().expect("active frame");
                let lp = frame.loops.last_mut().expect("active loop frame");
                let idx = lp.next_idx;
                if let Some(item) = lp.source.get(idx) {
                    let previtem = if idx == 0 {
                        Value::Undefined
                    } else {
                        lp.source.get(idx - 1).unwrap_or(Value::Undefined)
                    };
                    let nextitem = lp.source.get(idx + 1).unwrap_or(Value::Undefined);
                    lp.ctx.set_iteration(idx, previtem, nextitem);
                    lp.next_idx = idx + 1;
                    lp.iterated = true;
                    let loop_val = Value::Loop(lp.ctx.clone());
                    let mut iter_scope = Map::new();
                    iter_scope.insert_str("loop", loop_val);
                    frame.scopes.push(iter_scope);
                    self.stack.push(item);
                } else {
                    frame.ip = done_target as usize;
                }
            }
            Op::JumpIfLoopIterated(target) => {
                let frame = self.frames.last_mut().expect("active frame");
                let iterated = frame.loops.last().expect("active loop frame").iterated;
                if iterated {
                    frame.ip = target as usize;
                }
            }
            Op::PopLoop => {
                let frame = self.frames.last_mut().expect("active frame");
                frame.loops.pop();
            }
            Op::RunRecursiveLoop(chunk_id) => {
                self.limits
                    .check_call_depth(self.frames.len())
                    .map_err(|e| e.with_span(span))?;
                let captured = self.capture_locals();
                let mut base_scope = Map::new();
                for (k, v) in captured.iter() {
                    base_scope.insert_str(Arc::clone(k), v.clone());
                }
                self.frames.push(CallFrame {
                    chunk_id: chunk_id as usize,
                    ip: 0,
                    scopes: vec![base_scope],
                    loops: Vec::new(),
                    filter_passes: Vec::new(),
                    capture_output: false,
                    recursive_depth0: 0,
                });
            }
            Op::Call { arg_spec_idx } => {
                let chunk = self.current_chunk();
                let spec = &chunk.arg_specs[arg_spec_idx as usize];
                let names = &chunk.names;
                let (pos, kw) = self.pop_call_args(spec, names, span)?;
                let callee = self.pop_stack(span)?;
                self.invoke_callable(callee, pos, kw, None, span)?;
            }
            Op::CallMethod {
                method_name,
                arg_spec_idx,
            } => {
                let chunk = self.current_chunk();
                let method = Arc::clone(&chunk.names[method_name as usize]);
                let spec = &chunk.arg_specs[arg_spec_idx as usize];
                let names = &chunk.names;
                let (pos, kw) = self.pop_call_args(spec, names, span)?;
                let receiver = self.pop_stack(span)?;
                self.exec_call_method(receiver, &method, pos, kw, span)?;
            }
            Op::ApplyFilter {
                filter_name,
                arg_spec_idx,
            } => {
                let chunk = self.current_chunk();
                let name = Arc::clone(&chunk.names[filter_name as usize]);
                let spec = &chunk.arg_specs[arg_spec_idx as usize];
                let names = &chunk.names;
                let (pos, kw) = self.pop_call_args(spec, names, span)?;
                let input = self.pop_stack(span)?;
                let result = self
                    .host
                    .call_filter(&name, input, &pos, &kw, self.limits)
                    .map_err(|e| e.with_span(span))?;
                self.stack.push(result);
            }
            Op::ApplyTest {
                test_name,
                arg_spec_idx,
                negated,
            } => {
                let chunk = self.current_chunk();
                let name = Arc::clone(&chunk.names[test_name as usize]);
                let spec = &chunk.arg_specs[arg_spec_idx as usize];
                let names = &chunk.names;
                let (pos, kw) = self.pop_call_args(spec, names, span)?;
                let input = self.pop_stack(span)?;
                let passed = self
                    .host
                    .call_test(&name, &input, &pos, &kw, self.limits)
                    .map_err(|e| e.with_span(span))?;
                self.stack
                    .push(Value::Bool(if negated { !passed } else { passed }));
            }
            Op::MakeMacro {
                macro_idx,
                num_defaults,
            } => {
                let def = self.current_chunk().macros[macro_idx as usize].clone();
                let val = self.build_macro_value(&def, num_defaults, span)?;
                self.stack.push(val);
            }
            Op::CallWithCaller {
                caller_macro_idx,
                num_caller_defaults,
                arg_spec_idx,
            } => {
                let chunk = self.current_chunk();
                let caller_def = chunk.macros[caller_macro_idx as usize].clone();
                let spec = &chunk.arg_specs[arg_spec_idx as usize];
                let names = &chunk.names;
                let caller_val = self.build_macro_value(&caller_def, num_caller_defaults, span)?;
                let (pos, kw) = self.pop_call_args(spec, names, span)?;
                let callee = self.pop_stack(span)?;
                self.invoke_callable(callee, pos, kw, Some(caller_val), span)?;
            }
            Op::PushCapture => {
                self.output_stack.push(String::new());
            }
            Op::PopCapture => {
                let captured = self.output_stack.pop().ok_or_else(|| {
                    Error::new(
                        ErrorKind::InvalidOperation,
                        "VM output capture stack underflow",
                    )
                    .with_span(span)
                })?;
                self.stack.push(Value::str(captured));
            }
            Op::EnterGeneration => {
                self.frames
                    .last_mut()
                    .expect("active frame")
                    .scopes
                    .push(Map::new());
                // Record top-level output start offset when rendering directly to the root output.
                let start = if self.output_stack.len() == 1 {
                    Some(self.output_stack[0].len())
                } else {
                    None
                };
                self.generation_starts.push(start);
            }
            Op::ExitGeneration => {
                let frame = self.frames.last_mut().expect("active frame");
                if frame.scopes.len() <= 1 {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "VM scope stack underflow on ExitGeneration",
                    )
                    .with_span(span));
                }
                frame.scopes.pop();
                if let Some(Some(start)) = self.generation_starts.pop() {
                    if self.output_stack.len() == 1 {
                        let end = self.output_stack[0].len();
                        self.generation_spans.push(start..end);
                    }
                }
            }
            Op::Return => {
                let finished = self.frames.pop().expect("active frame");
                if finished.capture_output {
                    let captured = self.output_stack.pop().unwrap_or_default();
                    self.stack.push(Value::str(captured));
                }
            }
        }
        Ok(())
    }

    fn exec_call_method(
        &mut self,
        receiver: Value,
        method: &str,
        pos: Vec<Value>,
        kw: Map,
        span: Span,
    ) -> Result<(), Error> {
        match &receiver {
            Value::Loop(loop_ctx) => match method {
                "cycle" => {
                    if !kw.is_empty() {
                        return Err(Error::new(
                            ErrorKind::Type,
                            "loop.cycle() does not accept keyword arguments",
                        )
                        .with_span(span));
                    }
                    let val = loop_ctx.cycle(&pos).map_err(|e| e.with_span(span))?;
                    self.stack.push(val);
                    return Ok(());
                }
                "changed" => {
                    if !kw.is_empty() {
                        return Err(Error::new(
                            ErrorKind::Type,
                            "loop.changed() does not accept keyword arguments",
                        )
                        .with_span(span));
                    }
                    let changed = loop_ctx
                        .changed(&pos, self.limits.max_nesting_depth)
                        .map_err(|e| e.with_span(span))?;
                    self.stack.push(Value::Bool(changed));
                    return Ok(());
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!("'LoopContext' object has no method '{method}'"),
                    )
                    .with_span(span));
                }
            },
            Value::Namespace(ns) => {
                if let Some(attr_val) = ns.get(method) {
                    return self.invoke_callable(attr_val, pos, kw, None, span);
                }
            }
            _ => {}
        }

        if let Some(result) =
            methods::call_builtin_method(&receiver, method, &pos, &kw, self.limits, self.host)
        {
            self.stack.push(result.map_err(|e| e.with_span(span))?);
            return Ok(());
        }

        if let Value::Map(map) = &receiver {
            if let Some(attr_val) = map.lock().get_str(method).cloned() {
                if matches!(attr_val, Value::Callable(_) | Value::Loop(_)) {
                    return self.invoke_callable(attr_val, pos, kw, None, span);
                }
            }
        }

        let result = self
            .host
            .call_method(&receiver, method, &pos, &kw, self.limits)
            .map_err(|e| e.with_span(span))?;
        self.stack.push(result);
        Ok(())
    }

    fn exec_unpack(&mut self, value: Value, expected: usize, span: Span) -> Result<(), Error> {
        let source = self.value_to_loop_source(value, span)?;
        let items = match source {
            LoopSource::Items(items) => items,
            LoopSource::Range(r) => {
                let len = r.len_u128();
                if len != expected as u128 {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!("cannot unpack sequence of length {len} into {expected} values"),
                    )
                    .with_span(span));
                }
                let mut out = Vec::with_capacity(expected);
                for i in 0..expected {
                    if let Some(v) = ops::range_get(&r, i as i128) {
                        out.push(Value::Int(v));
                    }
                }
                out
            }
        };
        if items.len() != expected {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!(
                    "cannot unpack sequence of length {} into {expected} values",
                    items.len()
                ),
            )
            .with_span(span));
        }
        // Push in reverse so subsequent StoreVar instructions pop in declaration order.
        for item in items.into_iter().rev() {
            self.stack.push(item);
        }
        Ok(())
    }

    fn pop_pair(&mut self, span: Span) -> Result<(Value, Value), Error> {
        let rhs = self.pop_stack(span)?;
        let lhs = self.pop_stack(span)?;
        Ok((lhs, rhs))
    }

    fn drain_top(&mut self, count: usize, span: Span) -> Result<Vec<Value>, Error> {
        if self.stack.len() < count {
            return Err(
                Error::new(ErrorKind::InvalidOperation, "VM value stack underflow").with_span(span),
            );
        }
        let start = self.stack.len() - count;
        Ok(self.stack.drain(start..).collect())
    }
}
