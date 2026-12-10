"""vllm-ascend 算子（Python @triton.jit + C++ CANN）-> 测试用例静态映射。

整合 triton_test_map.py 的全部算子查找能力，供 test_selector 的 vllm_ascend 适配器使用，
替代「csrc 变更即跑全量」的粗粒度策略。

两条算子链路：

  Python 侧  @triton.jit 算子
    -> AST 静态索引（符号表 + 调用图，含 self/cls/实例/工厂方法/custom_op 等间接调用）
    -> 变更行归属函数 -> 正向 BFS 找算子 -> 反向 BFS 找测试

  C++ 侧    csrc CANN 算子
    -> ops.impl 注册名（torch_binding.cpp）
    -> 算子目录/文件名/实现符号归因
    -> torch.ops._C_ascend.<op> 调用点 ∪ 文件名约定 test_<op>.py

Python 侧归属规则（与 triton_test_map.py 一致）：
1. 变更行落入算子本体 -> 直接命中；
2. 变更行落入非算子函数（包装函数）-> 沿调用图正向找出它启动的算子；
3. 变更行落在模块级 -> 文件级兜底，取该文件全部算子。

仅依赖标准库，可独立调用：
    python -m test_selector.operators.vllm_operator_map --repo-root /path/to/vllm-ascend
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SOURCE_ROOT = Path("vllm_ascend")
TEST_ROOT = Path("tests/e2e/pull_request/two_card/ops")
CSRC_ROOT = Path("csrc")
PRECOMPILED_ATTRIBUTES = {"_compiled"}

#: C++ 侧算子注册点：TORCH_LIBRARY_EXPAND(CONCAT(_C, _ascend), ops) 的 ops.def/ops.impl
_CPP_OP_RE = re.compile(r'ops\.impl\(\s*"([A-Za-z0-9_]+)"')
#: 实现符号：&<ns>::<symbol>，命名空间可能是 vllm_ascend / ascend_kernel / meta 等。
#: 显式排除 meta:: —— torch_binding_meta.cpp 只注册 shape 推导桩，无 kernel 实现。
_CPP_IMPL_SYMBOL_RE = re.compile(
    r'ops\.impl\(\s*"([A-Za-z0-9_]+)"[^;]*?&(?:[A-Za-z_][A-Za-z0-9_]*::)+(?!(?:meta)::)([A-Za-z_][A-Za-z0-9_]*)\s*\)'
)

from .vllm_cpp_operator_map import CppOperatorIndex

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class Ref:
    kind: str
    target: str


@dataclass
class Module:
    name: str
    path: Path
    tree: ast.Module


@dataclass
class Symbol:
    key: str
    module: str
    qualname: str
    path: Path
    node: ast.AST
    kind: str
    parent_scope: str
    class_key: str | None = None
    is_test: bool = False


class CallCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: list[ast.Call] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return


class ReturnCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.returns: list[ast.Return] = []

    def visit_Return(self, node: ast.Return) -> None:
        self.returns.append(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return


class StaticIndex:
    def __init__(self, repo_root: Path, source_root: Path = SOURCE_ROOT) -> None:
        self.repo_root = repo_root
        self.source_root = repo_root / source_root
        self.test_root = repo_root / TEST_ROOT
        self.modules: dict[str, Module] = {}
        self.symbols: dict[str, Symbol] = {}
        self.imports: dict[str, dict[str, Ref]] = {}
        self.assignments: dict[str, dict[str, ast.expr]] = {}
        self.assignment_candidates: dict[str, dict[str, list[ast.expr]]] = {}
        self.annotations: dict[str, dict[str, ast.expr]] = {}
        self.local_definitions: dict[str, dict[str, Ref]] = {}
        self.edges: dict[str, set[str]] = {}
        self.operators: set[str] = set()
        self.custom_ops: dict[str, set[str]] = {}
        self._memo: dict[tuple[str, str], Ref | None] = {}
        self._resolving: set[tuple[str, str]] = set()
        self._factory_memo: dict[str, str | None] = {}
        self._reverse_edges: dict[str, set[str]] | None = None
        self._test_reach_memo: dict[str, set[str]] = {}
        self.skipped_files: list[str] = []

    def build(self) -> dict:
        seed_files = sorted(self.source_root.rglob("*.py")) + sorted(self.test_root.rglob("*.py"))
        seeds = [path for path in seed_files if path.is_file()]
        queue = deque(seeds)
        seen = set(seeds)
        while queue:
            path = queue.popleft()
            try:
                module_name = self._parse(path)
            except SyntaxError:
                self.skipped_files.append(path.relative_to(self.repo_root).as_posix())
                continue
            for referenced in self._repo_files_referenced(self.modules[module_name]):
                if referenced not in seen:
                    seen.add(referenced)
                    queue.append(referenced)
        for module in self.modules.values():
            self.imports[module.name] = {}
            self.assignments[module.name] = {}
            self.assignment_candidates[module.name] = {}
            self.annotations[module.name] = {}
            self.local_definitions.setdefault(module.name, {})
            self._collect_scope(module.tree.body, module.name, module.name)
        for symbol in self.symbols.values():
            self.imports.setdefault(symbol.key, {})
            self.assignments.setdefault(symbol.key, {})
            self.assignment_candidates.setdefault(symbol.key, {})
            self.annotations.setdefault(symbol.key, {})
            self.local_definitions.setdefault(symbol.key, {})
            if symbol.kind == "function":
                self._collect_scope(symbol.node.body, symbol.key, symbol.module)
            elif symbol.kind == "class":
                self._collect_class_scope(symbol)
        self._memo.clear()
        self._discover_operators()
        self._register_custom_ops()
        self._build_edges()
        return self._build_mapping()

    def _parse(self, path: Path) -> str:
        relative = path.relative_to(self.repo_root)
        parts = list(relative.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        module_name = ".".join(parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        self.modules[module_name] = Module(module_name, path, tree)
        self._register_body(tree.body, module_name, module_name, [], None, False)
        return module_name

    def _repo_files_referenced(self, module: Module) -> list[Path]:
        references: set[str] = set()
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Import):
                references.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = self._absolute_import(module.name, node.module, node.level)
                if base:
                    references.add(base)
                    references.update(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
        files: set[Path] = set()
        for name in references:
            parts = name.split(".")
            for candidate in (
                self.repo_root.joinpath(*parts).with_suffix(".py"),
                self.repo_root.joinpath(*parts, "__init__.py"),
            ):
                if candidate.is_file():
                    files.add(candidate)
        return sorted(files)

    def _register_body(
        self,
        body: list[ast.stmt],
        module_name: str,
        scope: str,
        parents: list[str],
        class_key: str | None,
        inside_function: bool,
    ) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualname = ".".join(parents + [node.name])
                key = f"{module_name}::{qualname}"
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                is_test = self._is_test_function(node, parents, inside_function, module_name)
                symbol = Symbol(
                    key=key,
                    module=module_name,
                    qualname=qualname,
                    path=self.modules[module_name].path,
                    node=node,
                    kind=kind,
                    parent_scope=scope,
                    class_key=class_key if kind == "function" else None,
                    is_test=is_test,
                )
                self.symbols[key] = symbol
                self.local_definitions.setdefault(scope, {})[node.name] = Ref(kind, key)
                if kind == "class":
                    self._register_body(node.body, module_name, key, parents + [node.name], key, inside_function)
                else:
                    self._register_body(node.body, module_name, key, parents + [node.name], class_key, True)

    def _is_test_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        parents: list[str],
        inside_function: bool,
        module_name: str,
    ) -> bool:
        if not node.name.startswith("test_") or inside_function:
            return False
        if not self._is_under(self.modules[module_name].path, self.test_root):
            return False
        return not parents or (len(parents) == 1 and parents[0].startswith("Test"))

    def _collect_scope(self, body: list[ast.stmt], scope: str, module_name: str) -> None:
        for node in body:
            self._collect_statement(node, scope, module_name)

    def _collect_statement(self, node: ast.stmt, scope: str, module_name: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    self.imports[scope][alias.asname] = Ref("module", alias.name)
                else:
                    root = alias.name.split(".", 1)[0]
                    self.imports[scope][root] = Ref("module", root)
            return
        if isinstance(node, ast.ImportFrom):
            module = self._absolute_import(module_name, node.module, node.level)
            for alias in node.names:
                if alias.name == "*":
                    continue
                name = alias.asname or alias.name
                submodule = f"{module}.{alias.name}" if module else alias.name
                if submodule in self.modules:
                    self.imports[scope][name] = Ref("module", submodule)
                elif module in self.modules:
                    self.imports[scope][name] = Ref("export", f"{module}::{alias.name}")
                else:
                    self.imports[scope][name] = Ref("external", submodule)
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self._record_assignment(scope, target.id, node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                self._record_assignment(scope, node.target.id, node.value)
            self.annotations[scope][node.target.id] = node.annotation
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                self._collect_statement(child, scope, module_name)

    def _record_assignment(self, scope: str, name: str, value: ast.expr) -> None:
        self.assignments[scope][name] = value
        self.assignment_candidates[scope].setdefault(name, []).append(value)

    def _collect_class_scope(self, symbol: Symbol) -> None:
        self._collect_scope(symbol.node.body, symbol.key, symbol.module)

    def _absolute_import(self, module_name: str, imported: str | None, level: int) -> str:
        if level == 0:
            return imported or ""
        parts = module_name.split(".")
        module = self.modules[module_name]
        is_package = module.path.name == "__init__.py"
        base = parts if is_package else parts[:-1]
        if level > 1:
            base = base[: -(level - 1)]
        return ".".join(base + ([imported] if imported else []))

    def _discover_operators(self) -> None:
        self.operators = {
            key
            for key, symbol in self.symbols.items()
            if symbol.kind == "function"
            and self._is_under(symbol.path, self.source_root)
            and any(self._is_jit_decorator(decorator) for decorator in symbol.node.decorator_list)
        }

    def _register_custom_ops(self) -> None:
        for module in self.modules.values():
            for node in ast.walk(module.tree):
                if not isinstance(node, ast.Call) or not self._is_custom_op_registration(node.func):
                    continue
                op_name = self._registration_argument(node, "op_name", 0)
                op_func = self._registration_argument(node, "op_func", 1)
                if not isinstance(op_name, ast.Constant) or not isinstance(op_name.value, str) or op_func is None:
                    continue
                ref = self._resolve_expr(op_func, module.name)
                if ref and ref.kind == "function" and ref.target in self.symbols:
                    self.custom_ops.setdefault(f"vllm.{op_name.value}", set()).add(ref.target)

    def _is_custom_op_registration(self, node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return node.id == "direct_register_custom_op"
        return isinstance(node, ast.Attribute) and node.attr == "direct_register_custom_op"

    def _registration_argument(self, call: ast.Call, name: str, position: int) -> ast.expr | None:
        for keyword in call.keywords:
            if keyword.arg == name:
                return keyword.value
        return call.args[position] if len(call.args) > position else None

    def _custom_op_targets(self, node: ast.expr) -> set[str]:
        parts: list[str] = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return set()
        parts.append(current.id)
        parts.reverse()
        if len(parts) < 4 or parts[:2] != ["torch", "ops"]:
            return set()
        return self.custom_ops.get(".".join(parts[2:]), set())

    def _build_edges(self) -> None:
        for key, symbol in self.symbols.items():
            if symbol.kind != "function":
                continue
            calls = CallCollector()
            returns = ReturnCollector()
            for statement in symbol.node.body:
                calls.visit(statement)
                returns.visit(statement)
            targets: set[str] = set()
            for call in calls.calls:
                targets.update(self._custom_op_targets(call.func))
                resolved_call = self._resolve_expr(call.func, symbol.key)
                targets.update(self._call_variants(call, symbol.key))
                if resolved_call is None or resolved_call.kind == "external":
                    for keyword in call.keywords:
                        if keyword.arg != "side_effect":
                            continue
                        callback = self._resolve_expr(keyword.value, symbol.key)
                        if callback and callback.kind == "function" and callback.target in self.symbols:
                            targets.add(callback.target)
            for returned in returns.returns:
                if returned.value is None:
                    continue
                elements = returned.value.elts if isinstance(returned.value, ast.Tuple) else [returned.value]
                for element in elements:
                    ref = self._resolve_expr(element, symbol.key)
                    if ref and ref.kind == "function" and ref.target in self.symbols:
                        targets.add(ref.target)
            self.edges[key] = targets
        for key, symbol in self.symbols.items():
            if symbol.kind != "class":
                continue
            kernel = self._resolve_class_attribute(key, "kernel")
            call = self._resolve_class_attribute(key, "__call__")
            if kernel and kernel.kind == "function" and call and call.kind == "function":
                self.edges.setdefault(call.target, set()).add(kernel.target)
        self._add_precompiled_edges()
        self._add_override_edges()

    def _add_precompiled_edges(self) -> None:
        for class_symbol in self.symbols.values():
            if class_symbol.kind != "class":
                continue
            methods = [
                ref.target
                for ref in self.local_definitions.get(class_symbol.key, {}).values()
                if ref.kind == "function"
            ]
            kernels = {
                target
                for method in methods
                for target in self.edges.get(method, set())
                if target in self.operators
            }
            if not kernels:
                continue
            for method in methods:
                symbol = self.symbols[method]
                calls = CallCollector()
                for statement in symbol.node.body:
                    calls.visit(statement)
                for call in calls.calls:
                    if self._is_precompiled_launch(call.func):
                        self.edges[method].update(kernels)

    def _is_precompiled_launch(self, node: ast.expr) -> bool:
        current = node
        while isinstance(current, ast.Subscript):
            current = current.value
        return (
            isinstance(current, ast.Attribute)
            and isinstance(current.value, ast.Name)
            and current.value.id == "self"
            and current.attr in PRECOMPILED_ATTRIBUTES
        )

    def _add_override_edges(self) -> None:
        for class_symbol in self.symbols.values():
            if class_symbol.kind != "class":
                continue
            for name, ref in self.local_definitions.get(class_symbol.key, {}).items():
                if ref.kind != "function":
                    continue
                for base in class_symbol.node.bases:
                    base_ref = self._resolve_expr(base, class_symbol.parent_scope)
                    if not base_ref or base_ref.kind != "class":
                        continue
                    inherited = self._resolve_class_attribute(base_ref.target, name)
                    if inherited and inherited.kind == "function" and inherited.target != ref.target:
                        self.edges.setdefault(inherited.target, set()).add(ref.target)

    def _resolve_call(self, call: ast.Call, scope: str) -> Ref | None:
        if isinstance(call.func, ast.Subscript):
            ref = self._resolve_expr(call.func.value, scope)
            if ref and ref.kind == "instance":
                return self._resolve_class_attribute(ref.target, "__getitem__")
            return self._call_target(ref)
        return self._call_target(self._resolve_expr(call.func, scope))

    def _call_variants(self, call: ast.Call, scope: str) -> set[str]:
        targets = set()
        ref = self._resolve_call(call, scope)
        if ref and ref.kind == "function" and ref.target in self.symbols:
            targets.add(ref.target)
        base = call.func.value if isinstance(call.func, (ast.Attribute, ast.Subscript)) else None
        if not isinstance(base, ast.Name):
            return targets
        for expression in self._assignment_variants(scope, base.id):
            base_ref = self._resolve_expr(expression, scope)
            if isinstance(call.func, ast.Attribute) and base_ref and base_ref.kind in {"class", "instance"}:
                ref = self._resolve_class_attribute(base_ref.target, call.func.attr)
            elif isinstance(call.func, ast.Subscript) and base_ref and base_ref.kind == "instance":
                ref = self._resolve_class_attribute(base_ref.target, "__getitem__")
            else:
                ref = base_ref
            ref = self._call_target(ref)
            if ref and ref.kind == "function" and ref.target in self.symbols:
                targets.add(ref.target)
        return targets

    def _assignment_variants(self, scope: str, name: str) -> list[ast.expr]:
        current = scope
        while True:
            if name in self.assignment_candidates.get(current, {}):
                return self.assignment_candidates[current][name]
            symbol = self.symbols.get(current)
            if symbol is None:
                return []
            if symbol.kind == "class":
                current = symbol.module
            elif symbol.parent_scope in self.symbols and self.symbols[symbol.parent_scope].kind == "function":
                current = symbol.parent_scope
            else:
                current = symbol.module

    def _call_target(self, ref: Ref | None) -> Ref | None:
        if ref is None:
            return None
        if ref.kind == "instance":
            return self._resolve_class_attribute(ref.target, "__call__")
        if ref.kind == "class":
            return self._resolve_class_attribute(ref.target, "__init__")
        return ref

    def _factory_class(self, method_key: str) -> str | None:
        if method_key in self._factory_memo:
            return self._factory_memo[method_key]
        self._factory_memo[method_key] = None
        symbol = self.symbols.get(method_key)
        if symbol is None or symbol.class_key is None:
            return None
        decorators = symbol.node.decorator_list
        if not any(isinstance(decorator, ast.Name) and decorator.id == "classmethod" for decorator in decorators):
            return None
        returns = ReturnCollector()
        for statement in symbol.node.body:
            returns.visit(statement)
        result = None
        for returned in returns.returns:
            if not isinstance(returned.value, ast.Call):
                continue
            ref = self._resolve_expr(returned.value.func, method_key)
            if ref and ref.kind == "class" and ref.target == symbol.class_key:
                result = symbol.class_key
                break
        self._factory_memo[method_key] = result
        return result

    def _resolve_expr(self, node: ast.AST, scope: str) -> Ref | None:
        if isinstance(node, ast.Name):
            symbol = self.symbols.get(scope)
            if node.id == "self" and symbol and symbol.class_key:
                return Ref("instance", symbol.class_key)
            if node.id == "cls" and symbol and symbol.class_key:
                return Ref("class", symbol.class_key)
            return self._lookup(scope, node.id)
        if isinstance(node, ast.Attribute):
            base = self._resolve_expr(node.value, scope)
            if base is None:
                return None
            if base.kind == "module":
                return self._module_attribute(base.target, node.attr)
            if base.kind in {"class", "instance"}:
                return self._resolve_class_attribute(base.target, node.attr)
            if base.kind == "function" and node.attr == "run" and base.target in self.operators:
                return base
            return None
        if isinstance(node, ast.Subscript):
            return self._resolve_expr(node.value, scope)
        if isinstance(node, ast.Call):
            target = self._resolve_expr(node.func, scope)
            if target and target.kind == "class":
                return Ref("instance", target.target)
            if target and target.kind == "function":
                class_key = self._factory_class(target.target)
                if class_key:
                    return Ref("instance", class_key)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "__new__":
                base = self._resolve_expr(node.func.value, scope)
                if base and base.kind == "class":
                    return Ref("instance", base.target)
                if node.args:
                    argument = self._resolve_expr(node.args[0], scope)
                    if argument and argument.kind == "class":
                        return Ref("instance", argument.target)
        return None

    def _lookup(self, scope: str, name: str) -> Ref | None:
        memo_key = (scope, name)
        if memo_key in self._memo:
            return self._memo[memo_key]
        if memo_key in self._resolving:
            return None
        self._resolving.add(memo_key)
        try:
            if name in self.imports.get(scope, {}):
                result = self._dereference(self.imports[scope][name])
            elif name in self.local_definitions.get(scope, {}):
                result = self.local_definitions[scope][name]
            elif name in self.assignments.get(scope, {}):
                result = self._resolve_expr(self.assignments[scope][name], scope)
            else:
                result = None
            if result is None and name in self.annotations.get(scope, {}):
                result = self._resolve_class_annotation(self.annotations[scope][name], scope)
            if result is None and scope in self.symbols:
                symbol = self.symbols[scope]
                if symbol.kind == "class":
                    result = self._lookup(symbol.module, name)
                elif symbol.parent_scope in self.symbols and self.symbols[symbol.parent_scope].kind == "function":
                    result = self._lookup(symbol.parent_scope, name)
                else:
                    result = self._lookup(symbol.module, name)
            self._memo[memo_key] = result
            return result
        finally:
            self._resolving.remove(memo_key)

    def _resolve_class_annotation(self, annotation: ast.expr, scope: str) -> Ref | None:
        if not isinstance(annotation, ast.Subscript):
            return None
        if not isinstance(annotation.value, ast.Name) or annotation.value.id != "type":
            return None
        target = annotation.slice
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            ref = self._lookup(scope, target.value)
        else:
            ref = self._resolve_expr(target, scope)
        return ref if ref and ref.kind == "class" else None

    def _dereference(self, ref: Ref) -> Ref | None:
        if ref.kind != "export":
            return ref
        module_name, name = ref.target.split("::", 1)
        if module_name not in self.modules:
            return Ref("external", f"{module_name}.{name}")
        return self._lookup(module_name, name)

    def _module_attribute(self, module_name: str, name: str) -> Ref | None:
        if module_name in self.modules:
            result = self._lookup(module_name, name)
            if result is not None:
                return result
        submodule = f"{module_name}.{name}"
        if submodule in self.modules:
            return Ref("module", submodule)
        if module_name in self.modules:
            return Ref("export", f"{module_name}::{name}")
        return Ref("external", submodule)

    def _resolve_class_attribute(self, class_key: str, name: str, seen: set[str] | None = None) -> Ref | None:
        seen = set() if seen is None else seen
        marker = f"{class_key}::{name}"
        if marker in seen or class_key not in self.symbols:
            return None
        seen.add(marker)
        symbol = self.symbols[class_key]
        if name in self.local_definitions.get(class_key, {}):
            return self.local_definitions[class_key][name]
        if name in self.assignments.get(class_key, {}):
            return self._resolve_expr(self.assignments[class_key][name], class_key)
        for base in symbol.node.bases:
            base_ref = self._resolve_expr(base, symbol.parent_scope)
            if base_ref and base_ref.kind == "class":
                result = self._resolve_class_attribute(base_ref.target, name, seen)
                if result:
                    return result
        if name == "apply" and self._is_autograd_function(symbol):
            return self._resolve_class_attribute(class_key, "forward", seen)
        return None

    def _is_autograd_function(self, symbol: Symbol) -> bool:
        for base in symbol.node.bases:
            try:
                name = ast.unparse(base)
            except Exception:
                continue
            if name == "torch.autograd.Function" or name.endswith(".autograd.Function"):
                return True
        return False

    def _build_mapping(self) -> dict:
        test_keys = sorted(key for key, symbol in self.symbols.items() if symbol.is_test)
        mapping: dict[str, dict[str, list[list[str]]]] = {key: {} for key in self.operators}
        unmapped: list[str] = []
        for test_key in test_keys:
            reached = self._reachable_operators(test_key)
            if not reached:
                unmapped.append(self._label(test_key))
            for operator, path in reached.items():
                mapping[operator].setdefault(test_key, []).append(path)
        operators_output = {}
        for key in sorted(mapping):
            symbol = self.symbols[key]
            tests = mapping[key]
            operators_output[self._label(key)] = {
                "line": self._symbol_start(symbol),
                "end_line": symbol.node.end_lineno,
                "tests": [
                    {
                        "nodeid": self._label(test_key),
                        "call_paths": [
                            [self._label(item) for item in path]
                            for path in sorted(paths, key=lambda value: (len(value), value))
                        ],
                    }
                    for test_key, paths in sorted(tests.items(), key=lambda item: self._label(item[0]))
                ],
            }
        mapped_tests = {test["nodeid"] for operator in operators_output.values() for test in operator["tests"]}
        return {
            "source_root": self.source_root.relative_to(self.repo_root).as_posix(),
            "test_root": TEST_ROOT.as_posix(),
            "summary": {
                "python_files": len(self.modules),
                "unparsed_files": self.skipped_files,
                "operators": len(self.operators),
                "mapped_operators": sum(bool(operator["tests"]) for operator in operators_output.values()),
                "test_functions": len(test_keys),
                "mapped_test_functions": len(mapped_tests),
                "unmapped_test_functions": len(unmapped),
                "operator_test_relationships": sum(len(operator["tests"]) for operator in operators_output.values()),
            },
            "operators": operators_output,
            "unmapped_tests": sorted(unmapped),
        }

    def _reachable_operators(self, test_key: str) -> dict[str, list[str]]:
        queue = deque([[test_key]])
        visited = {test_key}
        reached: dict[str, list[str]] = {}
        while queue:
            path = queue.popleft()
            current = path[-1]
            if current in self.operators and current not in reached:
                reached[current] = path
            for target in sorted(self.edges.get(current, set())):
                if target not in visited:
                    visited.add(target)
                    queue.append(path + [target])
        return reached

    def _symbol_start(self, symbol: Symbol) -> int:
        lines = [symbol.node.lineno]
        lines.extend(decorator.lineno for decorator in symbol.node.decorator_list)
        return min(lines)

    def _tests_reaching(self, key: str) -> set[str]:
        if key in self._test_reach_memo:
            return self._test_reach_memo[key]
        if self._reverse_edges is None:
            self._reverse_edges = {}
            for source, targets in self.edges.items():
                for target in targets:
                    self._reverse_edges.setdefault(target, set()).add(source)
        queue = deque([key])
        visited = {key}
        tests: set[str] = set()
        while queue:
            current = queue.popleft()
            symbol = self.symbols.get(current)
            if symbol and symbol.is_test:
                tests.add(self._label(current))
            for source in self._reverse_edges.get(current, set()):
                if source not in visited:
                    visited.add(source)
                    queue.append(source)
        self._test_reach_memo[key] = tests
        return tests

    def _tests_for_ranges(self, path: Path, ranges: list[tuple[int, int]]) -> set[str]:
        functions = [
            symbol
            for symbol in self.symbols.values()
            if symbol.kind == "function" and symbol.path == path
        ]
        selected: set[str] = set()
        for start, end in ranges:
            matched = [
                symbol
                for symbol in functions
                if start <= symbol.node.end_lineno and end >= self._symbol_start(symbol)
            ]
            for symbol in matched or functions:
                selected.update(self._tests_reaching(symbol.key))
        return selected

    def _tests_for_file(self, path: Path) -> set[str]:
        """文件级兜底：该文件内所有函数反向可达的测试。

        用于模块级变更（import / 常量 / 类属性）——这些行不属于任何函数，
        无法按调用图归属，但它们会影响同文件的算子，故退到文件粒度。
        """
        selected: set[str] = set()
        for symbol in self.symbols.values():
            if symbol.kind == "function" and symbol.path == path:
                selected.update(self._tests_reaching(symbol.key))
        return selected

    def _operators_in_file(self, path: Path) -> list[Symbol]:
        """该文件内定义的算子（用于模块级变更的兜底归属）。"""
        return sorted(
            (symbol for symbol in self.symbols.values()
             if symbol.kind == "function" and symbol.path == path and symbol.key in self.operators),
            key=lambda symbol: symbol.key,
        )

    def _functions_for_ranges(self, path: Path, ranges: list[tuple[int, int]]) -> list[Symbol]:
        """变更行区间 -> 落入的函数符号（不含测试函数）。

        区间与函数范围有交集即命中；区间不落在任何函数内（模块级代码）
        时返回空列表，由调用方决定是否兜底，不在此处猜测。
        """
        functions = [
            symbol
            for symbol in self.symbols.values()
            if symbol.kind == "function" and symbol.path == path and not symbol.is_test
        ]
        matched: dict[str, Symbol] = {}
        for start, end in ranges:
            for symbol in functions:
                if start <= symbol.node.end_lineno and end >= self._symbol_start(symbol):
                    matched[symbol.key] = symbol
        return [matched[key] for key in sorted(matched)]

    def _operators_reached_from(self, key: str) -> dict[str, list[str]]:
        """从函数出发沿调用图正向 BFS，找出它能到达的算子及最短路径。

        用于「包装函数改了也算算子变更」：包装函数本身不是算子，但它启动的
        kernel 是。正向遍历可给出算子归属链，便于在报告中说明为何被选中。
        """
        queue = deque([[key]])
        visited = {key}
        reached: dict[str, list[str]] = {}
        while queue:
            path = queue.popleft()
            current = path[-1]
            if current in self.operators and current not in reached:
                reached[current] = path
            for target in sorted(self.edges.get(current, set())):
                if target not in visited:
                    visited.add(target)
                    queue.append(path + [target])
        return reached

    def _is_jit_decorator(self, decorator: ast.expr) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        return (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "triton"
            and target.attr == "jit"
        )

    def _label(self, key: str) -> str:
        module_name, qualname = key.split("::", 1)
        path = self.modules[module_name].path.relative_to(self.repo_root).as_posix()
        return f"{path}::{qualname.replace('.', '::')}"

    def _is_under(self, path: Path, root: Path) -> bool:
        return path == root or root in path.parents


def _python_c_op_callers(index: StaticIndex, op_names: set[str] | None = None) -> dict[str, set[str]]:
    """扫描索引内所有 Python 函数，找出 torch.ops._C_ascend.<op> 的调用点符号。

    Args:
        index: 已 build 的静态索引
        op_names: 只收集这些算子名的调用点（None 表示全部）。
            传入子集可在 csrc 变更只涉及少数算子时省掉无谓的遍历。
    """
    callers: dict[str, set[str]] = {}
    for key, symbol in index.symbols.items():
        if symbol.kind != "function":
            continue
        collector = CallCollector()
        for statement in symbol.node.body:
            collector.visit(statement)
        for call in collector.calls:
            func = call.func
            if not isinstance(func, ast.Attribute):
                continue
            parts: list[str] = []
            current: ast.AST = func
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if not isinstance(current, ast.Name):
                continue
            parts.append(current.id)
            parts.reverse()
            if len(parts) >= 4 and parts[:3] == ["torch", "ops", "_C_ascend"]:
                op_name = parts[3]
                if op_names is not None and op_name not in op_names:
                    continue
                callers.setdefault(op_name, set()).add(key)
    return callers


def _parse_git_diff_ranges(diff_output: str) -> dict[str, list[tuple[int, int]]]:
    """解析 `git diff --unified=0` 输出，得到 head 侧每个文件的变更行区间。

    只取 head 侧行号：选测基于 head 工作树的静态索引，行号必须与 head 对齐。
    纯删除（head 侧无对应行）不产生区间——被删代码在 head 中已不存在，
    无从归属；调用方应改用 base 侧行号或接受漏选。
    """
    ranges: dict[str, list[tuple[int, int]]] = {}
    current: str | None = None
    for raw_line in diff_output.split("\n"):
        line = raw_line.rstrip("\r")
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path == "/dev/null":
                current = None          # 文件被删除，head 侧无行可归属
                continue
            current = path[2:] if path.startswith("b/") else path
            ranges.setdefault(current, [])
            continue
        if line.startswith("--- ") or current is None:
            continue
        if not line.startswith("@@"):
            continue
        match = _HUNK_RE.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2) or "1")
        if count <= 0:
            continue                    # 纯删除 hunk，head 侧无新增行
        ranges[current].append((start, start + count - 1))
    return {path: items for path, items in ranges.items() if items}


def select_tests_for_git_diff(index: StaticIndex, diff_output: str) -> dict:
    """基于 PR diff 选测：变更行 -> 归属函数 -> 算子 -> 算子用例。

    归属规则（包装函数也算算子变更，模块级走文件级兜底）：
    1. 变更行落入算子本体 -> 直接命中该算子；
    2. 变更行落入非算子函数 -> 沿调用图正向找出它启动的算子；
    3. 变更行落在模块级（不属于任何函数）-> 文件级兜底，取该文件全部算子；
    4. 变更落在 csrc C++ 文件 -> 经 ops.impl 注册名与 torch.ops._C_ascend 调用点归因。

    用例 = 归属到的算子反向可达的测试函数。
    """
    ranges_by_file = _parse_git_diff_ranges(diff_output)
    changed_files: list[str] = []
    operator_reasons: dict[str, list[dict]] = {}
    selected: set[str] = set()
    file_level: list[str] = []

    for relative in sorted(ranges_by_file):
        changed_files.append(relative)
        path = index.repo_root / relative
        matched = index._functions_for_ranges(path, ranges_by_file[relative])
        if not matched:
            # 模块级变更：不属于任何函数，退到文件粒度兜底
            operators = index._operators_in_file(path)
            if not operators:
                continue
            file_level.append(relative)
            reasons = operator_reasons.setdefault(relative, [])
            for symbol in operators:
                reasons.append({
                    "operator": index._label(symbol.key),
                    "via": [index._label(symbol.key)],
                    "changed_function": None,
                    "reason": "module-level change, file-level fallback",
                })
            selected.update(index._tests_for_file(path))
            continue
        for symbol in matched:
            reasons = operator_reasons.setdefault(relative, [])
            if symbol.key in index.operators:
                reasons.append({
                    "operator": index._label(symbol.key),
                    "via": [index._label(symbol.key)],
                    "changed_function": index._label(symbol.key),
                })
                selected.update(index._tests_reaching(symbol.key))
                continue
            # 包装函数：正向找出它启动的算子
            for operator, chain in index._operators_reached_from(symbol.key).items():
                reasons.append({
                    "operator": index._label(operator),
                    "via": [index._label(item) for item in chain],
                    "changed_function": index._label(symbol.key),
                })
                selected.update(index._tests_reaching(operator))

    # ---- csrc C++ 变更归因 ----
    cpp_reasons: dict[str, list[dict]] = {}
    csrc_changed = sorted(
        relative for relative in ranges_by_file
        if relative.split("/")[0] == CSRC_ROOT.parts[0]
    )
    if csrc_changed:
        cpp_index = CppOperatorIndex(index.repo_root)
        cpp_index.build()
        file_ops = cpp_index.ops_for_files(csrc_changed)
        if file_ops:
            # 只收集本次变更涉及的算子调用点，避免为无关算子遍历全部符号
            wanted_ops = {op_name for ops in file_ops.values() for op_name in ops}
            py_callers = _python_c_op_callers(index, wanted_ops)
            for path, ops in file_ops.items():
                for op_name in ops:
                    # 来源一：调用图——torch.ops._C_ascend.<op> 的 Python 调用点反向可达测试
                    callers = py_callers.get(op_name, set())
                    tests: set[str] = set()
                    for caller in callers:
                        tests.update(index._tests_reaching(caller))
                    # 来源二：文件名约定——test_<算子名>.py
                    named = cpp_index.tests_by_name_convention(op_name, (index.test_root.as_posix(),))
                    cpp_reasons.setdefault(path, []).append({
                        "cpp_operator": op_name,
                        "python_callers": [index._label(c) for c in sorted(callers)],
                        "tests_by_name": named,
                        "reason": "csrc C++ change",
                    })
                    # 统一收敛到文件级：调用图产出的是 nodeid（file::func），文件名约定
                    # 产出的是文件路径，两者混用会让 CI 对同一文件重复执行。
                    selected.update(item.split("::", 1)[0] for item in tests)
                    selected.update(named)

    head_tests = {index._label(key) for key, symbol in index.symbols.items() if symbol.is_test}
    # C++ 侧文件名约定产出的是文件路径（test_<op>.py），不在 head_tests（nodeid）里，
    # 不能参与交集过滤；调用图产出的 nodeid 才需要过滤（剔除 head 中已不存在的测试）。
    named_files = {
        item for items in cpp_reasons.values() for entry in items
        for item in entry.get("tests_by_name", [])
    }
    return {
        "repo_root": str(index.repo_root),
        "changed_files": changed_files,
        "operators": operator_reasons,
        "file_level_fallback": file_level,
        "cpp_operators": cpp_reasons,
        "selected_tests": sorted((selected & head_tests) | named_files),
    }

# ======================================================================
# 统一入口：PR diff -> 算子 -> 测试
# ======================================================================
def build_operator_map(repo_root: Path, test_root: Path = TEST_ROOT) -> dict:
    """构建算子映射（Python triton 算子 + C++ CANN 算子）。"""
    root = Path(repo_root)
    index = StaticIndex(root)
    mapping = index.build()
    cpp = CppOperatorIndex(root)
    cpp.build()
    return {
        "source_root": SOURCE_ROOT.as_posix(),
        "test_root": test_root.as_posix(),
        "summary": mapping["summary"],
        "triton_operators": mapping["operators"],
        "unmapped_tests": mapping["unmapped_tests"],
        "cpp_operators": {
            op: {"files": cpp.op_files[op], "tests_by_name": cpp.tests_by_name_convention(op, (test_root.as_posix(),))}
            for op in sorted(cpp.op_files)
        },
        "cpp_file_operators": {p: sorted(o) for p, o in sorted(cpp.file_ops.items())},
    }


def select_tests_for_diff(
    repo_root: Path,
    diff_output: str,
    test_root: Path = TEST_ROOT,
) -> dict:
    """PR diff -> 受影响算子 -> 测试用例（Python + C++ 两路合并）。

    Args:
        repo_root: vllm-ascend 仓库根目录
        diff_output: `git diff --unified=0` 输出
        test_root: 保留参数以兼容调用方；实际测试根目录取自 TEST_ROOT
            （StaticIndex 用它识别测试函数，C++ 侧文件名约定也用它）

    Returns:
        {
          "changed_files": [...],
          "operators": {path: [{operator, via, changed_function, reason}]},
          "file_level_fallback": [...],
          "cpp_operators": {path: [{cpp_operator, tests_by_name, python_callers}]},
          "selected_tests": [...],
        }
    """
    root = Path(repo_root)
    index = StaticIndex(root)
    index.build()
    # C++ 侧归因（ops.impl 注册名 + 调用图 + 文件名约定）由
    # select_tests_for_git_diff 内部统一处理。
    return select_tests_for_git_diff(index, diff_output)


def main() -> None:
    parser = argparse.ArgumentParser(description="vllm-ascend 算子 -> 测试映射")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--diff", help="git 修订范围或已保存的 diff 文件")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.repo_root.resolve()

    if args.diff:
        diff_path = Path(args.diff)
        diff_output = diff_path.read_text(encoding="utf-8") if diff_path.is_file() else None
        if diff_output is None:
            import subprocess
            diff_output = subprocess.run(
                ["git", "-C", str(root), "diff", "--unified=0", args.diff],
                capture_output=True, text=True, encoding="utf-8", check=True,
            ).stdout
        result = select_tests_for_diff(root, diff_output, args.test_root)
        print(json.dumps({
            "changed_files": len(result["changed_files"]),
            "attributed_operators": sum(len(v) for v in result["operators"].values()),
            "cpp_operators": sum(len(v) for v in result["cpp_operators"].values()),
            "selected_tests": len(result["selected_tests"]),
        }, ensure_ascii=False))
    else:
        result = build_operator_map(root, args.test_root)
        print(json.dumps(result["summary"], ensure_ascii=False))

    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()
