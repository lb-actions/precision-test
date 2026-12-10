"""vllm-ascend csrc C++ 算子 -> 测试用例静态映射。

覆盖 vllm-ascend 的 csrc 原生代码变更（C++/CANN 算子）：这类文件不在 Python 覆盖率
数据里，无法用行/函数级精准匹配召回，因此用静态映射补足选择面：

    csrc 文件 -> 归属算子（ops.impl 注册名）
              -> torch.ops._C_ascend.<op> 的 Python 调用点
              -> 测试（调用图反向可达 ∪ 文件名约定 test_<op>.py）

与 operator_mapper（sgl-kernel-npu）的差异：
- vllm-ascend 用集中式注册：TORCH_LIBRARY_EXPAND(CONCAT(_C, _ascend), ops) 的
  ops.impl 集中在 csrc/torch_binding.cpp，而非每个算子目录各自注册；
- 算子实现位于 CANN 目录体系 csrc/<domain>/<op>/{op_host,op_kernel}/，
  或扁平存放于 csrc/kernels/<op>.cpp，或直接写在 torch_binding.cpp 内部；
- 测试命名普遍遵循 test_<算子名>.py 约定，可作为调用图之外的补充信号。

仅依赖标准库，可独立调用：
    python -m test_selector.operators.vllm_cpp_operator_map --repo-root /path/to/vllm-ascend
"""

import argparse
import ast
import json
import re
from pathlib import Path, PurePosixPath

#: C++ 侧算子注册点：TORCH_LIBRARY_EXPAND(CONCAT(_C, _ascend), ops) 的 ops.def/ops.impl
_CPP_OP_RE = re.compile(r'ops\.impl\(\s*"([A-Za-z0-9_]+)"')
#: 实现符号：&<ns>::<symbol>，命名空间可能是 vllm_ascend / ascend_kernel / meta 等。
#: 显式排除 meta:: —— torch_binding_meta.cpp 只注册 shape 推导桩，无 kernel 实现。
_CPP_IMPL_SYMBOL_RE = re.compile(
    r'ops\.impl\(\s*"([A-Za-z0-9_]+)"[^;]*?&(?:[A-Za-z_][A-Za-z0-9_]*::)+(?!(?:meta)::)([A-Za-z_][A-Za-z0-9_]*)\s*\)'
)
#: Python 侧调用形态：torch.ops._C_ascend.<op_name>
_PY_C_OP_RE = re.compile(r"torch\.ops\._C_ascend\.([A-Za-z0-9_]+)")

CSRC_ROOT = Path("csrc")
#: 集中注册点：实现符号从这里提取，lambda 内联实现也归属到这里
MAIN_BINDING = "torch_binding.cpp"


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


class CppOperatorIndex:
    """csrc C++ 算子 -> Python 调用点 -> 测试 的静态映射。"""

    def __init__(self, repo_root: Path, csrc_root: Path = CSRC_ROOT) -> None:
        self.repo_root = Path(repo_root)
        self.csrc_root = self.repo_root / csrc_root
        #: op_name -> 实现符号（lambda 内联实现为空串）
        self.op_symbols: dict[str, str] = {}
        #: op_name -> [csrc 相对路径]
        self.op_files: dict[str, list[str]] = {}
        #: csrc 相对路径 -> [op_name]
        self.file_ops: dict[str, list[str]] = {}

    def build(self) -> None:
        if not self.csrc_root.is_dir():
            return
        # 1) 注册名 -> 实现符号。
        #    只从 torch_binding.cpp 取实现符号：torch_binding_meta.cpp 注册的是
        #    &vllm_ascend::meta::<op>_meta 形状推导桩，没有 kernel 实现，
        #    拿它反查源文件会全部落空或误配。
        main_binding = self.csrc_root / MAIN_BINDING
        if main_binding.is_file():
            for match in _CPP_IMPL_SYMBOL_RE.finditer(_read(main_binding)):
                self.op_symbols[match.group(1)] = match.group(2)
        # 算子名全集：两个 binding 文件的 ops.impl 都算（meta 侧也算，
        # 因为 Python 同样会调用它们，只是实现需另行归因）
        for binding in sorted(self.csrc_root.glob("torch_binding*.cpp")):
            for match in _CPP_OP_RE.finditer(_read(binding)):
                self.op_symbols.setdefault(match.group(1), "")

        # 2) 算子 -> csrc 源文件
        binding_paths = {
            p.relative_to(self.repo_root).as_posix(): p
            for p in sorted(self.csrc_root.glob("torch_binding*.cpp"))
        }
        binding_names = {p.name for p in self.csrc_root.glob("torch_binding*.cpp")}
        candidates: list[tuple[str, str]] = []
        for path in sorted(self.csrc_root.rglob("*")):
            if path.suffix not in {".cpp", ".h", ".hpp", ".inc"} or path.name in binding_names:
                continue
            if not path.is_file():
                continue
            candidates.append((path.relative_to(self.repo_root).as_posix(), _read(path)))

        for op_name, symbol in self.op_symbols.items():
            files: set[str] = set()
            # 归属一：路径某一段或文件名主干与算子名完全相等。
            #   CANN 算子体系 csrc/<domain>/<op>/{op_host,op_kernel}/，
            #   或扁平实现 csrc/kernels/<op>.cpp。
            files.update(
                rel for rel, _ in candidates
                if op_name in rel.split("/") or PurePosixPath(rel).stem == op_name
            )
            # 归属二：实现符号的定义形态（符号名 + 函数体起始）。
            #   只认定义不认声明/调用，否则公共头文件会被污染给几乎所有算子。
            #
            #   性能：先用子串包含做预筛，只对可能含该符号的文件跑正则。
            if symbol:
                definition = re.compile(
                    r"\b" + re.escape(symbol) + r"\s*\([^;{}]*\)\s*(?:const\s*)?(?:\n\s*)?\{", re.S
                )
                files.update(
                    rel for rel, text in candidates
                    if symbol in text and definition.search(text)
                )
                # 归属三：实现直接写在 torch_binding.cpp 内部。
                for rel, path in binding_paths.items():
                    text = _read(path)
                    if symbol in text and definition.search(text):
                        files.add(rel)
            if not files:
                # 兜底：impl 是匿名 lambda 内联实现（如 sparse_kv_restore_*_tensor），
                # 没有具名符号可提取，只能归属到 torch_binding.cpp 本身。
                # 不归属 meta 文件：改 shape 桩不该召回算子。
                if not symbol and main_binding.is_file():
                    files.add(main_binding.relative_to(self.repo_root).as_posix())
                else:
                    continue
            self.op_files[op_name] = sorted(files)
            for rel in files:
                self.file_ops.setdefault(rel, []).append(op_name)
        for rel in self.file_ops:
            self.file_ops[rel] = sorted(set(self.file_ops[rel]))

    def ops_for_files(self, changed: list[str]) -> dict[str, list[str]]:
        """变更的 csrc 文件 -> 受影响算子名。

        归属来源两路取并集：
        1. 索引直接归属（文件存在于 head 工作树）；
        2. 路径推断（文件已删除，head 中不存在，无法从索引反查）。
           csrc 算子遵循 CANN 目录惯例，目录名/文件名即算子名，
           因此被删除的文件仍可由路径推断出算子归属。

        只做直接归属，不做 include 传递闭包：公共头文件被数十个算子 include，
        展开传递会把一次头文件改动放大成近乎全量召回，且无法区分「真实影响」
        与「恰好被 include」。保守起见只认直接归属。
        """
        result: dict[str, list[str]] = {}
        for path in sorted(changed):
            ops = set(self.file_ops.get(path, []))
            inferred = self._op_name_from_path(path)
            if inferred:
                ops.add(inferred)
            if ops:
                result[path] = sorted(ops)
        return result

    #: CANN 算子目录中的固定结构段，不是算子名
    _STRUCTURAL_SEGMENTS = frozenset({
        "op_host", "op_kernel", "op_graph", "op_api",
        "arch22", "arch35", "archxx", "csrc", "build", "cmake",
        "include", "inc", "common", "utils", "kernels",
    })

    def _op_name_from_path(self, path: str) -> str | None:
        """从 csrc 路径推断算子名（用于文件已删除、索引中不存在的场景）。

        规则（按优先级）：
        1. csrc/<domain>/<op>/...        取首个非结构性目录段
        2. csrc/kernels/<op>.cpp          取文件名主干
        3. csrc/<op>.cpp                  取文件名主干

        结构性段（op_host / op_kernel / arch35 / common 等）不作为算子名。
        """
        parts = path.split("/")
        if len(parts) < 2 or parts[0] != "csrc":
            return None
        # 规则 1：目录段（跳过 csrc/ 与 domain/）
        for segment in parts[2:]:
            if "." in segment:
                break                       # 进入文件名部分，交给规则 2/3
            if segment not in self._STRUCTURAL_SEGMENTS:
                return segment
        # 规则 2/3：文件名主干（csrc/kernels/<op>.cpp、csrc/<op>.cpp）
        stem = PurePosixPath(path).stem
        if stem and stem not in self._STRUCTURAL_SEGMENTS:
            return stem
        return None

    def tests_by_name_convention(self, op_name: str, test_roots: tuple[str, ...]) -> list[str]:
        """按文件名约定查找测试：test_<算子名>.py。

        csrc 算子的测试普遍遵循该命名（test_attn_res_fwd.py 对应 attn_res_fwd），
        这是比调用图更直接的信号：测试可能通过 C++ 侧入口或外部封装调用算子，
        静态调用图看不到，但文件名已表明归属。

        只在给定 test_roots 内查找，不跨目录（避免召回已迁出的旧目录用例）。
        """
        target = f"test_{op_name}.py"
        found: list[str] = []
        for root in test_roots:
            base = self.repo_root / root
            if not base.is_dir():
                continue
            found.extend(
                path.relative_to(self.repo_root).as_posix()
                for path in base.rglob(target)
                if path.is_file()
            )
        return sorted(set(found))


def collect_python_callers(repo_root: Path, source_roots: tuple[str, ...]) -> dict[str, set[str]]:
    """扫描 Python 源码，找出 torch.ops._C_ascend.<op> 的调用点（文件:行）。

    返回 {op_name: {"<rel_path>:<lineno>", ...}}。只记录位置，不做跨文件调用图
    解析——调用图由 CoverageSelector 的覆盖率数据承担，这里仅作为 csrc 变更的
    兜底召回信号。
    """
    callers: dict[str, set[str]] = {}
    root = Path(repo_root)
    for source_root in source_roots:
        base = root / source_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if not path.is_file():
                continue
            text = _read(path)
            if "torch.ops._C_ascend" not in text:
                continue
            rel = path.relative_to(root).as_posix()
            try:
                tree = ast.parse(text, filename=rel)
            except (SyntaxError, ValueError):
                # 语法错误时退回纯文本扫描，保证不因个别文件失效而漏召回
                for match in _PY_C_OP_RE.finditer(text):
                    lineno = text.count("\n", 0, match.start()) + 1
                    callers.setdefault(match.group(1), set()).add(f"{rel}:{lineno}")
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Attribute):
                    continue
                parts: list[str] = []
                current: ast.AST = node
                while isinstance(current, ast.Attribute):
                    parts.append(current.attr)
                    current = current.value
                if not isinstance(current, ast.Name):
                    continue
                parts.append(current.id)
                parts.reverse()
                if len(parts) >= 4 and parts[:3] == ["torch", "ops", "_C_ascend"]:
                    callers.setdefault(parts[3], set()).add(f"{rel}:{node.lineno}")
    return callers


def build_cpp_operator_map(repo_root: Path, test_roots: tuple[str, ...]) -> dict:
    """构建 csrc 算子映射并落盘为可复用结构。

    Returns:
        {
          "operators": {op_name: {"files": [...], "python_callers": [...], "tests_by_name": [...]}},
          "file_operators": {csrc_path: [op_name, ...]},
        }
    """
    index = CppOperatorIndex(repo_root)
    index.build()
    callers = collect_python_callers(repo_root, ("vllm_ascend",))
    operators: dict[str, dict] = {}
    for op_name in sorted(index.op_files):
        operators[op_name] = {
            "files": index.op_files[op_name],
            "python_callers": sorted(callers.get(op_name, set())),
            "tests_by_name": index.tests_by_name_convention(op_name, test_roots),
        }
    return {
        "repo_root": str(Path(repo_root)),
        "csrc_root": CSRC_ROOT.as_posix(),
        "test_roots": list(test_roots),
        "operators": operators,
        "file_operators": {path: sorted(ops) for path, ops in sorted(index.file_ops.items())},
    }


def select_tests_for_csrc_files(
    operator_map: dict,
    changed_paths: list[str],
) -> dict[str, dict]:
    """变更的 csrc 文件 -> 归属算子与测试。

    算子归属两路取并集：
    1. 索引直接归属（文件存在于 head 工作树）；
    2. 路径推断（文件已删除，head 中不存在，无法从索引反查）。

    测试来源两路合并：
    1. 文件名约定 test_<算子名>.py（主信号）；
    2. Python 调用点所在文件（兜底信号，覆盖测试文件名不匹配算子名的情况）。

    统一收敛到文件级：调用点产出的是「文件:行」，文件名约定产出的是路径，
    混用粒度会让 CI 对同一文件重复执行。

    Returns:
        {csrc_path: {"operators": [...], "tests": [...], "python_callers": [...]}}
    """
    file_operators = operator_map.get("file_operators", {})
    operators = operator_map.get("operators", {})
    test_roots = tuple(operator_map.get("test_roots", ()))
    repo_root = operator_map.get("repo_root")
    inferrer = CppOperatorIndex(Path(repo_root)) if repo_root else None
    result: dict[str, dict] = {}
    for path in sorted(changed_paths):
        ops = set(file_operators.get(path, []))
        if inferrer:
            inferred = inferrer._op_name_from_path(path)
            if inferred:
                ops.add(inferred)
        if not ops:
            continue
        tests: set[str] = set()
        caller_files: set[str] = set()
        for op_name in sorted(ops):
            info = operators.get(op_name, {})
            tests.update(info.get("tests_by_name", []))
            if inferrer and not info:
                # 路径推断出的算子不在索引中（文件已删除），单独按文件名约定查
                tests.update(inferrer.tests_by_name_convention(op_name, test_roots))
            for caller in info.get("python_callers", []):
                # "<rel_path>:<lineno>" -> 取文件部分；只保留 tests/ 下的调用点
                rel = caller.rsplit(":", 1)[0]
                if rel.startswith("tests/"):
                    caller_files.add(rel)
        tests.update(caller_files)
        result[path] = {
            "operators": sorted(ops),
            "tests": sorted(tests),
            "python_callers": sorted(caller_files),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="vllm-ascend csrc C++ 算子 -> 测试映射")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument(
        "--test-roots",
        nargs="+",
        default=["tests/e2e/pull_request/two_card/ops"],
        help="查找 test_<算子名>.py 的测试根目录",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = build_cpp_operator_map(args.repo_root.resolve(), tuple(args.test_roots))
    summary = {
        "operators": len(data["operators"]),
        "csrc_files": len(data["file_operators"]),
        "operators_with_tests": sum(1 for v in data["operators"].values() if v["tests_by_name"]),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.output:
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()
