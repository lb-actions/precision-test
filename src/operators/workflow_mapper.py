"""workflow yml -> tests 路径 的静态引用映射。

verl 的推荐粒度是 workflow yml。PR 改动 tests/ 下的文件时，需要知道哪些 yml
会实际执行到它——覆盖率链路做不到这一点：

- covered_path_to_rel 的正则只匹配产品包 verl/，tests/ 路径返回 None 被整条丢弃
- agent_loop 这类目录所在的 yml 未必采集覆盖率

这里用静态解析补足这一选择面：

- 用 YAML 结构解析 .github/workflows/*.yml，逐 step 归集 run: 段
- 提取 pytest / python 命令行里的 tests 路径 token（目录或文件）
- 识别排除语义：--ignore / --ignore-glob / --ignore-dir / --deselect
- 识别配置级文件筛选：run 块内写入的 python_files 模式

匹配规则：
- 目录按前缀匹配，文件按精确或 glob 匹配
- 排除优先于包含（pytest 先收集再排除）
- 按 step 归集：不同 step 的包含/排除互不干扰

仅依赖标准库与 PyYAML；PyYAML 缺失时退化为全文扫描（丢失 step 边界，
包含/排除会混入同一组，判定偏保守）。

独立运行：
    python -m test_selector.operators.workflow_mapper --repo-root /path/to/verl
"""

from __future__ import annotations

import argparse
import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


#: 排除类 pytest 选项（长的排前面：--ignore-glob 必须先于 --ignore 被匹配）
_EXCLUDE_OPTS = ("ignore-glob", "ignore-dir", "deselect", "ignore")

_PATH_PREFIXES = ("tests", "examples", "scripts")

#: `python -m <模块>` 的模块路径（如 scripts.ascend_pytest），
#: 需转成文件路径 scripts/ascend_pytest.py 才能参与匹配。
#: 只认 _PATH_PREFIXES 下的模块；`-m pytest` 这类工具名不含前缀，天然落空。
_MODULE_RE = re.compile(
    r"(?:^|\s)-m\s+(?P<module>(?:"
    + "|".join(_PATH_PREFIXES)
    + r")(?:\.[\w]+)+)"
)

#: 统一扫描器：一次遍历同时识别「排除选项 + 其值」与「仓库路径 token」，
#: 避免把 --ignore=tests/xxx 的值再当成包含项。
#: 值与路径都不跨越空白、引号、逗号、括号与续行反斜杠。
#: 模块写法（scripts.foo）单独由 _MODULE_RE 处理，避免把裸目录前缀当包含项。
_TOKEN_RE = re.compile(
    r"(?P<opt>--(?:"
    + "|".join(_EXCLUDE_OPTS)
    + r"))(?P<sep>=|\s+)"
    r"(?P<val>\"[^\"]*\"|'[^']*'|[^\s\"',)\]\\]+)"
    r"|(?P<path>(?:\./)?(?:"
    + "|".join(_PATH_PREFIXES)
    + r")/[^\s\"',)\]\\]*)"
)

#: run 块内写入的 pytest 文件名筛选（echo 'python_files = *_on_cpu.py' >> pytest.ini）
_NAME_FILTER_RE = re.compile(r"python_files\s*=\s*([^\s\"'\\]+)")

#: shell 注释：# 位于行首或紧跟空白才起始（URL 里的 # 前面是字符，不会被误剥）
_COMMENT_RE = re.compile(r"(?<!\S)#.*$")

#: 会被展开内部引用的脚本后缀（yml 直接引用的可执行脚本）
_SCRIPT_SUFFIXES = (".sh", ".bash", ".py")
#: 脚本引用展开的最大深度（yml -> sh -> py 已覆盖实际形态，过深收益低且易引入噪音）
_MAX_SCRIPT_DEPTH = 3
#: 读取脚本内容的字节上限，避免误读大文件
_MAX_SCRIPT_BYTES = 2 * 1024 * 1024


@dataclass
class StepRef:
    """单个 step 的引用声明。包含/排除在 step 内闭合，不同 step 互不干扰。"""

    step_name: str
    #: 归一化后的包含 token（目录或文件）
    includes: set[str] = field(default_factory=set)
    #: 排除模式（--ignore / --ignore-glob 等）
    excludes: set[str] = field(default_factory=set)
    #: pytest.ini 的 python_files 模式（basename 筛选），None 表示不筛
    name_filter: str | None = None
    #: 由脚本内部引用展开得到的间接包含（yml -> sh -> py），仅用于诊断输出
    transitive: set[str] = field(default_factory=set)


@dataclass
class WorkflowRef:
    """单个 workflow yml 的引用声明。"""

    yml_name: str
    steps: list[StepRef] = field(default_factory=list)
    #: on.pull_request.paths 原文，仅用于诊断输出，不参与硬过滤
    trigger_paths: list[str] = field(default_factory=list)


def _norm_token(token: str) -> str:
    """归一化路径 token：剥引号、./ 前缀、nodeid 后缀与尾部斜杠。

    ``tests/a.py::test_x[param]`` -> ``tests/a.py``（pytest nodeid 只需文件部分）
    """
    token = token.strip().strip("\"'")
    token = token.removeprefix("./")
    token = token.split("::", 1)[0]
    return token.rstrip("/")


def _strip_comments(run_text: str) -> str:
    """逐行剥离 shell 注释后合并续行。

    续行符 ``\\`` 可能出现在注释之前，故先剥注释再合并。
    """
    lines = [_COMMENT_RE.sub("", line) for line in run_text.splitlines()]
    return "\n".join(lines).replace("\\\n", " ")


def _path_hit(path: str, pattern: str) -> bool:
    """判断 path 是否命中 pattern（精确 / 目录前缀 / glob）。"""
    if path == pattern or path.startswith(pattern + "/"):
        return True
    if fnmatch.fnmatch(path, pattern):
        return True
    # 无目录分隔符的模式（*on_cpu.py）按 basename 匹配，与 pytest --ignore-glob 一致
    if "/" not in pattern and fnmatch.fnmatch(PurePosixPath(path).name, pattern):
        return True
    return False


def _parse_run_block(run_text: str, step_name: str) -> StepRef:
    """从单个 run 块提取包含 token、排除模式与文件名筛选。"""
    step = StepRef(step_name=step_name)
    cleaned = _strip_comments(run_text)

    filter_match = _NAME_FILTER_RE.search(cleaned)
    if filter_match:
        step.name_filter = filter_match.group(1)

    for match in _TOKEN_RE.finditer(cleaned):
        if match.group("opt"):
            step.excludes.add(_norm_token(match.group("val")))
        elif match.group("path"):
            step.includes.add(_norm_token(match.group("path")))

    # `python -m scripts.ascend_pytest` -> scripts/ascend_pytest.py
    for match in _MODULE_RE.finditer(cleaned):
        step.includes.add(match.group("module").replace(".", "/") + ".py")

    return step


def _extract_trigger_paths(data: dict) -> list[str]:
    """提取 on.pull_request.paths（YAML 1.1 会把裸 ``on`` 键解析为 True）。"""
    on_section = data.get("on", data.get(True))
    if not isinstance(on_section, dict):
        return []
    pull_request = on_section.get("pull_request")
    if not isinstance(pull_request, dict):
        return []
    paths = pull_request.get("paths")
    if isinstance(paths, list):
        return [str(p) for p in paths]
    if isinstance(paths, str):
        return [paths]
    return []


def _iter_run_blocks(data: dict):
    """遍历 jobs.*.steps[] 的 run 段，产出 (step_name, run_text)。"""
    jobs = data.get("jobs")
    if not isinstance(jobs, dict):
        return
    for job in jobs.values():
        if not isinstance(job, dict):
            continue
        steps = job.get("steps")
        if not isinstance(steps, list):
            continue
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            run_text = step.get("run")
            if not isinstance(run_text, str):
                continue
            yield str(step.get("name") or f"step-{index}"), run_text


def _parse_workflow_file(yml_path: Path) -> WorkflowRef | None:
    """解析单个 workflow yml；无法解析时返回 None。"""
    try:
        import yaml
    except ImportError:
        return None

    try:
        with open(yml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as exc:
        print(f"  Warning: failed to parse {yml_path.name}: {exc}")
        return None

    if not isinstance(data, dict):
        return None

    ref = WorkflowRef(yml_name=yml_path.name, trigger_paths=_extract_trigger_paths(data))
    for step_name, run_text in _iter_run_blocks(data):
        ref.steps.append(_parse_run_block(run_text, step_name))
    return ref


def _fallback_parse(yml_path: Path) -> WorkflowRef | None:
    """PyYAML 缺失时的降级解析：全文扫描，丢失 step 边界。"""
    try:
        with open(yml_path, encoding="utf-8") as f:
            text = f.read()
    except Exception as exc:
        print(f"  Warning: failed to read {yml_path.name}: {exc}")
        return None

    ref = WorkflowRef(yml_name=yml_path.name)
    ref.steps.append(_parse_run_block(text, "(whole file)"))
    return ref


def _script_refs(repo_root: Path, rel_path: str) -> set[str]:
    """读取仓库内脚本，返回它内部引用的 tests 路径 token。

    只识别以 ``tests/`` 开头的仓库相对路径；文件不存在、超限或非文本时返回空集。
    """
    script = repo_root / rel_path
    try:
        if not script.is_file() or script.stat().st_size > _MAX_SCRIPT_BYTES:
            return set()
        text = script.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set()

    refs: set[str] = set()
    for match in _TOKEN_RE.finditer(_strip_comments(text)):
        if match.group("path"):
            token = _norm_token(match.group("path"))
            if token and token != rel_path:
                refs.add(token)
    return refs


def _expand_transitive(repo_root: Path, step: StepRef) -> None:
    """沿 yml -> 脚本 -> 脚本 展开间接引用，写入 step.transitive。

    起点是 step.includes 里的脚本（.sh/.py），逐层读取其内部引用；
    目录与已访问路径不展开，避免环与无界遍历。

    只保留**精确文件路径**（含扩展名）：脚本里常见的裸 ``tests`` 目录 token
    （``cd tests`` / ``ls tests``）若按目录前缀参与匹配，会把整个 tests 树
    归给调用它的 yml，造成全量误召回。
    """
    repo_root = Path(repo_root)
    seen: set[str] = set()
    frontier: list[tuple[str, int]] = [
        (token, 1)
        for token in step.includes
        if token.endswith(_SCRIPT_SUFFIXES)
    ]
    while frontier:
        token, depth = frontier.pop()
        if token in seen or depth > _MAX_SCRIPT_DEPTH:
            continue
        seen.add(token)
        for ref in _script_refs(repo_root, token):
            # 仅接受带扩展名的具体文件，排除目录 token
            if not PurePosixPath(ref).suffix:
                continue
            step.transitive.add(ref)
            if ref.endswith(_SCRIPT_SUFFIXES):
                frontier.append((ref, depth + 1))


def build_workflow_map(repo_root: str | Path, workflow_dir: str = ".github/workflows") -> dict[str, WorkflowRef]:
    """扫描仓库的 workflow 目录，返回 {yml 文件名: WorkflowRef}。

    Args:
        repo_root: 仓库根目录
        workflow_dir: workflow 相对目录

    Returns:
        {yml_name: WorkflowRef}；目录不存在时返回空 dict
    """
    workflows_path = Path(repo_root) / workflow_dir
    if not workflows_path.is_dir():
        print(f"  Warning: workflow directory not found: {workflows_path}")
        return {}

    try:
        import yaml  # noqa: F401
        parse = _parse_workflow_file
    except ImportError:
        print("  Warning: PyYAML not installed, falling back to whole-file scan")
        parse = _fallback_parse

    result: dict[str, WorkflowRef] = {}
    # verl 的 workflow ，只关心昇腾侧流水线：*ascend.yml + npu_unit_tests.yml
    yml_paths = set(workflows_path.glob("*ascend.yml")) | {workflows_path / "npu_unit_tests.yml"}
    for yml_path in sorted(p for p in yml_paths if p.is_file()):
        ref = parse(yml_path)
        if ref is not None and any(step.includes for step in ref.steps):
            for step in ref.steps:
                _expand_transitive(Path(repo_root), step)
            result[ref.yml_name] = ref
    return result


def _step_covers(step: StepRef, path: str) -> bool:
    """判断单个 step 是否会执行到 path。排除优先于包含。"""
    if step.name_filter and not fnmatch.fnmatch(PurePosixPath(path).name, step.name_filter):
        return False
    if any(_path_hit(path, pattern) for pattern in step.excludes):
        return False
    return any(_path_hit(path, token) for token in step.includes | step.transitive)


def select_workflows_for_paths(
    workflow_map: dict[str, WorkflowRef],
    changed_paths,
) -> dict[str, list[tuple[str, str]]]:
    """对每个变更路径找出会执行到它的 workflow。

    Args:
        workflow_map: build_workflow_map 的结果
        changed_paths: 变更的仓库相对路径集合

    Returns:
        {yml_name: [(changed_path, 命中的 step 名), ...]}，仅含至少命中一条的 yml
    """
    hits: dict[str, list[tuple[str, str]]] = {}
    for yml_name in sorted(workflow_map):
        ref = workflow_map[yml_name]
        matched: list[tuple[str, str]] = []
        for path in sorted(changed_paths):
            for step in ref.steps:
                if _step_covers(step, path):
                    matched.append((path, step.step_name))
                    break
        if matched:
            hits[yml_name] = matched
    return hits


def extract_changed_paths(diff_content: str) -> set[str]:
    """从 unified diff 中提取全部变更路径（含新增/修改/删除/重命名）。

    纯文本扫描，不做产品代码/测试代码区分——调用方按需自行过滤。
    """
    paths: set[str] = set()
    for line in diff_content.splitlines():
        if line.startswith("+++ ") or line.startswith("--- "):
            raw = line[4:].strip()
        elif line.startswith("rename from "):
            raw = line[len("rename from "):].strip()
        elif line.startswith("rename to "):
            raw = line[len("rename to "):].strip()
        elif line.startswith("diff --git "):
            raw = ""
            for token in line.split()[2:]:
                if token.startswith("b/"):
                    raw = token[2:]
                    break
            if not raw:
                continue
        else:
            continue

        if raw == "/dev/null":
            continue
        if raw.startswith(("a/", "b/")):
            raw = raw[2:]
        if raw:
            paths.add(raw)
    return paths


def main() -> None:
    """命令行入口：打印 workflow 引用概览，便于人工核对解析结果。"""
    parser = argparse.ArgumentParser(description="静态解析 workflow yml 对 tests/ 的引用")
    parser.add_argument("--repo-root", required=True, help="仓库根目录")
    parser.add_argument("--workflow-dir", default=".github/workflows", help="workflow 相对目录")
    parser.add_argument("--path", action="append", default=[], help="要查询的变更路径（可重复）")
    args = parser.parse_args()

    workflow_map = build_workflow_map(args.repo_root, args.workflow_dir)
    print(f"Parsed {len(workflow_map)} workflow yml(s) referencing tests/\n")

    for yml_name, ref in workflow_map.items():
        tokens = sorted({token for step in ref.steps for token in step.includes})
        excludes = sorted({pattern for step in ref.steps for pattern in step.excludes})
        print(f"  {yml_name}")
        print(f"    includes: {tokens[:8]}{' ...' if len(tokens) > 8 else ''}")
        if excludes:
            print(f"    excludes: {excludes[:8]}{' ...' if len(excludes) > 8 else ''}")

    if args.path:
        print("\n=== 命中查询 ===")
        hits = select_workflows_for_paths(workflow_map, set(args.path))
        if not hits:
            print("  (无 workflow 命中)")
        for yml_name, matched in hits.items():
            for path, step_name in matched:
                print(f"  {yml_name} <- {path}  (step: {step_name})")


if __name__ == "__main__":
    main()
