"""启明 · 精准测试统一 CLI 入口。


功能：
- 路径解析/输出位置：相对路径基于仓库根目录，绝对路径保持原样
- CLI 参数：adapter 提供默认值，参数统一（--repo 选择仓库适配器）
- 粒度开关：--enable/--disable-line-match、--enable/--disable-function-match，disable 优先
- csrc 算子映射：adapter.supports_cpp_operator_mapping()（vllm-ascend 走算子粒度）
- triton 算子映射：adapter.supports_triton_operator_mapping()（静态调用图）
- 测试文件提取：pr_detector 公共模块（逐行解析 + adapter.is_test_file）
- PR 拉取：github / gitcode 公共模块

用法：
    python -m test_selector --repo vllm_ascend --github-pr owner/repo#123
    python -m test_selector --repo pytorch --github-pr pytorch/pytorch#123     # 上游 pytorch/pytorch
    python -m test_selector --repo torch_npu --gitcode-pr Ascend/pytorch#123   # Ascend/pytorch（torch_npu 本体，GitCode）
    python -m test_selector --repo sglang --build-map --coverage-dir coverage
"""

import argparse
import os
import re
from pathlib import Path

from . import github, gitcode, pr_detector
from .operators import operator_mapper
from .operators import triton_ascend_cpp_map
from .operators import vllm_cpp_operator_map
from .operators import vllm_operator_map
from .operators import workflow_mapper
from .change_detector import CodeChangeDetector
from .coverage_selector import CoverageSelector
from .repos import AVAILABLE_REPOS, get_adapter
from .test_selector import TestSelector

#: 仓库根目录（test_selector 包的上级）：相对路径基准 + 输出文件位置
BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_abs(base: Path, p: str) -> Path:
    """相对路径基于 base 解析，绝对路径保持原样。"""
    path = Path(p)
    return path if path.is_absolute() else base / path


def _write_github_output(pairs: dict[str, str]) -> None:
    """将结果追加写入 GITHUB_OUTPUT（GitHub Actions 步骤输出）；本地运行时静默跳过。"""
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as f:
        for key, value in pairs.items():
            if "\n" in value:
                f.write(f"{key}<<__PRECISION_EOF__\n{value}\n__PRECISION_EOF__\n")
            else:
                f.write(f"{key}={value}\n")


def _filter_diff_for_paths(diff_content: str, prefixes: tuple[str, ...]) -> str:
    """从 unified diff 中只保留路径以任一 prefix 开头的文件块。

    用途：triton 算子静态映射只关心算子源码目录，测试文件/文档等变更交由
    覆盖率链路处理，避免静态索引为无关文件白跑一遍。
    """
    if not prefixes:
        return ""
    kept: list[str] = []
    keep = False
    for line in diff_content.split("\n"):
        if line.startswith("diff --git "):
            # 形如 "diff --git a/<path> b/<path>"
            parts = line.split()
            path = ""
            for token in parts[2:]:
                if token.startswith("a/") or token.startswith("b/"):
                    path = token[2:]
                    break
            keep = any(path.startswith(prefix) for prefix in prefixes)
        if keep:
            kept.append(line)
    return "\n".join(kept)


def build_parser(adapter, default_repo: str) -> argparse.ArgumentParser:
    """构建命令行解析器，参数默认值由仓库适配器提供（cli_defaults）。"""
    defaults = adapter.cli_defaults()
    parser = argparse.ArgumentParser(
        prog="test_selector",
        description="启明 · 覆盖率驱动的精准测试选择器"
                    "（行级 / 函数级 / 文件级 / 算子粒度）",
    )
    parser.add_argument(
        "--repo", "-r",
        default=default_repo,
        choices=list(AVAILABLE_REPOS),
        help=f"Repository adapter to use (default: {default_repo})",
    )
    parser.add_argument("--github-pr", "-pr", help="GitHub PR, format: owner/repo#pr_number")
    parser.add_argument("--gitcode-pr", help="GitCode PR, format: owner/repo#pr_number")
    parser.add_argument(
        "--source-dir", "-s", default=defaults["source_dir"], help=f"Source code directory (default: {defaults['source_dir']})"
    )
    parser.add_argument(
        "--map-file", "-m", default=defaults["map_file"], help=f"Test case map file (default: {defaults['map_file']})"
    )
    parser.add_argument(
        "--coverage-dir", "-c", default=defaults["coverage_dir"], help=f"Coverage data directory (default: {defaults['coverage_dir']})"
    )
    parser.add_argument("--build-map", "-b", action="store_true", help="Rebuild test case mapping")
    parser.add_argument(
        "--runtime-only",
        action="store_true",
        default=False,
        help=(
            "构建 map 时排除导入期覆盖数据（空 context），只保留测试函数运行期覆盖。"
            "仅对 dynamic_context=test_function 采集的数据生效，默认关闭"
        ),
    )
    parser.add_argument(
        "--min-affected", "-a", type=int, default=defaults["min_affected"],
        help=f"Minimum affected lines threshold (default: {defaults['min_affected']})",
    )
    parser.add_argument(
        "--enable-line-match",
        action="store_true",
        default=defaults["enable_line_match"],
        help="Enable line-level matching (default from adapter)",
    )
    parser.add_argument("--disable-line-match", action="store_true", help="Disable line-level matching")
    parser.add_argument(
        "--enable-function-match",
        action="store_true",
        default=defaults["enable_function_match"],
        help="Enable function-level matching (default from adapter)",
    )
    parser.add_argument("--disable-function-match", action="store_true", help="Disable function-level matching")
    parser.add_argument(
        "--skip-imports",
        action="store_true",
        default=defaults["skip_imports"],
        help="Skip import statement lines (only effective for function-level matching, default off)",
    )
    parser.add_argument(
        "--new-tests-output",
        help="Write the new test files extracted from the PR diff to this file (one per line, for the append-table workflow)",
    )
    parser.add_argument(
        "--enable-file-fallback",
        action="store_true",
        default=False,
        help=(
            "Opt-in: for a changed file with no line-level / function-level match, recommend "
            "every test covering that file at all (file-level fallback). Default off, "
            "which keeps the previous behaviour (such a file is only reported as uncovered)"
        ),
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help=(
            "Repository root of the repo under test (the directory containing csrc/, "
            ".github/, tests/, verl/, ...). Required in PR mode for: "
            "csrc/triton operator mapping (vllm_ascend, sglang-kernel), and "
            "tests -> workflow yml lookup (verl, only when the PR changes tests/). "
            "NOT the same as --source-dir, which points to covstub (product code only)."
        ),
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output file path for the recommended test list (default: <package-parent>/recommended_pytest_paths.txt)",
    )
    return parser


def main(argv=None, default_repo: str = "vllm_ascend") -> None:
    """统一 CLI 主入口。

    Args:
        argv: 命令行参数列表（None 时使用 sys.argv[1:]）
        default_repo: 默认仓库适配器（薄入口可注入，如 sglang 入口默认 'sglang'）
    """
    # 第一阶段：仅解析 --repo 以确定仓库适配器（其余参数默认值依赖 adapter）
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--repo", "-r", default=default_repo, choices=list(AVAILABLE_REPOS))
    pre_args, _ = pre_parser.parse_known_args(argv)

    adapter = get_adapter(pre_args.repo)

    # 第二阶段：完整解析，默认值来自 adapter.cli_defaults()
    args = build_parser(adapter, default_repo).parse_args(argv)

    # 粒度开关：disable 优先
    if args.disable_line_match:
        args.enable_line_match = False
    if args.disable_function_match:
        args.enable_function_match = False

    # PR 源互斥校验（gitcode 与 github 只能指定其一）
    if args.github_pr and args.gitcode_pr:
        print("Error: --github-pr and --gitcode-pr are mutually exclusive, please specify only one")
        exit(1)

    # 相对路径基于仓库根目录解析，绝对路径保持原样
    coverage_dir = _resolve_abs(BASE_DIR, args.coverage_dir) if args.coverage_dir else None
    source_dir = _resolve_abs(BASE_DIR, args.source_dir)
    map_file = _resolve_abs(BASE_DIR, args.map_file)

    # 1. Build or load test case mapping
    selector = CoverageSelector(
        str(coverage_dir) if coverage_dir else None,
        str(source_dir),
        adapter,
        runtime_only=args.runtime_only,
    )

    if args.build_map or not map_file.exists():
        # Coverage data dir is required only when building the map
        if not coverage_dir:
            print("Error: --coverage-dir is required when building the test case map (no map file found)")
            exit(1)
        print("\n=== Building Test Case Mapping ===")
        selector.build_test_case_map()
        selector.save_map(str(map_file))
    else:
        print("\n=== Loading Test Case Mapping ===")
        selector.load_map(str(map_file))

    # If only need to generate map file, exit directly
    if args.build_map and not args.github_pr and not args.gitcode_pr:
        print("\n=== Map file generated, done ===")
        return

    # 2. Parse code changes
    print("\n=== Parsing Code Changes ===")
    change_detector = CodeChangeDetector(str(source_dir), adapter)

    diff_file = None
    base_content_getter = None
    changed_files_with_lines: dict[str, set[int]] = {}
    if args.github_pr:
        # Fetch changes from GitHub PR
        diff_file, base_content_getter = github.fetch_pr_diff(args.github_pr)
    elif args.gitcode_pr:
        # Fetch changes from GitCode PR（拼接后的 diff 格式与 GitHub 一致，下游处理复用公共逻辑）
        diff_file, base_content_getter = gitcode.fetch_pr_diff(args.gitcode_pr)
    else:
        # Get from file comparison (default)
        change_detector.scan_source_files()
        changed_files_with_lines = change_detector.detect_changes_by_comparison()
        print(f"Detected {len(changed_files_with_lines)} changed files")

    # ===== Action 1: Extract new/deleted test files =====
    new_test_files: list[str] = []
    deleted_test_files: list[str] = []
    if diff_file:
        # 读取编码使用 utf-8-sig，兼容带 BOM 的 diff 文件
        with open(diff_file, encoding="utf-8-sig") as f:
            diff_content = f.read()
        # 条目名经 adapter 规范化（推荐粒度与检测粒度不一致的仓库，如 verl 的 workflow yml）
        new_test_files = [
            adapter.normalize_recommended_name(p)
            for p in pr_detector.get_test_files_from_pr_diff(diff_content, adapter)
        ]
        deleted_test_files = [
            adapter.normalize_recommended_name(p)
            for p in pr_detector.get_deleted_test_files_from_pr(diff_content, adapter)
        ]

    # ===== Action 1a: tests/ 变更 -> 反查引用它的 workflow yml =====
    #   推荐粒度是 workflow yml 的仓库（verl）：tests/ 下的变更既进不了覆盖率匹配
    #   （covered_path_to_rel 只匹配产品包），也不被 Action 1 的 is_test_file 收录，
    #   但 CI 里 yml 常按目录引用 tests（如 `pytest tests/experimental/agent_loop`）。
    #   这里静态解析 yml 的 run: 段补足这一选择面，含 --ignore/--ignore-glob 排除语义。
    #
    #   注意：--source-dir 指向 covstub（仅含产品包源码，供覆盖率函数解析用），
    #   不含 .github/workflows 与 tests/，因此仓库根必须由 --repo-root 显式提供。
    workflow_selected: list[str] = []
    if diff_file and adapter.supports_workflow_test_mapping():
        test_roots = adapter.workflow_test_roots()
        changed_test_paths = {
            path
            for path in workflow_mapper.extract_changed_paths(diff_content)
            if path.startswith(test_roots)
        }
        if changed_test_paths:
            if not args.repo_root:
                print(
                    "Error: --repo-root is required for tests -> workflow yml mapping "
                    f"({len(changed_test_paths)} changed file(s) under {test_roots}). "
                    "--source-dir points to covstub (product code only, no .github/workflows)."
                )
                exit(1)
            wf_repo_root = _resolve_abs(BASE_DIR, args.repo_root)
            print(
                f"\n=== Building Workflow Test Mapping "
                f"({len(changed_test_paths)} changed test file(s)) ==="
            )
            wf_map = workflow_mapper.build_workflow_map(wf_repo_root, adapter.workflow_dir())
            for yml_name, matched in workflow_mapper.select_workflows_for_paths(
                wf_map, changed_test_paths
            ).items():
                workflow_selected.append(yml_name)
                for path, step_name in matched:
                    print(f"  {yml_name} <- {path}  (step: {step_name})")
            if not workflow_selected:
                print("  (0 workflow yml matched: no yml references the changed test files)")

    # ===== Action 1b: 非 Markdown csrc 变更 -> 实时构建内存映射 =====
    #   sglang-kernel: operator_mapper（分散式注册 + include 依赖图）
    #   vllm-ascend:   vllm_cpp_operator_map（集中式 ops.impl + 文件名约定）
    csrc_selected: list[str] = []
    csrc_files: list[str] = []
    if diff_file:
        # a/ 与 b/ 都扫：被删除的文件只在 --- a/ 侧出现
        csrc_files = sorted({
            path
            for path in re.findall(r"(?:^|\s)(?:a|b)/(csrc/[^\s]+)", diff_content, flags=re.M)
            if not path.lower().endswith(".md")
        })
    if csrc_files and adapter.repo_name == "sgl_kernel_npu":
        if not args.repo_root:
            print("Error: --repo-root is required for real-time csrc operator mapping")
            exit(1)
        repo_root = _resolve_abs(BASE_DIR, args.repo_root)
        print(f"\n=== Building Real-Time CSRC Operator Mapping ({len(csrc_files)} changed files) ===")
        op_map = operator_mapper.build_operator_map(repo_root)
        selection = operator_mapper.select_tests_for_files(op_map, csrc_files)
        for f, tests in selection.items():
            if tests:
                print(f"  {f}: {len(tests)} tests")
                csrc_selected.extend(tests)
            else:
                print(f"  {f}: (INFRA, no tests)")
        csrc_selected = sorted(set(csrc_selected))
        print(f"  -> {len(csrc_selected)} tests from csrc operator mapping")
    elif csrc_files and adapter.supports_cpp_operator_mapping():
        if not args.repo_root:
            print("Error: --repo-root is required for real-time csrc operator mapping")
            exit(1)
        repo_root = _resolve_abs(BASE_DIR, args.repo_root)
        test_roots = adapter.cpp_operator_test_roots()
        print(f"\n=== Building Real-Time CSRC Operator Mapping ({len(csrc_files)} changed files) ===")
        cpp_map = vllm_cpp_operator_map.build_cpp_operator_map(repo_root, test_roots)
        selection = vllm_cpp_operator_map.select_tests_for_csrc_files(cpp_map, csrc_files)
        for f in csrc_files:
            entry = selection.get(f)
            if not entry:
                print(f"  {f}: (no operator attributed)")
                continue
            print(f"  {f}: operators={entry['operators']}")
            if entry["tests"]:
                print(f"      -> {len(entry['tests'])} tests")
                csrc_selected.extend(entry["tests"])
            else:
                print("      -> (0 tests: no test_<op>.py and no tests/ caller)")
        csrc_selected = sorted(set(csrc_selected))
        print(f"  -> {len(csrc_selected)} tests from csrc operator mapping")

    # ===== Action 1c: vllm-ascend Python 侧 @triton.jit 算子选测 =====
    #   覆盖率数据看不到 csrc/ 之外的非产品路径改动时，用静态调用图兜底：
    #   变更行 -> 归属函数 -> 正向 BFS 找算子 -> 反向 BFS 找测试。
    #   只处理 triton_operator_roots()（vllm_ascend/）下的变更，与 Action 1b
    #   的 csrc/ 分流互不重叠；Action 2 的覆盖率匹配同样作用于 vllm_ascend/，
    #   两路结果在 Merge 阶段合并去重。
    #   独立于 csrc 是否变更：纯 Python 变更的 PR 也要走 triton 映射。
    if diff_file and adapter.supports_triton_operator_mapping():
        if not args.repo_root:
            print("Error: --repo-root is required for triton operator mapping")
            exit(1)
        repo_root = _resolve_abs(BASE_DIR, args.repo_root)
        triton_roots = adapter.triton_operator_roots()
        triton_diff = _filter_diff_for_paths(diff_content, triton_roots)
        if triton_diff:
            print(f"\n=== Selecting Tests via Triton Operator Static Mapping (roots: {', '.join(triton_roots)}) ===")
            triton_result = vllm_operator_map.select_tests_for_diff(
                repo_root, triton_diff, Path(adapter.triton_operator_test_root())
            )
            print(
                f"  changed_files={len(triton_result['changed_files'])} "
                f"attributed_operators={sum(len(v) for v in triton_result['operators'].values())} "
                f"file_level_fallback={len(triton_result['file_level_fallback'])}"
            )
            triton_selected = [
                item for item in triton_result["selected_tests"]
                if item not in set(csrc_selected)
            ]
            csrc_selected.extend(triton_selected)
            csrc_selected = sorted(set(csrc_selected))
            print(f"  -> {len(triton_result['selected_tests'])} tests from triton operator mapping")
        else:
            print(f"\n=== No changes under {', '.join(triton_roots)}, skipping triton operator mapping ===")

    # ===== Action 1d: C++ 改动 -> 静态精准映射推荐用例 =====
    #   无 C++ 覆盖率数据，靠静态映射：cpp → Pass/绑定/gtest → 用例。
    #   只在 diff 含 C/C++ 改动时触发——纯 Python 变更仍走覆盖率精准匹配。
    cpp_static_selected: list[str] = []
    if diff_file and adapter.supports_cpp_static_mapping():
        cpp_changed = triton_ascend_cpp_map.changed_cpp_files(diff_content)
        if cpp_changed:
            if not args.repo_root:
                print("Error: --repo-root is required for C++ static mapping")
                exit(1)
            cpp_root = _resolve_abs(BASE_DIR, args.repo_root) / adapter.cpp_static_root()
            print(f"\n=== Selecting Tests via C++ Static Mapping (root: {adapter.cpp_static_root()}) ===")
            cpp_result = triton_ascend_cpp_map.select_tests_for_diff(cpp_root, diff_content)
            for path, cpps in cpp_result["changed_files"].items():
                print(f"  {path} -> {len(cpps)} cpp")
            print(
                f"  changed_files={len(cpp_result['changed_files'])} "
                f"lit={len(cpp_result['lit'])} pytest={len(cpp_result['pytest'])} "
                f"gtest={len(cpp_result['gtest'])} unresolved={len(cpp_result['unresolved'])}"
            )
            if cpp_result["unresolved"]:
                print(f"  未推导（无实现 cpp、也无本仓库 cpp 引用）: {', '.join(cpp_result['unresolved'][:5])}")
            cpp_static_selected = [
                t for t in cpp_result["selected_tests"] if t not in set(csrc_selected)
            ]
            print(f"  -> {len(cpp_static_selected)} tests from C++ static mapping")


    # ===== Action 2: Detect Python product code changes -> Precision matching =====
    #   按变更目录分流：
    #   - csrc/ 变更        -> 已由 Action 1b 静态算子映射处理
    #   - vllm_ascend/ 变更 -> 本阶段覆盖率精准匹配（+ Action 1c triton 静态映射）
    #   一个 PR 可能同时含两类变更，两路都要跑。
    selected: list[tuple[str, dict, int]] = []
    expand_reason = ""
    #: Changed product paths recommended via the file-level fallback / with no
    #: recommendation at all (exposed as action outputs, see Output results).
    file_level_fallback_paths: list[str] = []
    uncovered_paths: list[str] = []

    # ===== Action 2: Detect Python product code changes -> Precision matching =====
    #   按变更目录分流：
    #   - csrc/ 变更        -> 已由 Action 1b 静态算子映射处理
    #   - vllm_ascend/ 变更 -> 本阶段覆盖率精准匹配（+ Action 1c triton 静态映射）
    #   一个 PR 可能同时含两类变更，两路都要跑。
    renames: dict[str, str] = {}
    deleted_files: list[str] = []
    if diff_file:
        changed_files_with_lines, renames, deleted_files = change_detector.parse_pr_diff_file(
            diff_file, base_content_getter=base_content_getter
        )
        print(f"Parsed {len(changed_files_with_lines)} changed files:")
        for file_path, line_set in changed_files_with_lines.items():
            print(f"  {adapter.repo_name}/{file_path}: {TestSelector._format_line_range(list(line_set))}")

        # detect_renames already filters to product code prefix only
        if renames:
            print(f"\n=== Detected {len(renames)} Product Code Renamed File(s) - Using File-Level Matching ===")
            for old_path, new_path in renames.items():
                print(f"  {old_path} -> {new_path}")

        if deleted_files:
            print(
                f"\n=== Detected {len(deleted_files)} Product Code Deleted File(s) - Using File-Level Matching ==="
            )
            for path in deleted_files:
                print(f"  {path}")

    if changed_files_with_lines or renames or deleted_files:
        # Select test cases by precision matching
        print("\n=== Selecting Affected Test Cases ===")
        test_selector = TestSelector(selector.test_case_map, adapter)

        # Renamed/deleted files are already excluded from changed_files by
        # parse_git_diff; they are matched at file level below
        normal_files = changed_files_with_lines

        # Process normal files with precision matching
        if normal_files:
            selected, expand_reason = test_selector.select_tests(
                normal_files,
                min_affected_lines=args.min_affected,
                source_dir=str(source_dir),
                enable_line_match=args.enable_line_match,
                enable_function_match=args.enable_function_match,
                enable_file_match=False,  # File-level matching reserved for renamed/deleted files only
                enable_skip_imports=args.skip_imports,
                base_content_getter=base_content_getter,
                # Opt-in per-path file-level fallback: a changed file whose body coverage is
                # not recorded (e.g. a @triton.jit kernel) would otherwise be dropped.
                enable_file_fallback=args.enable_file_fallback,
            )

        # Process renamed/deleted files: file-level matching with the base path
        file_level_paths = [(p, f"{p} -> {n}") for p, n in renames.items()]
        file_level_paths += [(p, p) for p in deleted_files]
        for path, label in file_level_paths:
            fl_selected, fl_expand = test_selector.select_tests(
                {path: set()},
                min_affected_lines=args.min_affected,
                source_dir=str(source_dir),
                enable_line_match=False,  # Disable line match for file-level matching
                enable_function_match=False,  # Disable function match for file-level matching
                enable_file_match=True,  # Enable file match for renamed/deleted files
                enable_skip_imports=args.skip_imports,
            )
            selected.extend(fl_selected)
            expand_reason += fl_expand
            # Print file-level matched test cases (even when empty, for diagnosis)
            print(f"\n=== File-Level Matched Tests for {label} ===")
            if fl_selected:
                for test_name, _, _ in fl_selected:
                    print(f"  {test_name}")
            else:
                print("  (0 tests matched: no coverage data for this path in test_case_map)")

        # Deduplicate
        seen = set()
        deduped = []
        for item in selected:
            if item[0] not in seen:
                seen.add(item[0])
                deduped.append(item)
        selected = deduped

        test_selector.print_selection(
            selected, changed_files_with_lines, min_affected_lines=args.min_affected, expand_reason=expand_reason
        )

        # Per changed product path: report the paths completed by the file-level
        # fallback and the paths with no recommendation at all, so a mixed PR
        # (e.g. a Triton kernel plus a Python wrapper) cannot silently under-test.
        file_level_fallback_paths = test_selector.file_level_fallback_paths
        uncovered_paths = test_selector.uncovered_paths
        if file_level_fallback_paths or uncovered_paths:
            print("\n=== Per-Path Recommendation Coverage ===")
            for path in file_level_fallback_paths:
                print(f"  [file-level fallback] {path}: no line/function match, file-level tests recommended")
            for path in uncovered_paths:
                print(f"  [uncovered] {path}: no test recommended for this changed path")
    else:
        print("\n=== No product source code changes found ===")

    # ===== Merge results =====
    # Base set: 覆盖率精准匹配结果（csrc / triton 算子映射结果在下方并入）
    base_selected = selected

    # Merge csrc operator mapping results
    if csrc_selected:
        existing = {s[0] for s in base_selected}
        added = 0
        for test_name in csrc_selected:
            if test_name not in existing:
                base_selected.append((test_name, {}, 0))
                existing.add(test_name)
                added += 1
        print(f"\n=== CSRC Operator Mapping Tests Added: {added} ===")

    # Merge C++ static mapping results
    if cpp_static_selected:
        existing = {s[0] for s in base_selected}
        added = 0
        for test_name in cpp_static_selected:
            if test_name not in existing:
                base_selected.append((test_name, {}, 0))
                existing.add(test_name)
                added += 1
        print(f"\n=== C++ Static Mapping Tests Added: {added} ===")

    # Merge workflow yml mapping results（PR 改动 tests/ 反查到的引用 yml）
    if workflow_selected:
        existing = {s[0] for s in base_selected}
        added = 0
        for yml_name in workflow_selected:
            if yml_name not in existing:
                base_selected.append((yml_name, {}, 0))
                existing.add(yml_name)
                added += 1
        print(f"\n=== Workflow Test Mapping YML Added: {added} ===")

    # Add new test files
    existing_test_names = {s[0] for s in base_selected}
    for test_name in new_test_files:
        if test_name not in existing_test_names:
            base_selected.append((test_name, {}, 0))
            existing_test_names.add(test_name)

    if new_test_files:
        print(f"\n=== New Test Files Added: {len(new_test_files)} ===")
        print(f"  {new_test_files}")

    # Remove deleted test files
    if deleted_test_files:
        print(f"\n=== Deleted Test Files Removed: {len(deleted_test_files)} ===")
        print(f"  {deleted_test_files}")
        deleted_set = set(deleted_test_files)
        base_selected = [
            (name, detail, count)
            for name, detail, count in base_selected
            if name not in deleted_set and not any(name.startswith(d) for d in deleted_set)
        ]

    # ===== Output results =====
    test_names = [s[0] for s in base_selected]
    if test_names:
        print(f"\n=== Recommended Test Cases ({len(test_names)} tests) ===")
        print(test_names)
    else:
        print("\n=== No Test Cases Recommended ===")

    # Always write output file (even if empty); --output wins, default is next to the repo root
    output_file = Path(args.output) if args.output else BASE_DIR / "recommended_pytest_paths.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        for test_name in test_names:
            f.write(test_name + "\n")
    print(f"\nResults saved to: {output_file}")

    _write_github_output({
        # Changed product paths (product-code prefix stripped) with no recommendation
        # at all, even after the file-level fallback: the caller should force a full
        # run for them. Empty when every changed path produced a recommendation.
        "uncovered-files": ",".join(uncovered_paths),
        # Changed product paths recommended through the file-level fallback.
        "file-level-fallback-files": ",".join(file_level_fallback_paths),
    })

    # Write new test files to a separate file when requested (append-table workflow)
    if args.new_tests_output:
        new_tests_path = _resolve_abs(BASE_DIR, args.new_tests_output)
        with open(new_tests_path, "w", encoding="utf-8") as f:
            for test_name in new_test_files:
                f.write(test_name + "\n")
        print(f"New test files ({len(new_test_files)}) saved to: {new_tests_path}")


if __name__ == "__main__":
    main()
