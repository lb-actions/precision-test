"""TestSelector - 基于代码变更选择受影响测试用例（行级/函数级粒度）。

功能：
- 路径规范化：通用版（adapter.normalize_changed_path，兼容 PRODUCT_PREFIX 与 '{repo_name}/'）
- 源文件解析：adapter.resolve_source_file（source_dir/<repo_name>/<rel_path>）
- PR 变更函数从 base 源码提取，避免使用变更后源码造成行号漂移
- 函数级匹配使用 Map 构建期保存的限定函数名；展示行号取覆盖行与变更行的交集
- 单路由：能归类到函数的变更行只走函数级匹配，归不到函数的行才走行级匹配
"""

from collections import defaultdict
from pathlib import Path

from .function_parser import FunctionParser
from .coverage_selector import normalize_functions
from .repos.base import RepoAdapter


def _normalize_map_functions(test_case_map: dict) -> dict:
    """兼容旧 Map 结构：把每条用例的 functions 归一化为 {文件: {限定函数名}}。

    load_map() 加载时已做同样处理，这里兜底“外部 json.load 后直接注入”的场景：
    - 无 functions 键 -> 空映射（函数级匹配降级，行级/文件级照常）
    - {函数名: [行号...]} 行号版 -> 取键
    - [{"name": ...}] 对象列表 -> 取 name 字段
    """
    if not isinstance(test_case_map, dict):
        return test_case_map
    for data in test_case_map.values():
        if not isinstance(data, dict):
            continue
        raw = data.get("functions")
        already_normalized = isinstance(raw, dict) and all(
            isinstance(names, (set, frozenset)) and all(isinstance(name, str) for name in names)
            for names in raw.values()
        )
        if not already_normalized:
            data["functions"] = normalize_functions(raw)
    return test_case_map


class TestSelector:
    """测试选择器 - 根据代码变更选择要运行的测试用例（行级/函数级粒度）"""

    #: 公共函数阈值：被 ≥ 80% 用例覆盖的函数 / 变更行视为「公共启动路径」。
    #: 改动这类代码时推荐必然接近全量，属预期行为而非选测异常，日志中显式标注以便解读。
    PUBLIC_FUNCTION_RATIO = 0.8

    @staticmethod
    def _is_public(count: int, total: int) -> bool:
        """整数精确比较 count/total >= 80%，避免浮点阈值与展示四舍五入口径不一致。"""
        return count * 5 >= total * 4

    @staticmethod
    def _format_ratio(count: int, total: int) -> str:
        """展示按 1 位小数向下截断，与 _is_public 的整数比较严格同口径。

        不能用四舍五入：343/429 四舍五入后显示 80.0%，但整数比较并不达标，
        会出现「显示 80% 却说没到阈值」的矛盾。向下截断后显示值永远不会虚高，
        凡是显示 >=80.0% 的条目，_is_public 必然为真。
        """
        return f"{(count * 1000) // total / 10:.1f}%"

    def __init__(self, test_case_map: dict, adapter: RepoAdapter):
        self.test_case_map = _normalize_map_functions(test_case_map)
        self.adapter = adapter
        #: 公共函数覆盖广度缓存：{（文件, 限定函数名): 覆盖它的用例数}，首次使用时构建
        self._function_breadth: dict[tuple[str, str], int] | None = None
        #: Per changed product path diagnostics, accumulated over select_tests() calls:
        #: {normalized_path: {"tests": set(test names), "file_level_fallback": bool}}
        self.path_diagnostics: dict[str, dict] = {}

    @property
    def file_level_fallback_paths(self) -> list[str]:
        """Changed product paths that were recommended via the file-level fallback."""
        return [p for p, d in self.path_diagnostics.items() if d["file_level_fallback"]]

    @property
    def uncovered_paths(self) -> list[str]:
        """Changed product paths with no recommendation at all (after the file-level fallback)."""
        return [p for p, d in self.path_diagnostics.items() if not d["tests"]]

    def _build_function_breadth(self) -> dict[tuple[str, str], int]:
        """统计 Map 中每个 (文件, 限定函数名) 被多少个用例覆盖（带缓存）。"""
        if self._function_breadth is None:
            breadth: dict[tuple[str, str], int] = defaultdict(int)
            for data in self.test_case_map.values():
                for covered_file, covered_functions in (data.get("functions") or {}).items():
                    for func_name in covered_functions:
                        breadth[(covered_file, func_name)] += 1
            self._function_breadth = dict(breadth)
        return self._function_breadth

    def _report_public_functions(
        self, changed_functions: dict, normalized_changed: dict[str, set[int]] | None = None
    ) -> list[tuple[str, str, int]]:
        """标注被 ≥ 80% 用例覆盖的变更函数 / 变更行（公共启动路径）。

        返回命中的 [(文件, 定位, 覆盖用例数)]，按覆盖用例数降序；未命中返回空列表。
        定位：函数级分支为限定函数名，逐行分支为 "line:N"。
        仅打印诊断信息，不改变选测结果。

        三级判断（任一命中即提示「预期推荐接近全量」）：
        1. 逐函数：单个函数被 ≥ 80% 的用例覆盖（如引擎启动必经路径）；
        2. 并集：多个变更函数各自未达阈值，但覆盖它们的用例去重并集 ≥ 80%
           （如 V1/V2 worker 的 __init__ 各覆盖约一半，合起来接近全量）；
        3. 逐行：某条变更行本身被 ≥ 80% 的用例覆盖（模块级 / 类体赋值等
           归不到函数的代码，只走行级匹配）。
        """
        if not self.test_case_map:
            return []
        total_tests = len(self.test_case_map)
        breadth = self._build_function_breadth()
        hits = []
        union: set[str] = set()
        for changed_file, func_to_lines in changed_functions.items():
            for func_name in func_to_lines:
                key = (changed_file, func_name)
                if key not in breadth:
                    continue
                union.update(self._tests_covering(key))
                count = breadth[key]
                if self._is_public(count, total_tests):
                    hits.append((changed_file, func_name, count))
        if hits:
            hits.sort(key=lambda x: (-x[2], x[0], x[1]))
            print(
                f"  [Public function] {len(hits)} changed function(s) are covered by "
                f">= {self.PUBLIC_FUNCTION_RATIO:.0%} of tests ({total_tests} total):"
                " recommendation is expected to approach the full suite"
            )
            for changed_file, func_name, count in hits:
                print(
                    f"      {count}/{total_tests} ({self._format_ratio(count, total_tests)})"
                    f"  {changed_file} :: {func_name}"
                )
            return hits
        # 逐函数未达阈值，但去重并集达到：同样会推荐接近全量
        if self._is_public(len(union), total_tests):
            print(
                f"  [Public function] no single changed function reaches {self.PUBLIC_FUNCTION_RATIO:.0%},"
                f" but together they are covered by {len(union)}/{total_tests}"
                f" ({self._format_ratio(len(union), total_tests)}) of tests:"
                " recommendation is expected to approach the full suite"
            )
            union_hits = [
                (changed_file, func_name, breadth[(changed_file, func_name)])
                for changed_file, func_to_lines in changed_functions.items()
                for func_name in func_to_lines
                if (changed_file, func_name) in breadth
            ]
            union_hits.sort(key=lambda x: (-x[2], x[0], x[1]))
            for changed_file, func_name, count in union_hits:
                print(
                    f"      {count}/{total_tests} ({self._format_ratio(count, total_tests)})"
                    f"  {changed_file} :: {func_name}"
                )
            return union_hits
        # 逐行：归不到函数的变更行（模块级 / 类体）被绝大多数用例覆盖
        if normalized_changed:
            line_hits = []
            for changed_file, changed_lines in normalized_changed.items():
                for line in sorted(changed_lines):
                    count = len(self._tests_covering_line(changed_file, line))
                    if self._is_public(count, total_tests):
                        line_hits.append((changed_file, f"line:{line}", count))
            if line_hits:
                print(
                    f"  [Public line] {len(line_hits)} changed line(s) are covered by "
                    f">= {self.PUBLIC_FUNCTION_RATIO:.0%} of tests ({total_tests} total):"
                    " recommendation is expected to approach the full suite"
                )
                for changed_file, label, count in line_hits:
                    print(
                        f"      {count}/{total_tests} ({self._format_ratio(count, total_tests)})"
                        f"  {changed_file}:{label[len('line:'):]}"
                    )
                return line_hits
        return []

    def _tests_covering(self, key: tuple[str, str]) -> set[str]:
        """返回 Map 中覆盖指定 (文件, 限定函数名) 的用例名集合。"""
        covered = set()
        for test_case, data in self.test_case_map.items():
            if key[1] in (data.get("functions") or {}).get(key[0], set()):
                covered.add(test_case)
        return covered

    def _tests_covering_line(self, changed_file: str, line: int) -> set[str]:
        """返回 Map 中覆盖指定 (文件, 行号) 的用例名集合。"""
        covered = set()
        for test_case, data in self.test_case_map.items():
            if line in (data.get("files") or {}).get(changed_file, set()):
                covered.add(test_case)
        return covered

    def select_tests(
        self,
        changed_files_with_lines: dict[str, set[int]],
        min_affected_lines: int = 1,
        source_dir: str | None = None,
        enable_line_match: bool = True,
        enable_function_match: bool = True,
        enable_file_match: bool = True,
        enable_skip_imports: bool = False,
        base_content_getter=None,
        enable_file_fallback: bool = False,
    ) -> tuple[list[tuple[str, dict[str, set[int]], int]], str]:
        """
        基于变更文件选择受影响的测试用例，支持 3 种匹配粒度：
        - 行级匹配：变更行与覆盖行的精确交集
        - 函数级匹配：「文件路径 + 限定函数名」与 Map 中保存的覆盖函数匹配
        - 文件级匹配：覆盖该文件的任意行即匹配

        行级与函数级并行执行后合并去重，每个变更行只走一条路由：能从 base 源码
        归类到函数、且该函数名在 Map 中存在（函数级匹配有机会命中）的变更行只由
        函数级匹配负责选中；其余变更行（模块级、类体赋值，以及 Map 中不存在的函数）
        由行级匹配兜底选中；展示与计数仍取该用例覆盖的全部变更行。
        仅当两者都找不到测试时才尝试文件级。

        Args:
            changed_files_with_lines: 变更文件及其行号 {filepath: {lineno, ...}}
            min_affected_lines: 最小受影响行数，低于此值不选择（仅行级路由生效）
            source_dir: 源代码目录，用于函数/文件级展开
            enable_line_match: 是否启用行级匹配
            enable_function_match: 是否启用函数级匹配
            enable_file_match: 是否启用文件级匹配
            enable_skip_imports: 是否跳过 import 语句行（仅函数级匹配有效）
            base_content_getter: PR base 文件内容回调；提供时以其识别变更函数，避免行号漂移
            enable_file_fallback: 是否对「行级/函数级均无推荐」的变更路径做文件级兜底
                （coverage.py 记录不到 @triton.jit kernel 函数体时使用）

        Returns:
            (selected_tests, expand_reason)
            - selected_tests: [(test_case_name, {filepath: {covered_lines}}, total_affected_lines), ...]
            - expand_reason: 展开原因（'' 表示无展开，'line'/'function'/'file' 表示所用粒度）
        """
        selected = []
        expand_reason = ""

        # 规范化变更文件路径：剥离 PRODUCT_PREFIX 或 '{repo_name}/' 前缀（通用版）
        normalized_changed = {}
        for f, lines in changed_files_with_lines.items():
            normalized_changed[self.adapter.normalize_changed_path(f)] = lines

        # ----- Stage 0: 从 base 源码识别变更函数，并据此划分每个变更行的路由 -----
        # PR 使用 base 源码识别变更函数；Map 中的覆盖函数也来自构建期源码快照。
        changed_functions = {}  # {filepath: {qualified_func_name: Set[linenos]}}
        function_match_available = enable_function_match and bool(source_dir or base_content_getter)
        if function_match_available:
            for changed_file, changed_lines in normalized_changed.items():
                if base_content_getter:
                    base_path = f"{self.adapter.product_code_prefix}{changed_file}"
                    base_source = base_content_getter(base_path)
                    line_to_function = FunctionParser.get_lines_functions_from_source(
                        base_source, changed_lines, base_path,
                    )
                else:
                    source_file = self.adapter.resolve_source_file(Path(source_dir), changed_file)
                    if not source_file:
                        continue
                    line_to_function = FunctionParser.get_lines_functions(
                        str(source_file), changed_lines, skip_imports=enable_skip_imports,
                    )

                func_to_lines = defaultdict(set)
                for line, func_name in line_to_function.items():
                    func_to_lines[func_name].add(line)

                if func_to_lines:
                    changed_functions[changed_file] = func_to_lines

        # 公共启动路径标注：改动被绝大多数用例覆盖的函数 / 行时推荐必然接近全量，
        # 提前显式说明，避免被误读为选测异常（仅打印，不影响下方路由与选中结果）
        self._report_public_functions(changed_functions, normalized_changed)

        # Map 中每个文件"可被匹配到"的函数名集合：函数级匹配只会命中这些名字。
        # 仅凭源码把行归到函数还不够——若该函数名在 Map 中完全不存在（构建后改名、
        # 新增函数），这些行移出行级路由后必然无人认领，因此仍留在行级路由兜底，
        # 避免整批静默丢用例。
        known_funcs = defaultdict(set)  # {filepath: {限定函数名, ...}}
        for data in self.test_case_map.values():
            for covered_file, covered_functions in data.get("functions", {}).items():
                if covered_functions:
                    known_funcs[covered_file].update(covered_functions)

        # 单路由：能归类到"Map 已知函数"的变更行只由函数级匹配负责，其余行走行级匹配
        line_route = {}  # {filepath: 实际参与行级选中的变更行}
        for changed_file, changed_lines in normalized_changed.items():
            func_to_lines = changed_functions.get(changed_file)
            known = known_funcs.get(changed_file) or set()
            if func_to_lines and known:
                routable_lines = set()
                unknown_funcs = set()
                for func_name, lines in func_to_lines.items():
                    if func_name in known:
                        routable_lines.update(lines)
                    else:
                        unknown_funcs.add(func_name)
                line_route[changed_file] = changed_lines - routable_lines
                if enable_line_match:
                    print(
                        f"  [Route] {changed_file}: {len(routable_lines)} lines -> function match,"
                        f" {len(line_route[changed_file])} lines -> line match"
                    )
                    if unknown_funcs:
                        print(
                            f"  [Route] {changed_file}: function(s) not in Map, fallback to line"
                            f" match: {', '.join(sorted(unknown_funcs))}"
                        )
            else:
                line_route[changed_file] = changed_lines

        # source_dir + skip_imports 模式下，函数级展示沿用旧行为：剔除 import 行
        import_exclude = {}  # {filepath: import 行}
        if enable_skip_imports and source_dir:
            for changed_file in changed_functions:
                source_file = self.adapter.resolve_source_file(Path(source_dir), changed_file)
                if source_file:
                    import_exclude[changed_file] = FunctionParser._get_import_lines(str(source_file))

        # ===== 行级匹配 + 函数级匹配（并行执行，合并去重） =====
        line_results = []  # [(test_case, affected_detail, total_lines)]
        func_results = []  # [(test_case, affected_detail, total_lines)]

        # ----- Stage 1: 行级匹配（仅对走行级路由的变更行判定选中） -----
        if enable_line_match:
            for test_case, data in self.test_case_map.items():
                covered_files = data["files"]  # {filepath: {lineno, ...}}

                # 是否覆盖了任一行级路由的变更行
                route_hit = False
                for changed_file, route_lines in line_route.items():
                    if not route_lines:
                        continue
                    covered_lines = covered_files.get(changed_file)
                    if covered_lines and (route_lines & covered_lines):
                        route_hit = True
                        break

                if not route_hit:
                    continue

                # 展示与计数仍取该用例覆盖的全部变更行（含已归函数路由的行），与旧行为一致
                affected_detail, total_lines = self._covered_changed_detail(test_case, normalized_changed)
                if total_lines >= min_affected_lines:
                    line_results.append((test_case, affected_detail, total_lines))

            # 按受影响行数排序（多者在前）
            line_results.sort(key=lambda x: x[2], reverse=True)

        # ----- Stage 2: 函数级匹配（已归类到函数的变更行由此负责） -----
        if changed_functions:
            seen_func = set()
            for changed_file, func_to_lines in changed_functions.items():
                for func_name in func_to_lines:
                    # key 包含文件路径和限定函数名，避免跨文件及同名函数误匹配。
                    for test_case, data in self.test_case_map.items():
                        if test_case in seen_func:
                            continue
                        # functions 只保存函数名集合，命中即表示该用例覆盖此限定函数
                        if func_name not in data.get("functions", {}).get(changed_file, set()):
                            continue
                        seen_func.add(test_case)
                        affected_detail, total_lines = self._covered_changed_detail(
                            test_case, normalized_changed, exclude_lines=import_exclude,
                        )
                        func_results.append(
                            (
                                test_case,
                                affected_detail,
                                # 行级无交集时给固定分：Map 不再保存函数内行号
                                total_lines or 1,
                            )
                        )
                        print(
                            f"  [Function match] {test_case} covers function '{func_name}' in"
                            f" {changed_file}"
                        )

            func_results.sort(key=lambda x: x[2], reverse=True)

        # ===== 合并行级与函数级结果，去重 =====
        if line_results or func_results:
            # 按测试用例去重，保留行级结果（更精确）
            seen = set()
            for test_case, affected_detail, total_lines in line_results:
                if test_case not in seen:
                    seen.add(test_case)
                    selected.append((test_case, affected_detail, total_lines))

            # 添加函数级独占结果
            for test_case, affected_detail, total_lines in func_results:
                if test_case not in seen:
                    seen.add(test_case)
                    selected.append((test_case, affected_detail, total_lines))

            # 按受影响行数排序
            selected.sort(key=lambda x: x[2], reverse=True)

            if selected:
                print(
                    f"  Line match: {len(line_results)} tests, Function match: {len(func_results)} tests, "
                    f"Total: {len(selected)} tests"
                )
                expand_reason = "line+function"

        # Tests recommended by line-level / function-level matching (before any
        # file-level stage), used to attribute recommendations per changed path.
        precise_names = {test_case for test_case, _, _ in selected}

        # ===== Stage 3: 文件级匹配 =====
        if not selected and enable_file_match:
            print("  Using file-level matching (renamed/deleted files)...")
            expand_reason = "file"

            # 文件级匹配：覆盖变更文件的任意测试即被选择
            for test_case, data in self.test_case_map.items():
                covered_files = data["files"]

                for changed_file in normalized_changed:
                    if changed_file in covered_files:
                        covered_lines = covered_files[changed_file]
                        if covered_lines:
                            selected.append((test_case, {changed_file: covered_lines}, len(covered_lines)))
                            break

            # 去重：同一测试用例只选择一次
            if selected:
                seen = set()
                deduplicated = []
                for s in selected:
                    if s[0] not in seen:
                        seen.add(s[0])
                        deduplicated.append(s)
                selected = deduplicated

            selected.sort(key=lambda x: x[2], reverse=True)

        # ===== Stage 4: per-path tracking + file-level fallback =====
        # Recommendations are tracked per changed product path: a path whose changed
        # lines match nothing at line/function level (e.g. a change inside a
        # @triton.jit kernel body, which coverage.py cannot record) must not be
        # silently dropped while other paths keep the overall list non-empty.
        # Such a path is either completed by a file-level fallback or reported as
        # uncovered through path_diagnostics / uncovered_paths.
        precise_matches = self._precise_matches_by_path(
            line_route, changed_functions, enable_line_match
        )
        file_level_names = {test_case for test_case, _, _ in selected} - precise_names
        seen_names = {test_case for test_case, _, _ in selected}
        fallback_selected: list[tuple[str, dict[str, set[int]], int]] = []
        for changed_file in normalized_changed:
            file_matches = self._file_level_matches(changed_file)
            recommended = set(precise_matches.get(changed_file, set()) & precise_names)
            if file_level_names:
                recommended |= {test_case for test_case, _, _ in file_matches} & file_level_names
            used_fallback = False
            if not recommended and enable_file_fallback and file_matches:
                used_fallback = True
                recommended = {test_case for test_case, _, _ in file_matches}
                for test_case, covered_lines, total_lines in file_matches:
                    if test_case not in seen_names:
                        seen_names.add(test_case)
                        fallback_selected.append((test_case, {changed_file: covered_lines}, total_lines))
                print(
                    f"  [File-level fallback] {changed_file}: no line/function match,"
                    f" recommending {len(file_matches)} test(s) covering the file"
                )
            self._record_path_diagnostics(changed_file, recommended, used_fallback)

        if fallback_selected:
            fallback_selected.sort(key=lambda x: x[2], reverse=True)
            selected.extend(fallback_selected)

        return selected, expand_reason

    def _precise_matches_by_path(
        self,
        line_route: dict[str, set[int]],
        changed_functions: dict[str, dict[str, set[int]]],
        enable_line_match: bool,
    ) -> dict[str, set[str]]:
        """Map entries matching each changed path at line or function level.

        Mirrors the routing of Stage 1 / Stage 2 so a recommendation can be
        attributed to the changed path that actually produced it.
        """
        matches: dict[str, set[str]] = {}
        for test_case, data in self.test_case_map.items():
            covered_files = data["files"]
            covered_functions = data.get("functions", {})
            if enable_line_match:
                for changed_file, route_lines in line_route.items():
                    if not route_lines:
                        continue
                    covered_lines = covered_files.get(changed_file)
                    if covered_lines and (route_lines & covered_lines):
                        matches.setdefault(changed_file, set()).add(test_case)
            for changed_file, func_to_lines in changed_functions.items():
                known = covered_functions.get(changed_file)
                if not known:
                    continue
                for func_name in func_to_lines:
                    if func_name in known:
                        matches.setdefault(changed_file, set()).add(test_case)
        return matches

    def _file_level_matches(self, changed_file: str) -> list[tuple[str, set[int], int]]:
        """Every map entry covering changed_file at all (any line or function)."""
        matches = []
        for test_case, data in self.test_case_map.items():
            covered_lines = set(data["files"].get(changed_file) or ())
            covered_functions = data.get("functions", {}).get(changed_file)
            if not covered_lines and not covered_functions:
                continue
            matches.append((test_case, covered_lines, len(covered_lines)))
        return matches

    def _record_path_diagnostics(
        self, path: str, tests: set[str], file_level_fallback: bool
    ) -> None:
        """Accumulate the per-path recommendation state across select_tests() calls."""
        entry = self.path_diagnostics.get(path)
        if entry is None:
            self.path_diagnostics[path] = {
                "tests": set(tests),
                "file_level_fallback": file_level_fallback,
            }
            return
        entry["tests"] |= tests
        entry["file_level_fallback"] = entry["file_level_fallback"] or file_level_fallback

    def _covered_changed_detail(
        self,
        test_case: str,
        normalized_changed: dict[str, set[int]],
        exclude_lines: dict[str, set[int]] | None = None,
    ) -> tuple[dict[str, set[int]], int]:
        """计算用例覆盖的变更行（仅用于展示与计数，不参与路由判定）。

        Returns:
            ({filepath: covered ∩ changed}, 总行数)；总行数按行号去重，与旧行为一致。
        """
        covered_files = self.test_case_map[test_case]["files"]
        detail = {}
        all_lines = set()
        for changed_file, changed_lines in normalized_changed.items():
            if exclude_lines:
                changed_lines = changed_lines - exclude_lines.get(changed_file, set())
            covered_lines = covered_files.get(changed_file)
            if not covered_lines:
                continue
            intersected_lines = changed_lines & covered_lines
            if intersected_lines:
                detail[changed_file] = intersected_lines
                all_lines.update(intersected_lines)
        return detail, len(all_lines)

    def print_selection(
        self,
        selected: list[tuple[str, dict[str, set[int]], int]],
        changed_files: dict[str, set[int]],
        min_affected_lines: int = 1,
        expand_reason: str = "",
    ):
        """打印选择结果"""
        total_changed_lines = sum(len(v) for v in changed_files.values())

        print("\n" + "=" * 70)
        print(f"Code changes: {len(changed_files)} files, {total_changed_lines} lines")

        # 展示展开原因
        gran_names = {
            "line": "Line match",
            "function": "Function match",
            "file": "File match",
            "line+function": "Line+Function match",
        }
        gran_detail_titles = {
            "line": "Details (Line match)",
            "function": "Details (Function match)",
            "file": "Details (File match)",
            "line+function": "Details (Line+Function match)",
        }
        if expand_reason and expand_reason in gran_names:
            print(f"Selected: {len(selected)} test cases ({gran_names[expand_reason]})")
        else:
            print(f"Selected: {len(selected)} test cases (min affected: {min_affected_lines} lines)")
        print("=" * 70)

        if not selected:
            print("\nNo test cases cover the changed code lines!")
            print(f"Change details: {self._format_changed_files(changed_files)}")
            return

        print(f"\n{'#':<4} {'Test Case':<50} {'Affected Lines'}")
        print("-" * 70)

        for i, (test_case, affected_detail, total_lines) in enumerate(selected, 1):
            # 构建覆盖行展示
            line_parts = []
            for filepath, lines in sorted(affected_detail.items()):
                line_parts.append(self._format_line_range(sorted(lines)))
            line_display = f" ({', '.join(line_parts)})" if line_parts else ""
            print(f"{i:<4} {test_case:<50} {total_lines}{line_display}")

        print(f"\n{gran_detail_titles.get(expand_reason, 'Details')}:")
        for test_case, affected_detail, total_lines in selected[:10]:
            print(f"\n  {test_case} ({total_lines} lines):")
            for filepath, lines in sorted(affected_detail.items()):
                line_str = self._format_line_range(sorted(lines))
                print(f"    - {filepath}: {line_str}")

    @staticmethod
    def _format_line_range(lines: list[int]) -> str:
        """将行号列表压缩为区间表示"""
        if not lines:
            return ""

        lines = sorted(set(lines))
        ranges = []
        start = lines[0]
        end = lines[0]

        for line in lines[1:]:
            if line == end + 1:
                end = line
            else:
                if start == end:
                    ranges.append(str(start))
                else:
                    ranges.append(f"{start}-{end}")
                start = end = line

        if start == end:
            ranges.append(str(start))
        else:
            ranges.append(f"{start}-{end}")

        return ", ".join(ranges)

    def _format_changed_files(self, changed_files: dict[str, set[int]]) -> str:
        """格式化变更文件"""
        result = []
        for f, lines in sorted(changed_files.items()):
            if len(lines) > 10:
                result.append(f"{f}: {len(lines)} lines")
            else:
                result.append(f"{f}: {sorted(lines)}")
        return ", ".join(result[:5]) + ("..." if len(changed_files) > 5 else "")
