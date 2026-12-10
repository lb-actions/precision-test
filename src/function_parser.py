"""Python 函数解析（独立模块）。

- get_function_ranges: 解析文件，返回 限定函数名 -> [(start_line, end_line), ...]
- get_covered_functions: 将覆盖行归入限定函数名
- _get_import_lines: 获取 import 语句行号
- get_lines_functions: 查询行号所属的限定函数名

get_lines_functions 将全部函数区间展平为按起始行排序的单一区间列表，
对每个查询行做一次线性扫描即可匹配，避免：
- 每个函数集合展开（O(函数数 x 区间长度) 内存）
- O(lines x functions) 双重循环

语义：嵌套函数中外层起始行更小先被匹配（与 ast.walk 父节点先于子节点的顺序一致）。
"""

import ast
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path


class FunctionParser:
    """Python 函数解析器 - 获取函数与分支的行号范围"""

    #: filepath -> {限定函数名: [(start, end), ...]}
    #: 构建 test_case_map 时同一源文件被数百个用例反复覆盖，
    #: 函数区间只与源文件内容有关，缓存后避免重复读盘与 ast.parse。
    _ranges_cache: dict[str, dict[str, list[tuple[int, int]]]] = {}

    @staticmethod
    def clear_cache() -> None:
        """清空函数区间缓存（源文件变更后调用）。"""
        FunctionParser._ranges_cache.clear()

    @staticmethod
    def get_function_ranges(filepath: str) -> dict[str, list[tuple[int, int]]]:
        """解析文件，返回 限定函数名 -> [(start_line, end_line), ...]。"""
        cached = FunctionParser._ranges_cache.get(filepath)
        if cached is not None:
            return cached
        try:
            with open(filepath, encoding="utf-8") as f:
                source = f.read()
        except Exception as e:
            print(f"  Warning: Failed to parse function definition {filepath}: {e}")
            return {}
        ranges = FunctionParser.get_function_ranges_from_source(source, filepath)
        FunctionParser._ranges_cache[filepath] = ranges
        return ranges

    @staticmethod
    def get_function_ranges_from_source(source: str, filename: str = "<unknown>") -> dict[str, list[tuple[int, int]]]:
        """从源码文本提取限定函数名及区间，限定名包含外层函数和类。"""
        function_ranges = defaultdict(list)
        try:
            tree = ast.parse(source, filename=filename)
        except Exception as e:
            print(f"  Warning: Failed to parse function definition {filename}: {e}")
            return function_ranges

        def visit(node, parents):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, parents + [child.name])
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualified_name = ".".join(parents + [child.name])
                    function_ranges[qualified_name].append((child.lineno, child.end_lineno or child.lineno))
                    visit(child, parents + [child.name])
                else:
                    visit(child, parents)

        visit(tree, [])
        return function_ranges

    @staticmethod
    def get_covered_functions(filepath: str, covered_lines: set[int]) -> dict[str, set[int]]:
        """按构建期源码将覆盖行归入限定函数名。"""
        if not covered_lines:
            return {}
        return FunctionParser._assign_lines_to_functions(
            FunctionParser.get_function_ranges(filepath), covered_lines
        )

    @staticmethod
    def get_covered_functions_from_source(
        source: str,
        covered_lines: set[int],
        filename: str = "<unknown>",
    ) -> dict[str, set[int]]:
        """返回 限定函数名 -> 该函数区间内的覆盖行；模块级和类级行不归入函数。"""
        if not covered_lines:
            return {}
        return FunctionParser._assign_lines_to_functions(
            FunctionParser.get_function_ranges_from_source(source, filename), covered_lines
        )

    @staticmethod
    def _assign_lines_to_functions(
        function_ranges: dict[str, list[tuple[int, int]]],
        covered_lines: set[int],
    ) -> dict[str, set[int]]:
        """把覆盖行归入函数区间，返回 限定函数名 -> 区间内的覆盖行。"""
        covered_functions: dict[str, set[int]] = {}
        sorted_lines = sorted(set(covered_lines))
        for func_name, ranges in function_ranges.items():
            function_lines = set()
            for start, end in ranges:
                index = bisect_left(sorted_lines, start)
                for line in sorted_lines[index:]:
                    if line > end:
                        break
                    function_lines.add(line)
            if function_lines:
                covered_functions[func_name] = function_lines
        return covered_functions

    @staticmethod
    def _get_import_lines(filepath: str) -> set[int]:
        """
        获取文件中所有 import 语句行号。
        """
        import_lines = set()
        try:
            with open(filepath, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=filepath)
            return FunctionParser._import_lines_from_tree(tree)
        except Exception:
            pass
        return import_lines

    @staticmethod
    def _import_lines_from_tree(tree: ast.AST | None) -> set[int]:
        """从已解析的 AST 提取 import 语句行号（含多行 import 的续行）。"""
        import_lines: set[int] = set()
        if tree is None:
            return import_lines
        try:
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    import_lines.add(node.lineno)
                    if hasattr(node, "end_lineno") and node.end_lineno:
                        import_lines.update(range(node.lineno, node.end_lineno + 1))
        except Exception:
            pass
        return import_lines

    @staticmethod
    def get_lines_functions(
        filepath: str,
        lines: set[int],
        skip_imports: bool = False,
        function_ranges: dict[str, list[tuple[int, int]]] | None = None,
    ) -> dict[int, str]:
        """查询行号所属的限定函数名，可复用预解析区间。"""
        if function_ranges is None:
            function_ranges = FunctionParser.get_function_ranges(filepath)
        return FunctionParser._match_lines_to_functions(lines, function_ranges)

    @staticmethod
    def get_lines_functions_from_source(
        source: str,
        lines: set[int],
        filename: str = "<unknown>",
    ) -> dict[int, str]:
        """从指定版本的源码文本查询行号所属的限定函数名。"""
        function_ranges = FunctionParser.get_function_ranges_from_source(source, filename)
        return FunctionParser._match_lines_to_functions(lines, function_ranges)

    @staticmethod
    def _match_lines_to_functions(
        lines: set[int],
        function_ranges: dict[str, list[tuple[int, int]]],
    ) -> dict[int, str]:
        line_to_function = {}
        if not lines or not function_ranges:
            return line_to_function

        intervals = []
        for func_name, ranges in function_ranges.items():
            for start, end in ranges:
                intervals.append((start, end, func_name))
        intervals.sort(key=lambda x: x[0])

        for line in lines:
            for start, end, func_name in intervals:
                if start > line:
                    break
                if line <= end:
                    line_to_function[line] = func_name
                    break

        return line_to_function
