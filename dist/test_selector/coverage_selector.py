"""CoverageSelector - 构建 测试用例 -> 覆盖文件/行号/限定函数名 映射。

依赖仓库适配器（adapter）提供仓库差异点：
- is_test_case_dir：识别覆盖率数据目录下的测试用例目录
- normalize_test_name：测试用例目录名 -> 标准脚本名
- covered_path_to_rel：覆盖率库路径 -> 仓库相对路径
- resolve_source_file：相对路径 -> 磁盘源文件

覆盖率文件布局自动探测：
- 测试目录下存在 covdata/ 子目录时读取 covdata/ 下的覆盖率文件
- 否则读取测试目录下直接放置的覆盖率文件
"""

import json
import os
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .function_parser import FunctionParser
from .noise_filter import NoiseFilter
from .repos.base import RepoAdapter


def _long_path(p) -> str:
    r"""Windows MAX_PATH(260) workaround: sqlite3 打不开超长绝对路径，加 \\?\ 前缀绕过。"""
    s = str(p)
    if os.name == "nt" and len(s) > 259 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


#: 旧版 Map 的 functions 里可能用到的函数名字段（对象列表形态）
_FUNCTION_NAME_KEYS = ("name", "func", "function", "qualified_name", "qualified")


def _name_from_object(item: dict) -> str | None:
    """从单个函数对象（{"name": "Class.method", ...}）中取函数名。"""
    for key in _FUNCTION_NAME_KEYS:
        name = item.get(key)
        if isinstance(name, str) and name:
            return name
    return None


def normalize_function_names(value) -> set[str]:
    """把单个文件的 functions 值归一化为限定函数名集合。

    支持的历史结构：
    - 当前版本：["Class.method", ...]
    - 行号版（旧）：{"Class.method": [行号, ...]}，只取键（行号由 files 提供）
    - 对象列表：[{"name": "Class.method", ...}] 或混合字符串
    - 单个对象：{"name": "Class.method", "lines": [...]}
    无法识别的结构返回空集合：函数级匹配自动降级，不影响行级/文件级匹配。
    """
    if isinstance(value, str):
        return {value} if value else set()
    if isinstance(value, dict):
        name = _name_from_object(value)
        if name:
            return {name}
        return {key for key in value if isinstance(key, str) and key}
    if isinstance(value, (list, tuple, set)):
        names = set()
        for item in value:
            if isinstance(item, str):
                if item:
                    names.add(item)
            elif isinstance(item, dict):
                name = _name_from_object(item)
                if name:
                    names.add(name)
        return names
    return set()


def normalize_functions(raw) -> dict[str, set[str]]:
    """把任意历史版本的 functions 结构归一化为 {相对文件路径: {限定函数名}}。"""
    if not isinstance(raw, dict):
        return {}
    normalized = {}
    for filepath, value in raw.items():
        names = normalize_function_names(value)
        if names:
            normalized[filepath] = names
    return normalized


#: Map 顶层元信息键：保存时写入、加载时剥离，避免被当作测试用例条目参与匹配
META_KEY = "__meta__"


class CoverageSelector:
    """基于覆盖率的测试选择器（负责构建 test_case_map）。"""

    def __init__(
        self,
        coverage_data_dir: str = None,
        source_dir: str = None,
        adapter: RepoAdapter = None,
        runtime_only: bool = False,
    ):
        """
        Args:
            coverage_data_dir: 覆盖率数据目录（仅构建 map 时需要）
            source_dir: 与覆盖率采集版本一致的源代码目录（构建函数覆盖快照 / 噪音过滤时需要）
            adapter: 仓库适配器（必须提供）
            runtime_only: 只保留运行期覆盖数据，排除导入期（空 context）
        """
        if adapter is None:
            raise ValueError("CoverageSelector requires a repo adapter")
        self.adapter = adapter
        self.coverage_data_dir = Path(coverage_data_dir) if coverage_data_dir else None
        self.source_dir = Path(source_dir) if source_dir else None
        self.runtime_only = runtime_only
        self.test_case_map = {}  # test_case_name -> {files, functions}
        self._noise_filter = NoiseFilter()
        #: 覆盖率相对路径 -> 磁盘源文件路径（None 表示不存在）
        #: 构建 map 时同一文件被数百个用例反复引用，缓存后避免重复 stat 系统调用。
        self._source_path_cache: dict[str, Path | None] = {}

    def scan_test_cases(self) -> list[str]:
        """
        扫描所有测试用例目录。
        目录下（或其 covdata/ 子目录下）存在 coverage.* 文件即视为测试用例目录，
        目录名匹配规则由仓库适配器提供。
        """
        test_cases = []
        if not self.coverage_data_dir or not self.coverage_data_dir.exists():
            print(f"  Warning: Coverage data directory not found: {self.coverage_data_dir}")
            return test_cases
        for item in self.coverage_data_dir.rglob("*"):
            if not item.is_dir():
                continue
            name = item.name
            # 目录名规则由仓库适配器决定（vllm: tests__ 前缀 / cpu-ut；sglang: ____w__... 前缀）
            if not self.adapter.is_test_case_dir(name):
                continue
            # 布局探测：covdata/ 子目录（vllm/pytorch）、目录下直接放置（sglang）、
            # 多层嵌套（verl: <yml>/<job>/coverage/step-XX/，adapter 开启递归扫描）
            if self.adapter.recursive_cov_scan:
                has_cov_files = any(f.is_file() for f in item.rglob(self.adapter.coverage_file_glob))
            else:
                covdata_dir = item / "covdata"
                has_cov_files = any(item.glob(self.adapter.coverage_file_glob))
                if covdata_dir.exists() and any(covdata_dir.glob(self.adapter.coverage_file_glob)):
                    has_cov_files = True
            if has_cov_files:
                rel = item.relative_to(self.coverage_data_dir).as_posix()
                test_cases.append(rel)
        return sorted(test_cases)

    def normalize_test_name(self, test_name: str) -> str:
        """将测试用例目录名转换为标准脚本名（委托仓库适配器）。"""
        return self.adapter.normalize_test_name(test_name)

    def get_covered_lines_from_file(self, cov_file: str) -> dict[str, set[int]]:
        """单连接批量读取覆盖率文件，返回仓库相对路径到覆盖行的映射。

        runtime_only 开启时排除导入期（空 context）数据：coverage.py 的
        dynamic_context=test_function 按测试函数划分 context，测试函数执行期间
        的代码归到具名 context，而模块导入期（装饰器、模块级常量、类体）没有
        归属，记在空 context 下。只取具名 context 即只剩运行期覆盖。
        """
        files = defaultdict(set)
        covered_lines = {}
        try:
            conn = sqlite3.connect(_long_path(cov_file))
            cursor = conn.cursor()
            cursor.execute("SELECT id, path FROM file")
            for file_id, path in cursor.fetchall():
                rel_path = self.adapter.covered_path_to_rel(path)
                if rel_path is not None:
                    files[rel_path].add(file_id)

            file_ids = sorted({file_id for ids in files.values() for file_id in ids})
            lines_by_file_id = {file_id: set() for file_id in file_ids}

            # 导入期 context 的 id（空 context）；旧 schema 无 context 表时为 None
            import_context_ids = self._import_context_ids(cursor) if self.runtime_only else ()

            # SQLite 旧版本的查询变量上限为 999，分批保留余量。
            batch_size = 500
            context_clause = ""
            if import_context_ids:
                marks = ",".join("?" for _ in import_context_ids)
                context_clause = f" AND context_id NOT IN ({marks})"
            for start in range(0, len(file_ids), batch_size):
                batch = file_ids[start:start + batch_size]
                placeholders = ",".join("?" for _ in batch)
                cursor.execute(
                    f"SELECT file_id, fromno, tono FROM arc WHERE file_id IN ({placeholders}){context_clause}",
                    (*batch, *import_context_ids),
                )
                for file_id, fromno, tono in cursor:
                    if fromno > 0:
                        lines_by_file_id[file_id].add(fromno)
                    if tono > 0:
                        lines_by_file_id[file_id].add(tono)

            # 回退：coverage.py v7.x 纯行覆盖模式（has_arcs=0）时 arc 表为空，
            # 行号存于 line_bits 位图（numbits：字节 k 的第 i 位 = 行 k*8+i，
            # 与 coverage.numbits.numbits_to_nums 一致）
            empty_file_ids = [file_id for file_id in file_ids if not lines_by_file_id[file_id]]
            try:
                for start in range(0, len(empty_file_ids), batch_size):
                    batch = empty_file_ids[start:start + batch_size]
                    placeholders = ",".join("?" for _ in batch)
                    cursor.execute(
                        f"SELECT file_id, numbits FROM line_bits WHERE file_id IN ({placeholders}){context_clause}",
                        (*batch, *import_context_ids),
                    )
                    for file_id, numbits in cursor:
                        for byte_i, byte in enumerate(numbits):
                            for bit_i in range(8):
                                if byte & (1 << bit_i):
                                    lines_by_file_id[file_id].add(byte_i * 8 + bit_i)
            except sqlite3.OperationalError:
                pass  # 旧 schema 无 line_bits 表

            for rel_path, ids in files.items():
                lines = set()
                for file_id in ids:
                    lines.update(lines_by_file_id[file_id])
                if lines:
                    covered_lines[rel_path] = lines
            conn.close()
        except Exception as e:
            print(f"  Warning: Error reading {cov_file}: {e}")
        return covered_lines

    @staticmethod
    def _import_context_ids(cursor: sqlite3.Cursor) -> tuple[int, ...]:
        """导入期 context 的 id 集合（context 值为空的那些）。

        dynamic_context=test_function 下，测试函数执行期间的代码归到具名 context，
        模块导入期代码无归属，记在空 context。旧 schema 无 context 表或未开启
        dynamic_context（只有一个空 context）时返回空元组，调用方不做过滤。
        """
        try:
            cursor.execute("SELECT id FROM context WHERE context = ''")
        except sqlite3.OperationalError:
            return ()  # 旧 schema 无 context 表
        ids = tuple(row[0] for row in cursor.fetchall())
        # 只有一个空 context 说明未开启 dynamic_context，全部数据都是「导入期」，
        # 此时过滤会让覆盖数据归零，退回不过滤。
        try:
            cursor.execute("SELECT COUNT(*) FROM context")
            if cursor.fetchone()[0] <= 1:
                return ()
        except sqlite3.OperationalError:
            return ()
        return ids

    def _resolve_source_file(self, filename: str) -> Path | None:
        """
        根据相对文件名解析源文件路径（委托仓库适配器）。

        结果按相对路径缓存：构建 map 时同一文件被数百个用例反复引用，
        每次都走磁盘 stat 会成为主要开销（实测占全量耗时约 20%）。

        Args:
            filename: 相对文件路径（如 'vllm_ascend/core/worker.py' 或 'srt/models/qwen3_vl.py'）

        Returns:
            Path 对象（存在时），否则 None
        """
        if not self.source_dir:
            return None
        if filename in self._source_path_cache:
            return self._source_path_cache[filename]
        resolved = self.adapter.resolve_source_file(self.source_dir, filename)
        self._source_path_cache[filename] = resolved
        return resolved

    def build_test_case_map(self) -> dict:
        """构建 测试用例 -> 覆盖文件/行号/限定函数名 映射。"""
        if not self.source_dir:
            raise ValueError("source_dir is required to build covered function mappings")
        print("Scanning test cases...")
        test_cases = self.scan_test_cases()
        print(f"  Found {len(test_cases)} test cases")

        for i, test_case in enumerate(test_cases):
            print(f"  [{i + 1}/{len(test_cases)}] Processing {test_case}...")
            test_case_dir = self.coverage_data_dir / test_case
            covdata_dir = test_case_dir / "covdata"

            file_lines_map = defaultdict(set)  # filepath -> set of lines

            # 布局探测：vllm/pytroch 将 coverage 放在 covdata/ 子目录，sglang 直接放在测试目录下；
            # verl 等多层嵌套布局（adapter 开启递归扫描）时递归收集全部覆盖率文件
            if self.adapter.recursive_cov_scan:
                cov_files = [f for f in test_case_dir.rglob(self.adapter.coverage_file_glob) if f.is_file()]
                cov_file_groups = [(None, cov_files)]
            else:
                cov_dirs = [covdata_dir] if covdata_dir.exists() else [test_case_dir]
                cov_file_groups = [(cov_dir, cov_dir.glob(self.adapter.coverage_file_glob)) for cov_dir in cov_dirs]

            for _, cov_files_iter in cov_file_groups:
                for cov_file in cov_files_iter:
                    covered_lines = self.get_covered_lines_from_file(str(cov_file))

                    for filename, lines in covered_lines.items():
                        # source_dir 可用时过滤噪音行
                        if self.source_dir:
                            source_file = self._resolve_source_file(filename)
                            if source_file and source_file.exists():
                                lines = self._noise_filter.filter_noise_lines(str(source_file), lines)
                        # 过滤后无覆盖则跳过
                        if lines:
                            file_lines_map[filename].update(lines)

            # 只保留覆盖到的限定函数名，函数内精确行号不落盘：
            # 匹配只判断"用例是否覆盖该函数"，展示行号由 files 与 PR 变更行求交集得出。
            function_map = {}
            for filename, lines in file_lines_map.items():
                source_file = self._resolve_source_file(filename)
                if source_file and source_file.exists():
                    covered_functions = FunctionParser.get_covered_functions(str(source_file), lines)
                    if covered_functions:
                        function_map[filename] = set(covered_functions)

            normalized_name = self.normalize_test_name(test_case)
            # 参数化用例（...[param_id]）默认合并为无参数条目：入参实例共享同一函数代码，推荐粒度是函数；
            # adapter 关闭合并时保留参数化实例为独立条目
            base_name = normalized_name.split("[", 1)[0] if self.adapter.merge_parametrized_cases else normalized_name
            entry = self.test_case_map.get(base_name)
            if entry is None:
                self.test_case_map[base_name] = {
                    "files": dict(file_lines_map),
                    "functions": dict(function_map),
                    "file_count": len(file_lines_map),
                    "line_count": sum(len(v) for v in file_lines_map.values()),
                }
            else:
                tgt = entry["files"]
                for f, lines in file_lines_map.items():
                    tgt.setdefault(f, set()).update(lines)
                tgt_functions = entry["functions"]
                for f, functions in function_map.items():
                    tgt_functions.setdefault(f, set()).update(functions)
                entry["file_count"] = len(tgt)
                entry["line_count"] = sum(len(v) for v in tgt.values())

            function_count = sum(len(functions) for functions in function_map.values())
            print(
                f"    -> {len(file_lines_map)} files, {sum(len(v) for v in file_lines_map.values())} lines, "
                f"{function_count} functions"
            )

        return self.test_case_map

    def save_map(self, output_path: str = "test_case_map.json"):
        """保存测试用例映射到文件"""
        serializable_map = {}
        for test_case, data in self.test_case_map.items():
            files = data["files"]
            serializable_map[test_case] = {
                "files": {k: list(v) for k, v in files.items()},
                "functions": {
                    filepath: sorted(functions)
                    for filepath, functions in normalize_functions(data.get("functions")).items()
                },
                # 统计字段缺省时按 files 推导，兼容手工构造的 Map
                "file_count": data.get("file_count", len(files)),
                "line_count": data.get("line_count", sum(len(lines) for lines in files.values())),
            }

        # 记录构建时间戳，便于执行时确认「这份 Map 是何时采集的覆盖率」
        built_at = datetime.now().astimezone()
        serializable_map[META_KEY] = {
            "built_at": built_at.isoformat(timespec="seconds"),
            "built_at_unix": int(built_at.timestamp()),
            "test_case_count": len(self.test_case_map),
            "coverage_data_dir": str(self.coverage_data_dir) if self.coverage_data_dir else None,
            "source_dir": str(self.source_dir) if self.source_dir else None,
            "runtime_only": bool(self.runtime_only),
            "files": {},
            "file_count": 0,
            "line_count": 0,
        }

        with open(output_path, "w", encoding="utf-8", newline="\n") as f:
            # 紧凑序列化：体积由行号/函数名数组决定，缩进无意义且会放大 2~3 倍
            json.dump(serializable_map, f, ensure_ascii=False, separators=(",", ":"))
        print(f"\nTest case mapping saved to: {output_path}")
        print(f"  built_at: {serializable_map[META_KEY]['built_at']}")

    def load_map(self, input_path: str = "test_case_map.json"):
        """从文件加载测试用例映射"""
        with open(input_path, encoding="utf-8") as f:
            serializable_map = json.load(f)

        # 剥离并打印构建元信息：顶层 META_KEY 不是用例，不能进入 test_case_map
        meta = serializable_map.pop(META_KEY, None) if isinstance(serializable_map, dict) else None
        if isinstance(meta, dict):
            built_at = meta.get("built_at", "unknown")
            built_at_unix = meta.get("built_at_unix")
            age = ""
            if isinstance(built_at_unix, (int, float)):
                delta = datetime.now().astimezone() - datetime.fromtimestamp(built_at_unix).astimezone()
                hours = delta.total_seconds() / 3600
                age = f" ({hours:.1f} 小时前)" if hours >= 1 else f" ({delta.total_seconds() / 60:.0f} 分钟前)"
            print(f"  Map built_at: {built_at}{age}")
            for key in ("test_case_count", "coverage_data_dir", "source_dir", "runtime_only"):
                if meta.get(key) is not None:
                    print(f"  Map {key}: {meta[key]}")
        else:
            print("  Map built_at: unknown (旧版 Map，无时间戳)")

        self.test_case_map = {}
        legacy_without_functions = 0
        for test_case, data in serializable_map.items():
            files = {k: set(v) for k, v in data.get("files", {}).items()}
            # 兼容旧格式：无 functions 键 / {函数名: 行号列表} / [{"name": ...}]
            functions = normalize_functions(data.get("functions"))
            if "functions" not in data:
                legacy_without_functions += 1
            self.test_case_map[test_case] = {
                "files": files,
                "functions": functions,
                # 旧 Map 可能缺统计字段，按 files 推导兜底
                "file_count": data.get("file_count", len(files)),
                "line_count": data.get("line_count", sum(len(lines) for lines in files.values())),
            }
        print(f"Loaded {len(self.test_case_map)} test case mappings from {input_path}")
        if legacy_without_functions:
            print(
                f"  Warning: {legacy_without_functions} legacy entries have no 'functions' field;"
                " function-level match disabled for them (line/file match still works)"
            )
        return self.test_case_map
