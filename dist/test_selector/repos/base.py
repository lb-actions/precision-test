"""RepoAdapter - 仓库差异化抽象接口。

合并架构的核心：所有与具体仓库相关的差异点都通过该接口暴露，
公共代码（diff 解析、噪音过滤、覆盖率选择、CLI 等）只依赖此接口，
不直接引用任何仓库常量，从而保证架构统一、差异按仓库归类。

各仓库只需实现本基类的抽象方法，并把差异化常量配置在子类属性上。
"""

from abc import ABC, abstractmethod
from pathlib import Path


class RepoAdapter(ABC):
    """仓库适配器抽象基类，每个仓库实现一个子类。"""

    #: 仓库名（用于路径规范化与输出展示，如 vllm_ascend / sglang）
    repo_name: str = ""
    #: 产品代码路径前缀（diff / 覆盖率库中的产品代码路径前缀，剥离后得到相对路径）
    product_code_prefix: str = ""
    #: 额外的产品代码路径前缀（同一包在仓库中存在多种路径形态时使用，如
    #: sgl-kernel-npu 的 python/sgl_kernel_npu/sgl_kernel_npu/）；长前缀优先匹配
    extra_product_code_prefixes: tuple[str, ...] = ()
    #: 推荐结果中需要剔除的测试根目录（如本仓不纳入精准测试范围的模块）
    exclude_test_roots: tuple[str, ...] = ()
    #: 覆盖率数据目录下的测试用例文件夹命名前缀；None 表示无固定前缀（vllm 用 tests__ 前缀 + cpu-ut）
    test_case_dir_prefix: str | None = None
    #: 覆盖率文件名 glob 模式（测试目录或其 covdata/ 子目录下）。
    #: 默认 "coverage*" 兼容 pytest-cov 裸文件（pytorch: coverage）与原始格式
    #: 带后缀文件（vllm/sglang: coverage.linux-...-workflow.xxx）。
    coverage_file_glob: str = "coverage*"
    #: 参数化用例（...[param_id]）是否合并为无参数条目。
    #: True 时入参实例共享同一函数代码，推荐粒度是函数；False 时保留参数化实例为独立条目
    merge_parametrized_cases: bool = True
    #: 覆盖率文件是否嵌套在测试目录的多层子目录下（True 时在测试目录内递归扫描）。
    #: 默认 False：仅在测试目录本身或其 covdata/ 子目录一层扫描
    recursive_cov_scan: bool = False

    # ------------------------------------------------------------------
    # 覆盖率数据处理
    # ------------------------------------------------------------------
    @abstractmethod
    def is_test_case_dir(self, name: str) -> bool:
        """判断覆盖率数据目录下的子目录名是否是一个测试用例目录。"""
        raise NotImplementedError

    @abstractmethod
    def normalize_test_name(self, test_name: str) -> str:
        """将测试用例目录名转换为标准脚本名（如 tests/e2e/.../test_foo.py 或 test/.../test_foo.py）。"""
        raise NotImplementedError

    @abstractmethod
    def covered_path_to_rel(self, path: str) -> str | None:
        """将覆盖率库中的文件路径转换为仓库相对路径；非产品代码路径返回 None。"""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 测试文件检测（PR 内容检测）
    # ------------------------------------------------------------------
    @abstractmethod
    def is_test_file(self, path: str) -> bool:
        """判断一个仓库内路径是否是应纳入 PR 检测的测试文件。"""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # csrc 算子映射（可选能力）
    # ------------------------------------------------------------------
    def supports_csrc_operator_mapping(self) -> bool:
        """是否支持 sgl-kernel-npu 风格的 csrc 分散式注册算子映射（operators.operator_mapper）。

        默认 False。实现该能力的仓库由 cli 调用 operators.operator_mapper，
        覆盖「csrc 变更文件 -> 算子 -> 测试」的静态映射。
        """
        return False

    def supports_cpp_operator_mapping(self) -> bool:
        """是否支持 csrc -> 算子 -> 测试 的静态映射。

        默认 False：未实现该能力的仓库对 csrc 变更不做算子粒度召回
        （csrc 变更不参与 Python 覆盖率匹配，自然无测试选中）。
        实现该能力的仓库覆写返回 True，并由 cli 调用 operators.vllm_cpp_operator_map。
        """
        return False

    def cpp_operator_test_roots(self) -> tuple[str, ...]:
        """查找 test_<算子名>.py 的测试根目录（仅 supports_cpp_operator_mapping 时生效）。"""
        return ()

    def supports_triton_operator_mapping(self) -> bool:
        """是否支持 Python 侧 @triton.jit 算子的静态调用图选测。

        默认 False。实现该能力的仓库由 cli 调用 operators.vllm_operator_map，
        覆盖「变更行 -> 归属函数 -> 算子 -> 测试」全链路。
        """
        return False

    def triton_operator_roots(self) -> tuple[str, ...]:
        """参与 triton 算子静态索引的源码根目录（仅 supports_triton_operator_mapping 时生效）。"""
        return ()

    def triton_operator_test_root(self) -> str:
        """triton 算子映射的测试根目录（仅 supports_triton_operator_mapping 时生效）。"""
        return ""

    # ------------------------------------------------------------------
    # C++ 静态映射（可选能力）
    # ------------------------------------------------------------------
    def supports_cpp_static_mapping(self) -> bool:
        """是否支持 C++ 改动 -> 静态映射 -> 用例推荐。

        默认 False：无 C++ 覆盖率数据时不做静态召回。
        实现该能力的仓库覆写返回 True，由 cli 调用
        operators.triton_ascend_cpp_map.select_tests_for_diff。
        """
        return False

    def cpp_static_root(self) -> str:
        """C++ 静态映射的扫描根目录（仓库相对路径，仅 supports_cpp_static_mapping 时生效）。"""
        return ""

    def normalize_recommended_name(self, name: str) -> str:
        """规范化新/删除测试文件加入推荐列表时的条目名（默认原样）。

        用于推荐粒度与 is_test_file 检测粒度不一致的仓库（如 verl：检测
        .github/workflows/*.yml，推荐列表只保留 yml 文件名）。
        """
        return name

    # ------------------------------------------------------------------
    # workflow yml 引用映射（可选能力）
    # ------------------------------------------------------------------
    def supports_workflow_test_mapping(self) -> bool:
        """是否支持「PR 改动 tests/ -> 反查引用它的 workflow yml」的静态映射。

        默认 False。推荐粒度是 workflow yml 的仓库（如 verl）覆写返回 True：
        覆盖率链路看不到 tests/ 路径（covered_path_to_rel 只匹配产品包），
        需由 cli 调用 workflow_mapper 静态解析 yml 的 run: 段补足这一选择面。
        """
        return False

    def workflow_dir(self) -> str:
        """workflow yml 相对仓库根的目录（仅 supports_workflow_test_mapping 时生效）。"""
        return ".github/workflows"

    def workflow_test_roots(self) -> tuple[str, ...]:
        """视为「测试代码」的路径前缀（仅 supports_workflow_test_mapping 时生效）。

        PR 改动命中这些前缀的文件时触发 workflow 引用反查。
        """
        return ()

    # ------------------------------------------------------------------
    # 路径规范化 / 解析
    # ------------------------------------------------------------------
    def product_code_prefixes(self) -> tuple[str, ...]:
        """全部产品代码路径前缀，长前缀优先（避免短前缀先命中导致残留前缀）。"""
        prefixes = {p for p in (self.product_code_prefix, *self.extra_product_code_prefixes) if p}
        return tuple(sorted(prefixes, key=len, reverse=True))

    def match_product_prefix(self, path: str) -> str | None:
        """返回 path 命中的产品代码前缀；未命中任何前缀时返回 None。"""
        for prefix in self.product_code_prefixes():
            if path.startswith(prefix):
                return prefix
        return None

    def product_code_path(self, rel_path: str) -> str:
        """规范化相对路径 -> 仓库内产品代码路径（用于向 base 仓库取文件内容）。"""
        prefixes = self.product_code_prefixes()
        return f"{prefixes[0]}{rel_path}" if prefixes else rel_path

    def is_excluded_test(self, name: str) -> bool:
        """推荐条目是否落在排除的测试根目录下。"""
        return any(name.startswith(root) for root in self.exclude_test_roots)

    def strip_product_prefix(self, path: str) -> str:
        """剥离产品代码路径前缀，得到仓库相对路径（无前缀时原样返回）。"""
        matched = self.match_product_prefix(path)
        return path[len(matched):] if matched else path

    def normalize_changed_path(self, path: str) -> str:
        """规范化变更文件路径：优先剥离任一产品代码前缀，其次剥离 '{repo_name}/' 前缀。

        兼容两种覆盖率库路径风格（sglang: python/sglang/...；vllm: vllm_ascend/...），
        统一到与 test_case_map.json 的 key 一致的相对路径。
        """
        matched = self.match_product_prefix(path)
        if matched:
            return path[len(matched):]
        prefix = f"{self.repo_name}/"
        if path.startswith(prefix):
            return path[len(prefix):]
        return path

    def resolve_source_file(self, source_dir: Path, rel_path: str) -> Path | None:
        """解析仓库相对路径到磁盘上的源文件（source_dir/<repo_name>/<rel_path>）。"""
        source_path = source_dir / self.repo_name / rel_path
        return source_path if source_path.exists() else None

    # ------------------------------------------------------------------
    # 哈希比对扫描根
    # ------------------------------------------------------------------
    def hash_scan_root(self, source_dir: Path) -> Path:
        """哈希比对扫描根目录。默认扫描整个 source_dir。"""
        return source_dir

    # ------------------------------------------------------------------
    # CLI 默认值
    # ------------------------------------------------------------------
    def cli_defaults(self) -> dict:
        """CLI 参数默认值（统一参数集，按仓库提供默认值）。"""
        return {
            "source_dir": "covstub",
            "map_file": "test_case_map.json",
            "coverage_dir": "coverage",
            "min_affected": 1,
            "enable_line_match": True,
            "enable_function_match": True,
            "skip_imports": False,
        }
