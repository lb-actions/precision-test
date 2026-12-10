"""vllm_ascend 仓库适配器。

- REPO_NAME = "vllm_ascend"，产品代码前缀 "vllm_ascend/"
- 测试用例目录：tests__ 前缀目录 + cpu-ut，覆盖率文件位于 covdata/ 子目录
- 测试文件规则：tests/e2e/pull_request/ 或 tests/ut/ 下 test_*.py
- csrc 目录变更：按算子粒度映射到测试（operators.vllm_cpp_operator_map）
- 测试名规范化：-- -> ::，__ -> /，文件级补 .py
- 不合并参数化用例：保留 test_foo[param_id] 为独立条目
"""

from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from .base import RepoAdapter


class VllmAscendAdapter(RepoAdapter):
    """vllm_ascend 仓库适配器。"""

    repo_name = "vllm_ascend"
    product_code_prefix = "vllm_ascend/"
    test_case_dir_prefix = None

    #: 不合并参数化用例（normalize 不拆 [，[param_id] 保留为独立条目）
    merge_parametrized_cases: bool = False

    #: 可纳入 PR 检测的测试根目录
    TEST_ROOTS = ("tests/e2e/pull_request/", "tests/ut/")

    #: csrc 算子映射查找 test_<算子名>.py 的测试根目录
    CPP_OPERATOR_TEST_ROOTS = ("tests/e2e/pull_request/two_card/ops",)

    # ------------------------------------------------------------------
    # 覆盖率数据处理
    # ------------------------------------------------------------------
    def is_test_case_dir(self, name: str) -> bool:
        return name.startswith("tests__") or name == "cpu-ut"

    def normalize_test_name(self, test_name: str) -> str:
        """
        将测试用例目录名转换为标准脚本名：
        - tests__e2e__... -> tests/e2e/... (文件级) -> tests/e2e/....py (补 .py 后缀)
        - tests__e2e__...--test_foo -> tests/e2e/...::test_foo (函数级，不补 .py)
        - cpu-ut -> cpu-ut (保持不变)
        """
        if test_name == "cpu-ut":
            return test_name
        # 先转换 -- 为 ::（函数级测试标记）
        result = test_name.replace("--", "::")
        # 再转换 __ 为 /
        result = result.replace("__", "/")
        # 无 ::（文件级测试）则补 .py 后缀
        if "::" not in result:
            result = result + ".py"
        return result

    def covered_path_to_rel(self, path: str) -> str | None:
        """覆盖率库路径包含 vllm_ascend/ 时剥离前缀得到相对路径，否则返回 None。"""
        if self.repo_name not in path:
            return None
        marker = f"{self.repo_name}/"
        return path.split(marker)[-1] if marker in path else path

    # ------------------------------------------------------------------
    # 测试文件检测（PR 内容检测）
    # ------------------------------------------------------------------
    def is_test_file(self, path: str) -> bool:
        return path.startswith(self.TEST_ROOTS) and fnmatchcase(PurePosixPath(path).name, "test_*.py")

    # ------------------------------------------------------------------
    # csrc 算子映射
    # ------------------------------------------------------------------
    def supports_cpp_operator_mapping(self) -> bool:
        """csrc 变更按算子粒度映射到测试。

        由 operators.vllm_cpp_operator_map 按 ops.impl 注册名归因到具体算子与测试。
        """
        return True

    def cpp_operator_test_roots(self) -> tuple[str, ...]:
        """查找 test_<算子名>.py 的测试根目录。"""
        return self.CPP_OPERATOR_TEST_ROOTS

    # ------------------------------------------------------------------
    # Python 侧 @triton.jit 算子静态映射
    # ------------------------------------------------------------------
    #: 参与 triton 算子静态索引的源码根目录（vllm_ascend 全域，含 ops/triton 之外的 kernel）
    TRITON_OPERATOR_ROOTS = ("vllm_ascend/",)

    #: triton 算子映射的测试根目录
    TRITON_OPERATOR_TEST_ROOT = "tests/e2e/pull_request/two_card/ops"

    def supports_triton_operator_mapping(self) -> bool:
        """vllm-ascend 的 @triton.jit 算子需要静态调用图选测。

        覆盖率数据（test_case_map）只覆盖产品代码的 Python 行覆盖，
        无法反映「改了 kernel 包装函数 -> 影响到哪些算子测试」这类间接影响；
        静态调用图补足这一面。
        """
        return True

    def triton_operator_roots(self) -> tuple[str, ...]:
        return self.TRITON_OPERATOR_ROOTS

    def triton_operator_test_root(self) -> str:
        return self.TRITON_OPERATOR_TEST_ROOT
