"""triton-ascend 仓库适配器（https://github.com/triton-lang/triton-ascend）。

Ascend 后端源码位于 third_party/ascend/backend/，构建安装后映射到
site-packages 下的 triton/backends/ascend/。

覆盖率数据特征（coverage.py v7 SQLite，has_arcs=1，GitHub Actions 采集）：
- 用例目录名形如 third_party__ascend__unittest__<suite>__<脚本名>（__ 编码 /），
  三个 suite：pytest_ut（411）/ autotune_ut（14）/ reuse_ut（4），共 429 个
- 覆盖率文件直接放在用例目录下（无 covdata/ 子目录、无多层嵌套），
  个别用例目录下有多个 coverage.* 文件，取并集
- 覆盖率库路径形如 /usr/local/python3.11.14/lib/python3.11/site-packages/
  triton/backends/ascend/<rel>，剥离后得到 backend 包内相对路径

- repo_name = "triton-ascend"：与注册键、仓库名一致（仅用于日志展示与 PR 路径规范化）
- covstub 布局为 covstub/backend/<rel>，包目录名 backend 与 repo_name 不同，
  因此覆写 resolve_source_file（source_dir/backend/<rel>）与
  normalize_changed_path（哈希比对模式剥离 backend/ 前缀）
- product_code_prefix = "third_party/ascend/backend/"：diff 路径剥离后与
  Map 的 key（backend 包内相对路径，如 compiler.py、runtime/autotuner.py）对齐
"""

import re
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from .base import RepoAdapter


class TritonAscendAdapter(RepoAdapter):
    """triton-ascend 仓库适配器。"""

    repo_name = "triton-ascend"
    product_code_prefix = "third_party/ascend/backend/"

    #: covstub 下的包目录名（third_party/ascend/backend 安装后的包名）
    PACKAGE_DIR = "backend"

    #: 用例目录名的固定前缀（__ 编码形态的 third_party/ascend/unittest/）
    _CASE_DIR_PREFIX = "third_party__ascend__unittest__"

    #: 覆盖率库路径中 Ascend 后端的安装位置
    _COV_PATH_RE = re.compile(r"(?:^|/)triton/backends/ascend/(.+)$")

    #: 可纳入 PR 检测的测试根目录
    TEST_ROOTS = ("third_party/ascend/unittest/",)

    # ------------------------------------------------------------------
    # 覆盖率数据处理
    # ------------------------------------------------------------------
    def is_test_case_dir(self, name: str) -> bool:
        """third_party__ascend__unittest__<suite>__<脚本名> 形式的目录。"""
        return name.startswith(self._CASE_DIR_PREFIX)

    def normalize_test_name(self, test_name: str) -> str:
        """third_party__ascend__unittest__pytest_ut__test_add
        -> third_party/ascend/unittest/pytest_ut/test_add.py
        """
        result = test_name.replace("__", "/")
        return result if result.endswith(".py") else result + ".py"

    def covered_path_to_rel(self, path: str) -> str | None:
        """剥离 site-packages 下的 triton/backends/ascend/ 前缀；非后端代码返回 None。"""
        match = self._COV_PATH_RE.search(path)
        return match.group(1) if match else None

    # ------------------------------------------------------------------
    # 测试文件检测（PR 内容检测）
    # ------------------------------------------------------------------
    def is_test_file(self, path: str) -> bool:
        return path.startswith(self.TEST_ROOTS) and fnmatchcase(PurePosixPath(path).name, "test_*.py")

    # ------------------------------------------------------------------
    # 路径解析
    # ------------------------------------------------------------------
    def resolve_source_file(self, source_dir: Path, rel_path: str) -> Path | None:
        """源码位于 covstub/backend/<rel>（包目录名与 repo_name 不同），需覆写。"""
        source_path = source_dir / self.PACKAGE_DIR / rel_path
        return source_path if source_path.exists() else None

    def normalize_changed_path(self, path: str) -> str:
        """PR 模式剥离 third_party/ascend/backend/；哈希比对模式剥离 backend/。"""
        normalized = super().normalize_changed_path(path)
        prefix = f"{self.PACKAGE_DIR}/"
        return normalized[len(prefix):] if normalized.startswith(prefix) else normalized

