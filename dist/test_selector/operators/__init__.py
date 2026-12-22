"""csrc / triton 算子 -> 测试用例的静态映射。

Python 覆盖率数据看不到 C++ 原生代码，也看不到算子之间的间接影响，
这里用静态解析补足这一选择面：

- operator_mapper.py        sglang-kernel：分散式注册 + include 依赖图
- vllm_cpp_operator_map.py  vllm-ascend：集中式 ops.impl 注册 + 文件名约定
- vllm_operator_map.py      vllm-ascend：Python 侧 @triton.jit 算子静态调用图
- workflow_mapper.py        verl：workflow yml -> tests 路径反向引用（含二阶脚本展开）

四者均只依赖标准库（workflow_mapper 另需 PyYAML，缺失时自动降级），可独立调用：
    python -m test_selector.operators.vllm_operator_map --repo-root /path/to/vllm-ascend
    python -m test_selector.operators.workflow_mapper --repo-root /path/to/verl
"""
