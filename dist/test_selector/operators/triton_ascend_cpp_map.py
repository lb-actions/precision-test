"""triton-ascend C++ 静态映射：PR diff 的 C++ 改动 → 推荐用例。

无 C++ 覆盖率数据时的静态映射，六步建索引：

  1. Pass 注册名收集：Passes.td 声明 + getArgument() 返回值（.h 与 .cpp 都扫）
  2. Pass 实现定位：工厂函数 createXxxPass/Rule/Analysis 的定义处
  3. lit 测试索引：.mlir 的 RUN 行里的 pass 名（三种写法）
  4. pybind 绑定层：.cc 的 m.def → C++ 符号 → cpp，覆盖不经过 pass 的绑定调用
  5. gtest 单元测试：CMakeLists.txt 的库名 / 源文件声明（权威映射）
  6. 归属推导：cpp → 测试，按强度降序（强 3 / 中 2 / 弱 1）

对外接口：

    build_index(ascend_root) -> dict
        扫描并返回索引（可缓存复用，扫描约 3 秒）

    select_tests_for_diff(ascend_root, diff_output, index=None) -> dict
        PR diff → 受影响的 cpp → 推荐用例（lit / pytest / gtest）

    changed_cpp_files(diff_output) -> list[str]
        diff 里有无 C/C++ 改动（.cpp / .h / .td / .cc），决定是否触发映射

改动的 .cpp / .h / .td 都归一到 cpp 后再取测试：
  .cpp  直接命中
  .h    有实现取 header_to_cpp；声明型/聚合头取 header_includers
  .td   取 td_to_cpp（改 Passes.td 会改注册名或选项，等同改 pass 本身）
"""

import collections
import os
import re

# 归属强度
STRONG, MEDIUM, WEAK = 3, 2, 1
STRENGTH_NAME = {
    STRONG: "工厂定义/注册",
    MEDIUM: "高特异符号引用",
    WEAK: "include 引用方",
}

# 高特异符号的引用次数上限。
# 依据：仓库里引用 4 次以上的符号都是跨文件复用的工具函数
# （如 divOpFoldResult、topologicalSort），不代表引用关系。
SPECIFIC_MAX = 3

#: 映射表覆盖的源码目录（相对仓库根），与 cpp 改动检测范围一致
SOURCE_PREFIX = "third_party/ascend/"
#: 映射表的 key 形态两种，不能统一剥离：
#:   cpp     主模块 lib/X.cpp -> X.cpp；子模块 costmodel/lib/X.cpp -> X.cpp
#:   头文件   主模块 include/X.h -> include/X.h；子模块 costmodel/include/X.h 原样保留
LIB_DIRS = ("lib", "costmodel/lib")
INC_DIRS = ("include", "costmodel/include")

#: 推荐用例的路径前缀（lit 用例相对 unittest/，pytest 用例带完整前缀）
TEST_PREFIX = "third_party/ascend/unittest/"


def build_index(root):
    """扫描 ascend 目录，返回索引 dict。root 为 third_party/ascend 的路径。"""
    ROOT = os.path.abspath(root)
    LIB = os.path.join(ROOT, "lib")
    INC = os.path.join(ROOT, "include")
    UT = os.path.join(ROOT, "unittest")

    for name, path in (("lib", LIB), ("include", INC), ("unittest", UT)):
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{name}/ 目录不存在: {path}")

    # 源码模块：主模块的 lib/ include/ 就在 ROOT 下；另有 costmodel/ 这类
    # 平级子模块，各有自己的 lib/ 与 include/。
    # 排除 backend/lib（那是 Python 侧打包脚本，不是 C++ 源码）。
    SRC_MODULES = [("", LIB, INC)]
    for entry in sorted(os.listdir(ROOT)):
        if entry == "backend":
            continue
        mod_lib = os.path.join(ROOT, entry, "lib")
        mod_inc = os.path.join(ROOT, entry, "include")
        if os.path.isdir(mod_lib):
            SRC_MODULES.append((entry, mod_lib,
                                mod_inc if os.path.isdir(mod_inc) else None))


    # =====================================================================
    # 读取源码
    # =====================================================================
    src = {}
    for mod, mod_lib, mod_inc in SRC_MODULES:
        for base in (mod_lib, mod_inc):
            if base is None:
                continue
            for root, _, files in os.walk(base):
                for fn in files:
                    if fn.endswith((".cpp", ".h", ".td")):
                        path = os.path.join(root, fn)
                        src[os.path.relpath(path, ROOT).replace(os.sep, "/")] = \
                            open(path, encoding="utf-8", errors="replace").read()

    # src 的 key 形如 lib/X.cpp（主模块）或 costmodel/lib/X.cpp（子模块）。
    # cpp_src 的 key 统一为「模块内相对路径」：X.cpp。
    def _strip_lib_prefix(key):
        parts = key.split("/")
        if parts[0] == "lib":
            return "/".join(parts[1:])
        if len(parts) >= 2 and parts[1] == "lib":
            return "/".join(parts[2:])
        return key


    def to_cpp_key(src_key):
        """src 的 key -> cpp_src 的 key（去掉 <模块>/lib/ 前缀）。"""
        return _strip_lib_prefix(src_key)


    def is_cpp_file(src_key):
        parts = src_key.split("/")
        return src_key.endswith(".cpp") and (parts[0] == "lib" or
                                             (len(parts) >= 2 and parts[1] == "lib"))


    cpp_src = {to_cpp_key(k): v for k, v in src.items() if is_cpp_file(k)}


    # pybind 绑定文件：ROOT 下（lib/ include/ unittest/ 之外）的 .cc
    bind_src = {}
    for root, _, files in os.walk(ROOT):
        rel_root = os.path.relpath(root, ROOT).replace(os.sep, "/")
        if rel_root.split("/")[0] in ("lib", "include", "unittest"):
            continue
        for fn in files:
            if fn.endswith(".cc"):
                path = os.path.join(root, fn)
                bind_src[os.path.relpath(path, ROOT).replace(os.sep, "/")] = \
                    open(path, encoding="utf-8", errors="replace").read()

    # 绑定文件自身也是 C++ 源码，可能定义被测符号（如 tla_builder.cc 的
    # getTLAKernelFeatures），要纳入 cpp_src 才能被归属到。
    # key 保留完整相对路径（无 lib/ 前缀可剥），便于与绑定层对照。
    for rel, text in bind_src.items():
        if rel not in cpp_src:
            cpp_src[rel] = text

    # .cc 文件里 m.def("name", ...) 暴露的全部绑定函数名。
    # 不论实现形态（lambda / 函数指针 / 限定名）都收录——lambda 体里可能没有
    # 顶层符号定义（如 registry.insert<...Dialect>() 是方言注册，不是 Pass 实现），
    # 但 m.def 名字本身就是 Python 侧的调用入口，改 .cc 时这些入口对应的用例都要跑。
    M_DEF_NAME = re.compile(r'm\.def\s*\(\s*"([a-zA-Z_]\w*)"')
    cc_bind_funcs = {}                # .cc 相对路径 -> {绑定函数名}
    for rel, text in bind_src.items():
        funcs = set(M_DEF_NAME.findall(text))
        if funcs:
            cc_bind_funcs[rel] = funcs


    # =====================================================================
    # 步骤 1：Pass 注册名
    # =====================================================================
    # Passes.td 要扫所有模块的 include/（主模块 + costmodel 等子模块），
    # 只扫主模块会漏掉子模块的全部 pass。
    TD_DEF = re.compile(r'def\s+(\w+)\s*:\s*Pass<\s*"([^"]+)"')
    td_pass = {}                     # TableGen def 名 -> 注册名
    td_file_passes = {}               # Passes.td 路径 -> {注册名}
    for _, _, mod_inc in SRC_MODULES:
        if mod_inc is None:
            continue
        for root, _, files in os.walk(mod_inc):
            if "Passes.td" not in files:
                continue
            path = os.path.join(root, "Passes.td")
            text = open(path, encoding="utf-8", errors="replace").read()
            key = os.path.relpath(path, ROOT).replace(os.sep, "/")
            for m in TD_DEF.finditer(text):
                td_pass[m.group(1)] = m.group(2)
                td_file_passes.setdefault(key, set()).add(m.group(2))


    def collect_pass_names():
        """返回 {注册名: 来源}。来源为 Passes.td 或 getArgument。"""
        names = {name: "Passes.td" for name in td_pass.values()}

        # getArgument() 的返回值（类内定义 + 类外定义，.h 与 .cpp 都扫）
        for text in src.values():
            for m in re.finditer(
                r'getArgument\(\)\s*(?:const\s*)?(?:final\s*)?(?:override\s*)?'
                r'\{[^}]*?return\s+"([^"]+)"', text, re.S
            ):
                names.setdefault(m.group(1), "getArgument")
            for m in re.finditer(
                r'\w+Pass::getArgument\(\)[^{]*\{[^}]*?return\s+"([^"]+)"', text, re.S
            ):
                names.setdefault(m.group(1), "getArgument")

        return names


    pass_names = collect_pass_names()


    # =====================================================================
    # 步骤 2：Pass 实现定位（工厂函数）
    # =====================================================================
    # 工厂函数定义：createXxxPass/Rule/Analysis(...) 后紧跟函数体
    FACTORY_DEF = re.compile(
        r'(?:[\w:]*::)?(create\w+?(?:Pass|Rule|Analysis))\s*\([^)]*\)\s*(?:const\s*)?\{')
    # 工厂函数引用：registerPass(createXxx) 宏注册，或 createXxx() 直接调用。
    # 排除两类同名但非工厂调用的写法：
    #   局部变量构造  std::unique_ptr<XxxPass> createXxxPass(new XxxPass());
    #   成员访问      createXxxPass->setConditionInfo(...)
    FACTORY_USE = re.compile(
        r'(?<![\w>])(create\w+?(?:Pass|Rule|Analysis))\s*(?:\((?!\s*new\b)|[,;)])')

    factory_owner = {}          # 工厂名 -> 定义它的 cpp
    for rel, text in cpp_src.items():
        for m in FACTORY_DEF.finditer(text):
            factory_owner[m.group(1)] = rel

    # 工厂名 -> 该 Pass 的注册名
    factory_pass = {}

    # Passes.td 的 constructor 字段给出「注册名 -> 工厂名」的权威映射。
    # 按 def 块边界切分：块内 description 常含 "}"（如 "[{ ... }]"），
    # 不能用 [^}]*? 限制在单个 "}" 前，否则会跨到下一个 def。
    td_ctor = {}
    for _, _, mod_inc in SRC_MODULES:
        if mod_inc is None:
            continue
        for root, _, files in os.walk(mod_inc):
            if "Passes.td" not in files:
                continue
            text = open(os.path.join(root, "Passes.td"), encoding="utf-8",
                        errors="replace").read()
            defs = list(TD_DEF.finditer(text))
            for i, m in enumerate(defs):
                end = defs[i + 1].start() if i + 1 < len(defs) else len(text)
                c = re.search(r'let\s+constructor\s*=\s*"([^"]+)"', text[m.start():end])
                if c:
                    td_ctor[m.group(2)] = c.group(1).rstrip("()").split("::")[-1]

    for name, factory in td_ctor.items():
        if factory in factory_owner:
            factory_pass[factory] = name

    # GEN_PASS_DEF_XxxPass 宏：TableGen 生成的 pass，cpp 里没有工厂函数、
    # 也没有 getArgument()，只有这个宏声明自己实现了哪个 def。
    # 例如 costmodel 的 ConvertTritonToAscend.cpp: #define GEN_PASS_DEF_CONVERTTRITONTOASCENDPASS
    # 宏名是 def 名的大写形式，与 Passes.td 的 def XxxPass 对应。
    GEN_PASS_DEF = re.compile(r'#define\s+GEN_PASS_DEF_(\w+)')
    cpp_gen_pass = collections.defaultdict(set)         # cpp -> {注册名}
    for rel, text in cpp_src.items():
        for m in GEN_PASS_DEF.finditer(text):
            macro = m.group(1)
            # 宏名 -> def 名：优先精确匹配，其次按大小写不敏感匹配
            for def_name, reg_name in td_pass.items():
                if def_name.upper() == macro or def_name.upper().rstrip("PASS") == macro:
                    cpp_gen_pass[rel].add(reg_name)
                    break

    # getArgument 声明的 Pass：类名 -> 注册名。
    # 按 class/struct 块边界切分：PassWrapper<...> 的继承声明常跨行，
    # 块内又可能含 "}"（如 Option 初始化列表），不能用 [^}]*? 限制在单个 "}" 前。
    # 类名不要求以 Pass 结尾（仓库里有 PreCheckMatmul 这类命名）。
    # 类名后可能跟 final 修饰符（`class TLAToLinalgPass final : public ...`），
    # 漏掉它会丢掉 43 个类（含 14 个 Rule 类、10 个 TLA 转换类）。
    CLASS_DECL = re.compile(r'\b(?:class|struct)\s+(\w+)\s*(?:final\s*)?(?::|\{|$)',
                            re.M)
    cls_to_name = {}
    for text in src.values():
        decls = list(CLASS_DECL.finditer(text))
        for i, m in enumerate(decls):
            end = decls[i + 1].start() if i + 1 < len(decls) else len(text)
            g = re.search(
                r'getArgument\(\)\s*(?:const\s*)?(?:final\s*)?(?:override\s*)?'
                r'\{[^}]*?return\s+"([^"]+)"', text[m.start():end], re.S
            )
            if g:
                cls_to_name[m.group(1)] = g.group(1)

    # 工厂函数体里的 make_unique<Xxx> 给出「工厂名 -> 类名」。
    # 比名字推导可靠：仓库里有工厂名与类名拼写不一致的情况
    # （createAnalyzeCubeContolFLowInputChainPass -> AnalyzeCubeControlFlowInputChainPass）。
    factory_cls = {}
    MAKE_UNIQUE = re.compile(r'(?:std::)?make_unique<\s*(\w+)\s*>')
    for rel, text in cpp_src.items():
        for m in re.finditer(
            r'(?:[\w:]*::)?(create\w+?(?:Pass|Rule|Analysis))\s*\([^)]*\)\s*'
            r'(?:const\s*)?\{(.{0,400}?)\n\}', text, re.S
        ):
            g = MAKE_UNIQUE.search(m.group(2))
            if g:
                factory_cls[m.group(1)] = g.group(1)

    for factory in factory_owner:
        if factory in factory_pass:
            continue
        cls = factory_cls.get(factory)
        if cls is None:
            # 兜底：按名字推导，工厂名 createXxxPass 对应的类名可能是 XxxPass 或 Xxx
            base = factory[len("create"):]
            cls = next((c for c in (base, base[:-len("Pass")] if base.endswith("Pass") else base)
                        if c in cls_to_name), None)
        if cls in cls_to_name:
            factory_pass[factory] = cls_to_name[cls]

    # cpp -> 直接实现的 Pass
    cpp_pass = collections.defaultdict(set)
    for factory, name in factory_pass.items():
        cpp_pass[factory_owner[factory]].add(name)
    # GEN_PASS_DEF 声明的 pass（TableGen 生成，无工厂函数）
    for rel, names in cpp_gen_pass.items():
        cpp_pass[rel] |= names

    # Passes.td -> 实现该 td 所声明 pass 的 cpp。
    # 改 .td 会改变 pass 的注册名或选项，属于改动 pass 本身，要能推荐到用例。
    td_to_cpp = {}
    for td_key, names in td_file_passes.items():
        hit = {rel for rel, ps in cpp_pass.items() if ps & names}
        if hit:
            td_to_cpp[td_key] = sorted(hit)

    # 工厂被其他 cpp 注册（registerPass / addPass / rules.push_back）
    factory_registrars = collections.defaultdict(set)
    for rel, text in cpp_src.items():
        for m in FACTORY_USE.finditer(text):
            f = m.group(1)
            if f in factory_owner and factory_owner[f] != rel:
                factory_registrars[f].add(rel)

    for factory, registrars in factory_registrars.items():
        owner = factory_owner[factory]
        for reg in registrars:
            for name in cpp_pass.get(reg, set()):
                cpp_pass[owner].add(name)


    # =====================================================================
    # 步骤 3：lit 测试索引
    # =====================================================================
    # 只索引本仓库实现的 pass：pass_names 里的注册名。
    # lit 的 RUN 行里还有 MLIR 内置 pass（canonicalize/cse/debug-only）、
    # FileCheck 参数（check-prefix/enable-var-scope）、辅助脚本参数（cv/batch-matmul），
    # 这些不在 pass_names 里，自动被排除，不需要人工维护 NON_PASS_FLAGS。
    #
    # 仓库里两种写法都有：--pass-name（多数）与 -pass-name（-graph-optimize 用了 65 次），
    # 所以正则要同时认单横线和双横线。左侧要求非标识符字符，避免匹配到
    # 路径里的 -xxx 或标识符中的连字符。
    PASS_ARG = re.compile(r'(?<![\w-])-{1,2}([a-z][a-z0-9_-]+)')

    # --pass-pipeline="builtin.module(pass-a{opt=1},pass-b,func.func(pass-c))"
    # 这里面的 pass 名不带横线前缀，需要单独解析。整段可能跨行（RUN 行用 \ 续行），
    # 所以按整个文件文本匹配引号内的内容，而不是逐行。
    PIPELINE = re.compile(r'--pass-pipeline\s*=\s*(["\'])(.*?)\1', re.S)
    # pipeline 里的 pass 名：标识符，后跟 {选项} 、(嵌套) 、, 或 )
    PIPELINE_PASS = re.compile(r'(?<![\w.-])([a-z][a-z0-9_-]*[a-z0-9])\s*(?=[{(,)])')

    mlir_pass = {}
    for root, _, files in os.walk(UT):
        for fn in files:
            if not fn.endswith(".mlir"):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, UT).replace(os.sep, "/")
            text = open(path, encoding="utf-8", errors="replace").read()
            used = set()
            for line in text.splitlines():
                if "RUN:" not in line:
                    continue
                for m in PASS_ARG.finditer(line):
                    if m.group(1) in pass_names:
                        used.add(m.group(1))
            for m in PIPELINE.finditer(text):
                for p in PIPELINE_PASS.finditer(m.group(2)):
                    if p.group(1) in pass_names:
                        used.add(p.group(1))
            mlir_pass[rel] = used

    pass_tests = collections.defaultdict(set)
    for rel, used in mlir_pass.items():
        for name in used:
            pass_tests[name].add(rel)


    # =====================================================================
    # 步骤 4：归属推导
    # =====================================================================
    # C++ 关键字与控制流语句：顶层函数正则会把 `while (...) {`、
    # `switch (...) {` 误当函数定义（实测 while 出现在 44 个 cpp、switch 30 个）。
    # 它们被多个 cpp「定义」，因不唯一而被排除，但显式过滤更稳妥。
    CPP_KEYWORDS = {
        "while", "switch", "catch", "return", "sizeof", "alignof", "noexcept",
        "decltype", "throw", "typedef", "using", "namespace", "operator",
        "template", "typename", "explicit", "virtual", "override", "delete",
        "default", "this", "nullptr", "true", "false", "bool", "char", "int",
        "long", "short", "float", "double", "void", "auto", "const", "static",
        "extern", "inline", "friend", "public", "private", "protected", "class",
        "struct", "union", "enum", "goto", "break", "continue", "else", "for",
    }


    def defined_symbols(text):
        """提取 cpp 定义的符号：顶层函数、类/struct、类成员函数。

        成员函数定义形如 `RetType ClassName::method(args) const {`，
        它同时暴露两个符号：类名（ClassName）与方法名。
        漏掉成员函数会导致「只定义成员函数的 cpp」符号集为空、归属断链
        （如 BlockPtrAnalysis.cpp 的 69 个 BlockData::* 成员函数）。
        """
        syms = set()
        for m in re.finditer(
            r'^(?:[\w:<>,\*&\s]+?\s+)?([A-Za-z_]\w{4,})\s*\([^;{)]*\)\s*'
            r'(?:const\s*)?(?:override\s*)?\{', text, re.M
        ):
            syms.add(m.group(1))
        for m in CLASS_DECL.finditer(text):
            syms.add(m.group(1))
        # 成员函数定义：取类名（方法名太通用，跨类重名频繁）
        for m in re.finditer(
            r'^(?:[\w:<>,\*&\s]+?\s+)?([A-Za-z_]\w+)::([A-Za-z_]\w{3,})\s*'
            r'\([^;{)]*\)\s*(?:const\s*)?(?:override\s*)?\{', text, re.M
        ):
            syms.add(m.group(1))
        return syms - CPP_KEYWORDS


    cpp_symbols = {rel: defined_symbols(t) for rel, t in cpp_src.items()}

    # 符号归属：只认唯一定义的符号（同名不同命名空间的类不算引用）
    symbol_owner = collections.defaultdict(set)
    for rel, syms in cpp_symbols.items():
        for s in syms:
            symbol_owner[s].add(rel)

    cpp_identifiers = {rel: set(re.findall(r'\b([A-Za-z_]\w{4,})\b', t))
                       for rel, t in cpp_src.items()}

    # 符号被多少 cpp 引用
    symbol_refcount = collections.Counter()
    for rel, ids in cpp_identifiers.items():
        for s in ids:
            if s in symbol_owner and rel not in symbol_owner[s] \
                    and len(symbol_owner[s]) == 1:
                symbol_refcount[s] += 1

    # 裸访问器名：getString / getInteger / isFlag 这类「动词 + 通用名词」的名字
    # 不带领域语义，跨文件出现不代表引用关系——同名不同实现很常见。
    # 例如 BlockAuto/Analysis.cpp 的 input.getString("arch") 调的是
    # llvm::json::Object::getString，而 ProgramMappingScalarSpecialization.cpp
    # 的 getString(DictionaryAttr, ...) 是另一套实现。
    BARE_ACCESSOR = re.compile(
        r'^(?:get|set|is|has)(?:String|Integer|Bool|Int|Float|Double|Value|Name|Type|'
        r'Attr|Key|Size|Index|Count|Data|Text|Str|Flag|Kind|Style|Mode|State|Info|'
        r'List|Map|Set|Array|Vector|Result|Status|Error|Message|Label|Tag|Id|Op|'
        r'Node|Element|Item|Entry|Record|Field|Prop|Option|Config|Param|Arg)$')

    # 高特异符号：被 ≤SPECIFIC_MAX 个 cpp 引用，且不是裸访问器名
    specific = {s for s, n in symbol_refcount.items()
                if n <= SPECIFIC_MAX and not BARE_ACCESSOR.match(s)}

    symbol_users = collections.defaultdict(set)
    for rel, ids in cpp_identifiers.items():
        for s in ids & specific:
            for owner in symbol_owner[s]:
                if owner != rel:
                    symbol_users[s].add(rel)

    # include 关系：按完整路径匹配（同名头文件不能混淆）
    # include 前缀从实际写法推导，不硬编码仓库名：
    # 形如 "ascend/include/Xxx.h"、"third_party/ascend/include/Xxx.h" 的前缀
    # 都能由「include 路径去掉头文件相对路径」得到。
    header_index = collections.defaultdict(set)      # include 写法 -> {头文件}
    header_rel = {}                                  # 头文件 -> 相对 include/ 的路径
    def split_include_key(key):
        """头文件 key -> (模块前缀, 相对 include/ 的路径)；不是头文件返回 None。"""
        if not key.endswith(".h"):
            return None
        if key.startswith("include/"):
            return "", key[len("include/"):]
        if "/include/" in key:
            mod, rel = key.split("/include/", 1)
            return mod, rel
        return None


    for k in src:
        parsed = split_include_key(k)
        if parsed:
            header_rel[k] = parsed[1]

    for k, rel in header_rel.items():
        header_index[rel].add(k)
        parts = rel.split("/")
        for i in range(len(parts)):
            header_index["/".join(parts[i:])].add(k)

    # 推导前缀：扫描所有 #include 写法，减去已知头文件路径后缀
    include_prefixes = collections.Counter()
    for text in src.values():
        for m in re.finditer(r'#include\s+"([^"]+)"', text):
            path = m.group(1)
            for rel in header_rel.values():
                if path.endswith(rel) and len(path) > len(rel):
                    include_prefixes[path[:-len(rel)]] += 1
                    break
    for prefix in include_prefixes:
        for k, rel in header_rel.items():
            header_index[prefix + rel].add(k)

    # 头文件 -> 实现它的 cpp。
    # 不能只按同名推导：仓库里 94 个 cpp（39%）没有同名头文件，
    # 声明常在别处（如 BatchAnalysis.cpp 的声明在 BatchRequest.h）。
    # 补充途径：cpp 自己 include 的本仓库头文件，且该头文件只被它一个 cpp include
    # （唯一实现），此时可认定该头文件由它实现。
    header_to_cpp = {}
    for k in src:
        parsed = split_include_key(k)
        if not parsed:
            continue
        # 形如 include/X.h 或 costmodel/include/X.h -> 同模块的 lib/X.cpp
        mod, rel = parsed
        cpp = (mod + "/" if mod else "") + "lib/" + os.path.splitext(rel)[0] + ".cpp"
        if cpp in src:
            header_to_cpp[k] = cpp

    # 统计每个头文件被哪些 cpp include
    header_includers = collections.defaultdict(set)
    for k, text in src.items():
        if not is_cpp_file(k):
            continue
        for m in re.finditer(r'#include\s+"([^"]+)"', text):
            for h in header_index.get(m.group(1), set()):
                header_includers[h].add(k)

    # cpp -> 它 include 的本仓库头文件（用于推导「谁实现了这个头」）
    cpp_headers = collections.defaultdict(set)
    for k, text in src.items():
        if not is_cpp_file(k):
            continue
        for m in re.finditer(r'#include\s+"([^"]+)"', text):
            for h in header_index.get(m.group(1), set()):
                cpp_headers[k].add(h)

    for h, includers in header_includers.items():
        if h in header_to_cpp or len(includers) != 1:
            continue
        # 唯一 include 该头文件的 cpp，且该 cpp 不 include 其它同目录的兄弟头
        # （避免把聚合头文件如 Passes.h 归属给某个 cpp）
        owner = next(iter(includers))
        siblings = {x for x in cpp_headers[owner]
                    if x.rsplit("/", 1)[0] == h.rsplit("/", 1)[0]}
        if len(siblings) == 1:
            header_to_cpp[h] = owner

    # include 依赖是双向的，两个方向都要建：
    #   cpp_dependents  谁 include 了我的头（我被谁依赖）
    #   cpp_dependencies 我 include 的头由谁实现（我依赖谁）
    # 只做前者会漏掉「实现分散在多个 cpp」的情况——
    # 如 PropagateUnrealizedCastDown 声明在 AutoBlockify.h，
    # AutoBlockify.cpp 定义构造与 matchAndRewrite，RewriteOperation.cpp
    # 实现 17 个成员函数，后者只能靠「我 include 的头由谁实现」归属。
    cpp_dependents = collections.defaultdict(set)      # cpp -> include 它的 cpp
    cpp_dependencies = collections.defaultdict(set)    # cpp -> 它依赖的 cpp
    for k, text in src.items():
        if not is_cpp_file(k):
            continue
        for m in re.finditer(r'#include\s+"([^"]+)"', text):
            for h in header_index.get(m.group(1), set()):
                target = header_to_cpp.get(h)
                if target and target != k:
                    cpp_dependents[to_cpp_key(target)].add(to_cpp_key(k))
                    cpp_dependencies[to_cpp_key(k)].add(to_cpp_key(target))


    # =====================================================================
    # 步骤 5：pybind 绑定层
    # =====================================================================
    # 有些 lit 测试不跑 triton-opt pass，而是通过 Python 脚本调 pybind 绑定的
    # C++ 函数，例如：
    #   RUN: %PYTHON %S/Inputs/rewrite.py %s --cv | FileCheck %s
    #   rewrite.py: ascend.passes.ttir.rewrite_block_batching(...)
    #   triton_ascend.cc: m.def("rewrite_block_batching", ...) → cfg::rewriteBlockBatching
    #   lib/TritonToGraph/BlockBatching/BatchRewrite.cpp:2263
    # 这类调用链完全不经过 pass 注册名，pass 映射覆盖不到，需要单独解析。

    def include_closure(entry, max_depth=1):
        """从 entry cpp 出发沿 include 关系展开闭包，返回 {cpp}。

        max_depth 限制递归层数：实测深度 1 只加 3 个，深度 5 已膨胀到 31 个
        （TLAToLinalgPass.cpp），其中多数是间接依赖的通用工具，不该算作
        「改这个绑定要跑的测试」。
        """
        seen, frontier = {entry}, {entry}
        for _ in range(max_depth):
            nxt = set()
            for cur in frontier:
                if cur not in cpp_src:
                    continue
                for m in re.finditer(r'#include\s+"([^"]+)"', cpp_src[cur]):
                    for h in header_index.get(m.group(1), set()):
                        target = header_to_cpp.get(h)
                        if target:
                            key = to_cpp_key(target)
                            if key not in seen:
                                nxt.add(key)
            if not nxt:
                break
            seen |= nxt
            frontier = nxt
        return seen


    # 绑定函数名 -> 它调用的 C++ 符号。
    # 三种引用形式都要认：
    #   mlir::triton::ns::func(...)     带命名空间的调用
    #   func(...)                       无命名空间的调用
    #   &func                           函数指针引用（m.def("x", &func) 是常见写法，
    #                                   如 tla_builder.cc 的 m.def("get_tla_kernel_features", &getTLAKernelFeatures)）
    bind_func_symbols = {}
    for rel, text in bind_src.items():
        defs = list(re.finditer(r'm\.def\s*\(\s*"([^"]+)"', text))
        for i, m in enumerate(defs):
            end = defs[i + 1].start() if i + 1 < len(defs) else len(text)
            block = text[m.start():end]
            # mlir::triton:: 后面可能直接跟函数名（无中间命名空间），
            # 如 mlir::triton::createTLAToLinalgPass —— 仓库里有 15 个这种形式，
            # 只匹配 `mlir::triton::\w+::(\w+)` 会全部漏掉。
            syms = {g.group(2) for g in re.finditer(
                r'mlir::triton::(?:(\w+)::)?(\w+)', block)}
            syms |= set(re.findall(r'(?<![\w:>.])([a-z][a-zA-Z]{7,})\s*\(', block))
            syms |= set(re.findall(r'&\s*([A-Za-z_]\w{6,})\b', block))
            bind_func_symbols.setdefault(m.group(1), set()).update(syms)

    # C++ 符号 -> 定义它的源文件。
    # 绑定文件自身（.cc）也可能有定义——tla_builder.cc 定义了 getTLAKernelFeatures
    # 等符号，只在 cpp_src 里找会漏掉。
    # 定义可能带命名空间限定（`std::unique_ptr<...> mlir::triton::createXxxPass() {`），
    # 所以名字前要允许 `ns::` 段；只取最后一段作为符号名。
    SYMBOL_DEF = re.compile(
        r'^(?:[\w:<>,\*&\s]+?\s+)?(?:[\w:]*::)?([A-Za-z_]\w{4,})\s*\([^;{)]*\)\s*'
        r'(?:const\s*)?\{', re.M)
    symbol_cpp = collections.defaultdict(set)
    for rel, text in cpp_src.items():
        for m in SYMBOL_DEF.finditer(text):
            symbol_cpp[m.group(1)].add(rel)
    # 绑定文件里的定义：key 用文件路径（后续按需转成 cpp key）
    bind_symbol_file = collections.defaultdict(set)
    for rel, text in bind_src.items():
        for m in SYMBOL_DEF.finditer(text):
            bind_symbol_file[m.group(1)].add(rel)

    # 绑定函数名 -> {源文件}（入口 + include 闭包）。
    # 入口可能有两类：lib/ 下的 cpp，或绑定文件自身（.cc，如 tla_builder.cc
    # 自己定义了 getTLAKernelFeatures）。后者用 <文件路径> 作 key 单独标记。
    #
    # 闭包深度要区分绑定性质：
    #   add_xxx(pm)  只是 `pm.addPass(createXxxPass())` 的包装，被测对象是 pass
    #                本身（已由 pass 映射覆盖），闭包展开没有意义——深度 1 即可。
    #                实测无限深度会把 add_tla_to_linalg 从 1 个 cpp 拉到 32 个
    #                （含 TritonToUnstructure、Utils 等无关模块），纯属误报。
    #   其它绑定     真正实现功能（如 rewrite_block_batching），改动会波及
    #                include 闭包内的实现文件，展开到深度 2。
    bind_func_cpp = {}
    bind_func_self = collections.defaultdict(set)        # 绑定函数 -> 定义它的 .cc
    for func, syms in bind_func_symbols.items():
        entries = set()
        for s in syms:
            # 只认唯一定义的符号，避免同名不同命名空间误判
            owners = symbol_cpp.get(s, set())
            if len(owners) == 1:
                entries |= owners
            files = bind_symbol_file.get(s, set())
            if len(files) == 1:
                bind_func_self[func] |= files
        depth = 1 if func.startswith("add_") else 2
        cpp_all = set()
        for e in entries:
            cpp_all |= include_closure(e, depth)
        if cpp_all:
            bind_func_cpp[func] = cpp_all

    # lit 测试 -> 它调用的绑定函数（通过 Python 脚本）
    PY_SCRIPT = re.compile(r'%PYTHON\s+(\S+\.py)')
    # 绑定模块的别名有多个，不能只认 ascend：
    #   from triton._C.libtriton import ascend            -> ascend.xxx()      34 处
    #   from triton._C.libtriton.ascend import ir as ascend_ir -> ascend_ir.xxx() 106 处
    #   from triton._C.libtriton import ascend as ascend_binding / ascend_capi
    # ascend_ir 是 libtriton.ascend.ir 的别名，同样能调到绑定函数。
    # 左侧要求非标识符字符，避免匹配到 xxx_ascend 之类的标识符。
    PY_BIND_CALL = re.compile(
        r'(?<![\w.])(?:ascend|ascend_ir|ascend_binding|ascend_capi)'
        r'(?:\.\w+)*\.(\w+)\s*\(')
    bind_tests = collections.defaultdict(set)          # 绑定函数名 -> {lit 测试}
    for root, _, files in os.walk(UT):
        for fn in files:
            if not fn.endswith(".mlir"):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, UT).replace(os.sep, "/")
            text = open(path, encoding="utf-8", errors="replace").read()
            scripts = set(PY_SCRIPT.findall(text))
            if not scripts:
                continue
            for script in scripts:
                script_path = os.path.normpath(os.path.join(root, script.replace("%S", ".")))
                if not os.path.isfile(script_path):
                    continue
                script_text = open(script_path, encoding="utf-8", errors="replace").read()
                for m in PY_BIND_CALL.finditer(script_text):
                    if m.group(1) in bind_func_cpp:
                        bind_tests[m.group(1)].add(rel)

    # pytest 用例 -> 它调用的绑定函数。
    # pytest 用例直接调绑定函数（不经过 backend 的 py），例如
    #   test_block_batching_selection.py: ascend.score_block_ttir(module, ...)
    # 用例路径用 Map 的 key 形态（third_party/ascend/unittest/...），
    # 便于与 Python 侧覆盖率 map 对齐。
    #
    # 用例识别不能只看文件名：tla_ut 下 125 个用例是 op 命名的
    # （cube/mmad.py、scope/pipeline.py），靠 tla_ut/conftest.py 的
    # pytest_collect_file 钩子收集。判定依据是「文件里有 def test_」，
    # 同时排除 lit 的辅助脚本（Inputs/ 下）与 conftest.py 自身。
    PY_TEST_DEF = re.compile(r'^(?:    )?def test_', re.M)
    bind_pytest = collections.defaultdict(set)         # 绑定函数名 -> {pytest 用例路径}
    for root, _, files in os.walk(UT):
        for fn in files:
            if not fn.endswith(".py") or fn == "conftest.py":
                continue
            path = os.path.join(root, fn)
            rel = "third_party/ascend/unittest/" + \
                os.path.relpath(path, UT).replace(os.sep, "/")
            if "/Inputs/" in rel:
                continue                              # lit 的辅助脚本
            text = open(path, encoding="utf-8", errors="replace").read()
            if not (fn.startswith("test_") or PY_TEST_DEF.search(text)):
                continue
            for m in PY_BIND_CALL.finditer(text):
                # 合法绑定函数：归属到 cpp 的、或 .cc 自身定义的、
                # 或 .cc 里 m.def 暴露的（含 lambda 型，不一定有顶层符号）
                if (m.group(1) in bind_func_cpp or m.group(1) in bind_func_self
                        or any(m.group(1) in funcs for funcs in cc_bind_funcs.values())):
                    bind_pytest[m.group(1)].add(rel)

    # cpp -> {lit 测试} / {pytest 用例}（经绑定层）
    cpp_bind_tests = collections.defaultdict(set)
    cpp_bind_pytest = collections.defaultdict(set)
    for func, tests in bind_tests.items():
        for cpp in bind_func_cpp.get(func, set()):
            cpp_bind_tests[cpp] |= tests
    for func, cases in bind_pytest.items():
        for cpp in bind_func_cpp.get(func, set()):
            cpp_bind_pytest[cpp] |= cases
        # 定义在绑定文件自身的符号（如 tla_builder.cc）
        for f in bind_func_self.get(func, set()):
            cpp_bind_pytest[f] |= cases

    # .cc 绑定层自身 → 调用它暴露的绑定函数的用例。
    # lambda 型 m.def 里可能没有顶层 C++ 符号（如 registry.insert<...Dialect>()
    # 是方言注册），bind_func_cpp 为空，但 m.def 名字是 Python 侧的调用入口，
    # 改 .cc 时调用这些入口的用例都要跑。
    cc_to_pytest = collections.defaultdict(set)
    for cc, funcs in cc_bind_funcs.items():
        for func in funcs:
            cc_to_pytest[cc] |= bind_pytest.get(func, set())

    # libdevice 字节码（backend/lib/libdevice.*.bc）改动会影响所有调用
    # libdevice 函数的用例。字节码是二进制，无法静态映射到具体函数，
    # 只能按"调用 libdevice"识别用例。
    LIBDEVICE_CALL = re.compile(
        r'(?:triton\.language\.extra\.libdevice|from triton\.language\.extra import libdevice|'
        r'\bextra\.libdevice\.|libdevice\.\w+\s*\()')
    libdevice_pytest = set()
    for root, _, files in os.walk(UT):
        for fn in files:
            if not fn.endswith(".py") or fn == "conftest.py":
                continue
            path = os.path.join(root, fn)
            rel = "third_party/ascend/unittest/" + \
                os.path.relpath(path, UT).replace(os.sep, "/")
            if "/Inputs/" in rel:
                continue
            text = open(path, encoding="utf-8", errors="replace").read()
            if not (fn.startswith("test_") or PY_TEST_DEF.search(text)):
                continue
            if LIBDEVICE_CALL.search(text):
                libdevice_pytest.add(rel)


    # =====================================================================
    # 步骤 6：gtest 单元测试（CMake 权威映射）
    # =====================================================================
    # unittest/ 下有 C++ gtest 单元测试，它们不跑 pass、也不经 pybind，
    # 而是直接链接被测的 cpp。CMakeLists.txt 里明确列了依赖，是最权威的映射：
    #   add_triton_ut(NAME TestX  SRCS XTest.cpp  LIBS TritonPtrAnalysis ...)
    #   add_executable(TestY  YTest.cpp  ${_BLOCK_BATCHING_LIB}/BatchExpr.cpp ...)
    # LIBS 是库名，需要先从 lib/**/CMakeLists.txt 的 add_triton_library 拿到「库 -> cpp」。

    lib_to_cpp = collections.defaultdict(set)          # CMake 库名 -> {cpp}
    for _, mod_lib, _ in SRC_MODULES:
        for root, _, files in os.walk(mod_lib):
            if "CMakeLists.txt" not in files:
                continue
            text = open(os.path.join(root, "CMakeLists.txt"), encoding="utf-8",
                        errors="replace").read()
            for m in re.finditer(
                r'add_(?:triton|mlir)_library\s*\(\s*(\w+)\s*(.*?)\n\)', text, re.S
            ):
                for s in re.findall(r'([\w/]+\.cpp)', m.group(2)):
                    path = os.path.normpath(os.path.join(root, s))
                    if os.path.isfile(path):
                        lib_to_cpp[m.group(1)].add(
                            os.path.relpath(path, mod_lib).replace(os.sep, "/"))

    gtest_cpp = collections.defaultdict(set)           # gtest 名 -> {cpp}
    gtest_src = {}                                     # gtest 名 -> 测试源文件
    for root, _, files in os.walk(UT):
        if "CMakeLists.txt" not in files:
            continue
        text = open(os.path.join(root, "CMakeLists.txt"), encoding="utf-8",
                    errors="replace").read()

        # add_triton_ut(NAME X  SRCS a.cpp b.cpp  LIBS LibA LibB)
        for m in re.finditer(r'add_triton_ut\s*\(\s*NAME\s+(\w+)\s+(.*?)\n\)',
                             text, re.S):
            name, body = m.group(1), m.group(2)
            sr = re.search(r'SRCS\s+(.*?)(?=\n\s*(?:LIBS|LINK_LIBS|DEPENDS)\b|\Z)',
                           body, re.S)
            gtest_src[name] = re.findall(r'([\w/]+\.cpp)', sr.group(1)) if sr else []
            lb = re.search(r'LIBS\s+(.*)', body, re.S)
            if lb:
                for lib in re.findall(r'\b([A-Za-z]\w+)\b', lb.group(1)):
                    gtest_cpp[name] |= lib_to_cpp.get(lib, set())

        # add_executable(Name  Test.cpp  ${_SOME_LIB}/X.cpp ...) —— 直接列源文件
        for m in re.finditer(r'add_executable\s*\(\s*(\w+)\s+(.*?)\n\)', text, re.S):
            name, body = m.group(1), m.group(2)
            srcs = re.findall(r'([\w/]+\.cpp)', body)
            gtest_src[name] = srcs[:1]
            for s in srcs:
                # ${_BLOCK_BATCHING_LIB}/BatchExpr.cpp 这类写法：取文件名回 lib/ 下找
                base = s.rsplit("/", 1)[-1]
                if base in cpp_src:
                    gtest_cpp[name].add(base)
                else:
                    hit = [c for c in cpp_src if c.endswith("/" + base) or c == base]
                    if len(hit) == 1:
                        gtest_cpp[name].add(hit[0])

    cpp_gtest = collections.defaultdict(set)           # cpp -> {gtest}
    for name, cpps in gtest_cpp.items():
        for cpp in cpps:
            cpp_gtest[cpp].add(name)


    # =====================================================================
    # 汇总归属
    # =====================================================================
    # 引用方必须是「强归属」（自己定义工厂），否则传递会雪崩——
    # 实测不限强度地迭代到不动点，会让 DebugUtils.cpp 涨到 89 个 pass / 433 测试
    # （近乎全量），把漏报换成了误报。
    # 但 B 的强归属可能是「B 注册了 C 的工厂」这类间接传递（写进 cpp_pass），
    # 所以这里用 cpp_pass（含工厂注册传递）而非单看 cpp_to_pass。

    # 扇入：被多少个 cpp 引用（符号引用 + include 双向）。
    # 用于识别通用工具类——它们的测试不该算作「改引用方要跑的测试」。
    cpp_fanin = collections.Counter()
    for rel in cpp_src:
        refs = set()
        for s in cpp_symbols.get(rel, set()):
            if s in specific:
                refs |= symbol_users.get(s, set())
        refs |= cpp_dependents.get(rel, set()) | cpp_dependencies.get(rel, set())
        cpp_fanin[rel] = len(refs - {rel})

    # 工具类降权：扇入高但自己不是 Pass 实现的 cpp，不当传播源。
    # 强归属的 cpp 是 Pass 实现，即使扇入高也保留——
    # 如 TritonToLinalgPass.cpp 扇入 21，它是真正的被测对象。
    #
    # HUB_FANIN 取 15，依据是阈值敏感性扫描（20 个离散扇入取值各跑一遍）：
    #   阈值 >= 16  DecoupleComputeAndMemory.cpp（未编译的死代码）会拿到 29 个测试，纯误报
    #   阈值 == 15  误报归零，中位召回不变（18），平均召回只降 0.1（33.6 -> 33.5）
    #   阈值 <= 12  平均召回开始明显下降（32.8 -> 31.6），损失真覆盖
    # 所以 15 是「无死代码误报」与「召回损失最小」的交界点。
    # 非强归属 cpp 的扇入取值离散，阈值只在这些取值上有区别，改仓库后需重跑扫描确认。
    HUB_FANIN = 15
    hub_sources = {rel for rel in cpp_src
                   if cpp_fanin[rel] >= HUB_FANIN and not cpp_pass.get(rel)}

    cpp_to_pass = {}
    for rel in cpp_src:
        found = {name: STRONG for name in cpp_pass.get(rel, set())}
        for s in cpp_symbols.get(rel, set()):
            if s not in specific:
                continue
            for user in symbol_users.get(s, set()):
                if not cpp_pass.get(user):
                    continue                      # 引用方必须有强归属才传递
                for name in cpp_pass[user]:
                    found[name] = max(found.get(name, 0), MEDIUM)
        # 两个方向的 include 依赖都要算：被谁依赖 + 依赖谁
        for user in cpp_dependents.get(rel, set()) | cpp_dependencies.get(rel, set()):
            if not cpp_pass.get(user):
                continue
            for name in cpp_pass[user]:
                if name not in found:
                    found[name] = WEAK
        cpp_to_pass[rel] = found

    # 补充一趟：引用方放宽到「有任意归属」，但排除工具类传播源。
    # 只补一趟、不迭代——迭代会让中等归属互相传递，重新走向雪崩。
    # 工具类（hub_sources）的测试与引用方无因果关系：
    # Utils/Utils.cpp 扇入 43、DynamicCVPipeline/Common/Utils.cpp 扇入 101，
    # 它们被大量 cpp include，但改引用方不需要跑它们的测试。
    # 这趟能救回「引用方只有中/弱归属」的 cpp（如 MaskAnalysis.cpp）。
    # 已有绑定层归属的 cpp 不参与：它们的绑定测试由下一段专门传递，
    # 在这里填 pass 归属会让那段跳过它，反而丢失绑定测试。
    for rel in cpp_src:
        if cpp_to_pass[rel] or cpp_bind_tests.get(rel) or cpp_bind_pytest.get(rel):
            continue                              # 已有归属的保持原强度，不改动
        found = {}
        for s in cpp_symbols.get(rel, set()):
            if s not in specific:
                continue
            for user in symbol_users.get(s, set()):
                if user in hub_sources:
                    continue
                for name in cpp_to_pass.get(user, {}):
                    found[name] = max(found.get(name, 0), MEDIUM)
        for user in cpp_dependents.get(rel, set()) | cpp_dependencies.get(rel, set()):
            if user in hub_sources:
                continue
            for name in cpp_to_pass.get(user, {}):
                if name not in found:
                    found[name] = WEAK
        cpp_to_pass[rel] = found

    # 符号/include 引用方若只有 pybind 绑定归属（不经 pass），也要传递。
    # 例如 BatchLayoutAnalysis.cpp 的 planBatchLayouts 被 BatchRewrite.cpp 引用，
    # 而 BatchRewrite 靠 rewrite_block_batching 绑定归属，不在 cpp_to_pass 里。
    for rel in cpp_src:
        if cpp_bind_tests.get(rel) or cpp_bind_pytest.get(rel):
            continue
        for s in cpp_symbols.get(rel, set()):
            if s not in specific:
                continue
            for user in symbol_users.get(s, set()):
                if cpp_to_pass.get(user):
                    continue
                cpp_bind_tests[rel] |= cpp_bind_tests.get(user, set())
                cpp_bind_pytest[rel] |= cpp_bind_pytest.get(user, set())
        for user in cpp_dependents.get(rel, set()) | cpp_dependencies.get(rel, set()):
            if cpp_to_pass.get(user):
                continue
            cpp_bind_tests[rel] |= cpp_bind_tests.get(user, set())
            cpp_bind_pytest[rel] |= cpp_bind_pytest.get(user, set())

    cpp_to_bind = {}
    cpp_to_pytest = {}
    for rel in cpp_src:
        cpp_to_bind[rel] = sorted(cpp_bind_tests.get(rel, set()))
        cpp_to_pytest[rel] = sorted(cpp_bind_pytest.get(rel, set()))

    cpp_to_gtest = {rel: sorted(cpp_gtest.get(rel, set())) for rel in cpp_src}


    def tests_of(cpp):
        out = set()
        for name in cpp_to_pass.get(cpp, {}):
            out |= pass_tests.get(name, set())
        out |= set(cpp_to_bind.get(cpp, []))
        return out



    return {
        "cpp_to_pass": cpp_to_pass,
        "cpp_to_bind_tests": cpp_to_bind,
        "cpp_to_bind_pytest": cpp_to_pytest,
        "cpp_to_gtest": cpp_to_gtest,
        "pass_to_tests": {k: sorted(v) for k, v in pass_tests.items()},
        "header_to_cpp": {k: to_cpp_key(v) for k, v in header_to_cpp.items()},
        "header_includers": {k: sorted(to_cpp_key(x) for x in v)
                             for k, v in header_includers.items() if v},
        "td_to_cpp": td_to_cpp,
        "cc_to_pytest": {k: sorted(v) for k, v in cc_to_pytest.items()},
        "libdevice_pytest": sorted(libdevice_pytest),
    }


def _to_map_key(path):
    """git 相对路径（已剥离 SOURCE_PREFIX）-> 映射表 key；不是源码文件返回 None。"""
    if path.endswith((".cpp", ".cc")):
        for mod in LIB_DIRS:
            if path.startswith(mod + "/"):
                return path[len(mod) + 1:]
        # 绑定层 .cc 不在 lib/include 下，key 保留完整相对路径
        return path if path.endswith(".cc") else None
    if path.endswith((".h", ".td")):
        for mod in INC_DIRS:
            if path.startswith(mod + "/"):
                return path
        return None
    # libdevice 字节码（backend/lib/libdevice.*.bc）——改动会影响所有 libdevice 用例
    if path.endswith(".bc") and path.startswith("backend/lib/"):
        return path
    return None


def _cpps_of(index, key):
    """改动的映射表 key -> 受影响的 cpp 集合。"""
    cpp_to_pass = index["cpp_to_pass"]
    if key.endswith((".cpp", ".cc")):
        return {key} if key in cpp_to_pass else set()
    if key.endswith(".h"):
        if key in index["header_to_cpp"]:
            return {index["header_to_cpp"][key]}
        return {c for c in index["header_includers"].get(key, []) if c in cpp_to_pass}
    if key.endswith(".td"):
        return {c for c in index["td_to_cpp"].get(key, []) if c in cpp_to_pass}
    return set()


def changed_cpp_files(diff_output):
    """从 unified diff 提取改动的 C/C++ 源文件（仓库相对路径）。

    只判断「有没有 C++ 改动」，不做归属推导——用于决定是否触发全量。
    a/ 与 b/ 都扫：被删除的文件只在 --- a/ 侧出现。
    """
    return [SOURCE_PREFIX + k for k in _changed_keys(diff_output)]


def _changed_keys(diff_output):
    """从 unified diff 提取改动的源码文件（映射表 key 形态）。

    a/ 与 b/ 都扫：被删除的文件只在 --- a/ 侧出现。
    """
    keys = set()
    for path in re.findall(r"(?:^|\s)(?:a|b)/([^\s]+)", diff_output, flags=re.M):
        if not path.startswith(SOURCE_PREFIX):
            continue
        key = _to_map_key(path[len(SOURCE_PREFIX):])
        if key:
            keys.add(key)
    return sorted(keys)


def select_tests_for_diff(root, diff_output, index=None):
    """PR diff -> 受影响的 cpp -> 推荐用例。

    Args:
        root: third_party/ascend 目录路径
        diff_output: unified diff 内容
        index: 可选，build_index() 的结果；缺省时现场扫描

    Returns:
        {
            "changed_files": {改动路径: [受影响的 cpp, ...]},
            "selected_tests": [推荐用例路径, ...],
            "lit": [...], "pytest": [...], "gtest": [...],
            "unresolved": [推导不出 cpp 的改动路径],
        }
    """
    if index is None:
        index = build_index(root)

    cpp_to_pass = index["cpp_to_pass"]
    pass_to_tests = index["pass_to_tests"]
    cpp_bind_tests = index["cpp_to_bind_tests"]
    cpp_bind_pytest = index["cpp_to_bind_pytest"]
    cpp_gtest = index["cpp_to_gtest"]
    cc_to_pytest = index.get("cc_to_pytest", {})
    libdevice_pytest = index.get("libdevice_pytest", [])

    changed_files = {}
    unresolved = []
    cpps = set()
    cc_changed = set()      # 改动的 .cc 绑定层
    bc_changed = set()      # 改动的 .bc（libdevice 字节码）
    for key in _changed_keys(diff_output):
        if key.endswith(".bc"):
            bc_changed.add(key)
            changed_files[key] = []
            continue
        if key.endswith(".cc") and key in cc_to_pytest:
            # .cc 绑定层：除了 cpp 归属，还查它暴露的绑定函数被哪些用例调用
            cc_changed.add(key)
        got = _cpps_of(index, key)
        changed_files[key] = sorted(got)
        if not got and not key.endswith(".cc"):
            unresolved.append(key)
        cpps |= got

    lit, pytest, gtest = set(), set(), set()
    for cpp in cpps:
        for name in cpp_to_pass.get(cpp, {}):
            lit |= set(pass_to_tests.get(name, []))
        lit |= set(cpp_bind_tests.get(cpp, []))
        pytest |= set(cpp_bind_pytest.get(cpp, []))
        gtest |= set(cpp_gtest.get(cpp, []))
    # .cc 绑定层：它暴露的绑定函数被哪些用例调用
    for cc in cc_changed:
        pytest |= set(cc_to_pytest.get(cc, []))
    # .bc 改动：libdevice 字节码，影响所有调用 libdevice 的用例
    if bc_changed:
        pytest |= set(libdevice_pytest)

    lit = sorted(lit)
    pytest = sorted(pytest)
    gtest = sorted(gtest)
    # lit 用例路径相对 unittest/，补全为仓库相对路径以便与 pytest 对齐
    lit_full = [TEST_PREFIX + t for t in lit]
    return {
        "changed_files": changed_files,
        "lit": lit_full,
        "pytest": pytest,
        "gtest": gtest,
        "selected_tests": sorted(set(lit_full) | set(pytest) | set(gtest)),
        "unresolved": sorted(unresolved),
    }
