# 三阶段 debug 信息存储方案

## 概述

### 目标

在编译器三个 IR 阶段（ACIR / Structured GFIR / HWIR）分别产出独立的 debug 文件，
单独存储三类位置信息——MLIR Location、`location` 字典、`origin`（Occurrence）。

### 用途定位（收窄）

这些 debug 文件只在**阶段成功完成并发布后**存在（挂载点是各阶段成功返回之后），
因此它们**不能帮助定位"导致本次 compile/link/emit 失败"的错误**。它们的实际用途是：

- 供**后续阶段**（如 emit 阶段读取 ACIR/GFIR 的溯源）定位；
- 供**离线分析**（定位已成功产物的资源来源、检查 provenance 完整性）；
- 供**外部工具**（IDE、调试器、覆盖率、lint）消费。

失败路径不读取或发布尚未完成的 debug 文件。即时诊断继续直接输出 MLIR diagnostic；
exporter 与诊断共用 source-site 三元引用到 authored location 的 resolver。当 op 自身
location 不足但存在合法的 `ac.source_site`/`ac.control_site` 时，可把 authored
location 作为 diagnostic note 附加；主 diagnostic location 不被替换。没有显式
provenance 时不猜测，全局 manifest/owner/闭包错误仍可使用 `UnknownLoc`。

实现为独立 pass/旁路收集，不改动现有 IR 语义，优先保证功能可用，同时控制编译时间增幅。

### 实现边界（最小侵入，合同）

exporter 的**全部核心逻辑**（数据构建、canonical 序列化、schema/canonical validator、
DebugOccurrence 检查、occurrence/target/排序/ID/引用解析）都放在**新增文件**中，不
改写现有文件的实现主体。对现有文件的改动**限于最小侵入的调用点**，具体如下：

| 阶段 | 侵入点（唯一允许的改动） |
| --- | --- |
| ACIR | 仅在 `compileStructuredPythonSourceUnit`（`SourceUnit.cpp`）内、`stripStructuredProvenance` 之前，插入条件调用：`if (emitDebug) debug = collectSourceACIRDebug(...)`（以及标准失败传播）。这是拿到 strip 前 StaticExpr 来源的唯一可靠方式。operation ID 的确定性 pre-order 分配、debug 文本收集与 `ac.debug_sha256` 绑定全部封装在该接口内部，调用者不得自行分配 ID 或复刻遍历顺序。 |
| GFIR | 在 `linkStructuredUnits()` 成功返回后，于 `link.cpp` 工具层条件调用 `collectGFIRDebug(...)`，并将返回文本的 SHA-256 作为 `ac.debug_sha256` 写入 GFIR package；不得在此内联收集、序列化或校验逻辑。 |
| HWIR | 仅在 `emit.cpp` 的 target 分支之前，插入**一行** target 无关的 `collectHWIRDebug(...)` 调用。 |

约束：

- `collectSourceACIRDebug` / `collectGFIRDebug` / `collectHWIRDebug` 以及其全部实现，都必须
  定义在**新增文件**里（例如 `compiler/lib/Compiler/DebugInfo*.{h,cpp}`），不得把逻辑
  内联进 `SourceUnit.cpp` / `StructuredLink.cpp` / `emit.cpp` 的现有函数体。
- 现有文件只允许增加**上述调用点 + 相应 include + 参数/返回值/绑定摘要的传递**，
  不得改动现有硬件语义；开启 debug 时 GFIR package 增加绑定摘要，因此 artifact 字节及
  design hash 按合同变化，关闭 debug 时保持原字节。
- **参数/返回值传递路径**：ACIR 阶段的 debug 内容通过扩展 `SourceUnitArtifacts`
  结构体（`SourceUnit.h`）新增一个可选 debug 字段返回，`compileStructuredPythonSourceUnit`
  （`compileStructuredPythonSourceUnit`，当前签名为 `(ModuleOp transport, DictionaryAttr sourceOwner,
  const SourceHeaderRegistry &headers, EmitError emitError)`）新增一个布尔 `emitDebug`
  入参用于开关；GFIR/HWIR 阶段的 collector 各自新增函数，由 `link.cpp` / `emit.cpp`
  的调用点直接接收返回值，无需改动既有函数签名之外的语义。
- 三个 collector 共享同一个 C++ 实现（见"文件角色、验证职责与原子发布"的共享实现
  权威条款），不得各自复制一套 schema/serializer/validator。

### 阅读顺序

本文先说明三阶段共用的背景、schema、排序和 identity 合同，再依次说明 ACIR、GFIR、
HWIR 三个阶段。三个阶段均按同一顺序展开：先确定输入和挂载点，再规定 `source`，随后
列出收集的 records，最后说明文件命名与登记。跨阶段的 CLI、发布、验证和性能约束集中
放在最后，避免打断单个阶段的数据流。

| 阶段 | exporter 输入 | 阶段特有内容 | 发布位置 |
| --- | --- | --- | --- |
| ACIR | strip 前的 ACIR IR + `ac.source_sites` | `static_expr` | `<stem>.acir.debug.json` |
| GFIR | link 成功返回的最终 GFIR package | 无 `static_expr` | GFIR 目录内 `debug.json` |
| HWIR | final lowering 后、backend target 分支前的 HWIR | `occurrence`、`authored_site_ref` | emit bundle 内 `debug.json` |

## 背景与共同基础

### 现状（基线）

- 已有 `FinalSourceMap`（`compiler/lib/Compiler/FinalSourceMap.{h,cpp}`），只在
  **最终 emit 阶段**为每个 SourceOwner 产出一份 `role="source-map"` 的 JSON，
  顶层字段为 `{generated_files, kind, origins, source, version}`；每条 `origins`
  记录的字段为 `{operation, origin, location}`。
  - `origin` = Occurrence 字典（`ac.origin` 属性），`location` = MLIR Location。
  - 依赖 `SourceProvenance.h` 的 `AuthoredSite` / `lookupAuthoredSite` /
    `decodeAuthoredLocation` / `authoredSiteSpan`。

- 三类位置信息在现有管线里的存活情况（实测）：

  | 类型 | ACIR | GFIR | HWIR |
  | --- | --- | --- | --- |
  | MLIR Location（`op.getLoc()`） | 有 | 保留（`replaceLocs=false`） | 保留/透传 |
  | `location` 字典（StaticExpr/参数上的结构化 span） | 有 | 部分擦除 | 重新合成 `line=1` 占位 |
  | `origin`（Occurrence） | 有 | 大面积擦除（`stripStructuredProvenance`） | 重新合成空 `ast_path=[]` |

- 结论：当前只有 MLIR Location 稳定贯穿三阶段；`location` 字典和 `origin`
  在 ACIR→GFIR 之后逐步失真或丢失。

### `ac.source_sites` 的准确角色（重要修正）

`SourceProvenance.h` 的 `encodeAuthoredSites` / `readAuthoredSites` 把**精选的、
跨阶段保留的 authored 语义站点**编码进顶层 `ac.source_sites` 属性：

- `PythonImportRecords.cpp` 的 `encodeAuthoredSites` 调用点 — ACIR 编译时写入
- `StructuredLink.cpp` 的 `attachSourceSites` — GFIR 链接时维护/合并
- `LowerStructured.cpp` 的 `ac.source_sites` 复制点 — GFIR→HWIR 时整体复制
- `FinalSourceMap.cpp` 与 `HardwareEmitVerilogFaults.cpp` 的读取点 — HWIR 读取

覆盖的站点是**特定语义操作**（module、instance/state placement、rule、control、
expect/observe、struct/enum），**不是全部 op，也不覆盖所有 StaticExpr**。
`AuthoredSite` 四个字段：

| 字段 | 对应信息 |
| --- | --- |
| `operation` | op 类型 |
| `occurrence`（site + expansion） | origin（AST 节点级溯源） |
| `location`（FileLineColRange → DenseI64Array） | MLIR Location |
| `anchor`（可选 StringAttr） | 实例/规则的 authored 锚点名 |

`authoredSiteSpan` 能把它还原成 `{path, line, column, end_line, end_column}` 字典
（即 `location` 字典）。

因此本方案是：**在三个阶段，把这个跨阶段保留的 `ac.source_sites` 旁路导出成
独立 debug 文件**；采集能力已存在，主要工作在「导出 + 挂载 + CLI 开关 +
产物清单登记」。

### 文件命名与映射（总览）

| 阶段 | debug 文件 | 映射规则 |
| --- | --- | --- |
| ACIR（编译） | `<stem>.acir.debug.json`，与 `<stem>.acir` 同目录 | 每个源一份，一一对应 |
| Structured GFIR（链接） | `<dir>/debug.json`（单文件） | 闭包内所有 SourceOwner 汇总为 1 个文件 |
| HWIR（emit） | 生成目录内 `<dir>/debug.json` | IR 变换后同步适配，产出最终清单 |

## 通用数据模型（三阶段共用）

### 统一 schema（唯一确定，无备选）

顶层对象必须包含六个字段：`keys`、`kind`、`stage`、`sources`、`records`、
`version`；GFIR 阶段还必须包含 `origin_positions`。`kind` 固定为
`"pycircuit-debug-info"`；`stage` 只允许 `"acir"`、
`"gfir"`、`"hwir"`；`sources` 和 `records` 都必须是数组；`keys` 是字段名图例
（见下）；`version` 是整数 `1`，标识当前代数（见"产物版本号"）。未知顶层字段必须
拒绝，`version` 缺失或不是 `1` 的文档必须拒绝：读者不得靠"出现了哪些键"去猜格式。每条 record 必须有 `source` 字段，其值按下述阶段规则为整数
索引或 `null`，**不做 "record 自带 owner"的备选方案**。

### 产物版本号（合同）

两种 provenance 产物都必须在顶层声明 `version`：

| 产物 | 顶层字段 | 当前值 |
| --- | --- | --- |
| `debug.json` | `version` | `2` |
| `*.source-map.json` | `version` | `1` |

`version` **必填**：缺失即为版本化之前的旧产物，当前 validator 一律拒绝。
新增字段、改变字段含义或改变缩写图例，都必须递增该值；消费者按 `version` 分支，
而不是按"存在哪些键"推断。`version` 与排序无关地固定在末尾输出，保证 canonical
字节可复现。

### 字段名缩写与 key 图例（合同）

record 的字段名在文档里重复出现几十次，是体积的主要来源：一个 54 op 的设计上，
仅字段名就占文档的 36%。因此**每条 record 的字段名一律使用缩写**，而完整名称由
顶层 `keys` 对象给出一次。`keys` 必须逐字等于下表，validator 拒绝任何改写：

| 线上 key | 文档名 | 线上 key | 文档名 |
| --- | --- | --- | --- |
| `an` | `anchor` | `id` | `authored_site_id` |
| `ao` | `acir_origins` | `k` | `record_kind` |
| `asr` | `authored_site_ref` | `ld` | `location_dict` |
| `i` | `operation_id` | `ml` | `mlir_location` |
| `oc` | `occurrence` | `op` | `operation` |
| `org` | `origin` | `s` | `source` |
| `tg` | `target` | | |

本文件其余部分按**文档名**描述字段；写入文件的 JSON 使用上表的线上 key。
`sources` 项（`package`/`path`）与 `location_dict`/`occurrence` 的**内部**键名
只在文档里出现少数几次，因此保留完整拼写，不缩写。

图例使单个文件保持自解释：只拿到 `debug.json` 的读者可以从 `keys` 还原每个缩写，
不需要外部文档或 IR 编码知识。

各阶段 `source` 字段的取值规则，分别在"ACIR 阶段 / GFIR 阶段 / HWIR 阶段"三节中规定。
共同的约束如下：

- `sources` 数组不可为空（GFIR/HWIR 闭包至少一个 SourceOwner；ACIR 恒为 1 项）。
- `sources` 中每项严格为 `{ "package": string, "path": relative POSIX .py path }`；
  必须已按 `(package,path)` 排序且不得重复。非 null 的 `source` 是该数组的下标。
- GFIR 的 `origin_positions` 是与 `sources` 等长的数组；每个元素是按
  `operation_id` 严格递增、不得重复的稀疏数组，每项严格为
  `{ "i": uint32, "ml": canonical FileLineColLoc/FileLineColRange string }`。
  它记录相应 Source ACIR operation identity 的 authored Python 位置，供显式 carry
  后的诊断回退使用；ACIR/HWIR 文档禁止该顶层字段。

### record 定义（合同，唯一）

三种 `record_kind`，字段如下（除标注可选外均为必填）：

1. **`operation`**（op 级）：
   - `operation_id`（uint32，阶段内唯一，见下）；
   - `source`（整数或 null；ACIR 按当前 unit owner 规则、GFIR 按 op 自身 owner
     属性规则、HWIR 按最终 owner 规则决定）；
   - `operation`（op 的 MLIR 名字，如 `"ac.source.state"`）；
   - `location_dict`（可选，结构化 JSON；仅 HWIR 阶段）：op 自身携带的
     `ac.location` 已验 span，即 authored Python 位置。它与 `mlir_location` 相互独立；
     没有该属性的 op 不输出字段；
   - `mlir_location`（可选，string 或 null）：仅 `UnknownLoc` 时字段缺失；
     `FileLineColLoc`/`FileLineColRange` 时为 string；其他 Location 时为 null；
     若该位置只是解析 artifact 得到的文件回退位置（文件名等于输入 artifact），按
     `UnknownLoc` 处理，**字段缺失**，以免把 artifact 坐标当成 debug 位置；
   - `occurrence`（可选，递归 JSON object；仅 HWIR 阶段，见下）；
   - `acir_origins`（GFIR 必填；HWIR 可选；ACIR 禁止）：排序、去重后的数组，每项严格为
     `{ "source": uint32, "operation_id": uint32 }`，引用相应 source unit 的 ACIR debug
     operation identity；linker 合成且没有直接 ACIR 来源的 op 输出空数组。HWIR 只在
     `link --from-gfir --carry-debug-identities` 显式请求、且 GFIR 目录登记了 debug
     sidecar 时携带，用于 operation 级回溯；缺失时字段省略，不得猜测；
   - `authored_site_ref`（可选，uint32；仅 GFIR/HWIR 阶段，引用同文件
     `authored_site.authored_site_id`；无显式 `ac.source_site`/`ac.control_site` 证据时
     字段缺失）。
2. **`static_expr`**（每个带来源的 StaticExpr 一条）：
   - `operation_id`（引用所属 op 的 `operation` record）；
   - `source`（整数）；
   - `target`（**完整寻址**，见下）；
   - `origin`（递归 JSON object）；
   - `location_dict`（结构化 JSON）。
3. **`authored_site`**（来自 `ac.source_sites` 的语义站点）：
   - `authored_site_id`（必填 uint32；ACIR/GFIR/HWIR 三个阶段均按该文件内去重、
     排序后的 authored-site 顺序从 0 连续递增）；
   - `source`（整数）；
   - `operation`（如 `"ac.rule"`）；
   - `origin`（递归 JSON object）；
   - `location_dict`（结构化 JSON）；
   - `anchor`（可选，string；仅当 `AuthoredSite.anchor` 存在时输出，否则字段缺失）。

### 字段与 record kind 的阶段约束（合同）

- ACIR 只允许 `operation`、`static_expr`、`authored_site`；
- GFIR 只允许 `operation`、`authored_site`；
- HWIR 只允许 `operation`、`authored_site`；
- `operation.acir_origins`：GFIR 必填、HWIR 可选、ACIR 禁止；数组按
  `(source,operation_id)` 严格递增，禁止重复；HWIR 缺省表示没有可用的 GFIR sidecar；
- `operation.occurrence` 仅 HWIR 阶段出现；
- `operation.location_dict` 仅 HWIR 阶段出现；
- `operation.authored_site_ref` 仅 GFIR/HWIR 阶段出现；
- `static_expr` record **仅 ACIR 阶段**出现。

validator 必须拒绝当前 `stage` 不允许的 `record_kind`，以及当前阶段或 kind 不允许的
字段；不得静默忽略未知 kind、未知字段或越阶段字段。

### `target`：StaticExpr 的完整寻址语法（合同）

`static_expr` 记录的 `target` 是结构化 path segment 数组。每个 segment 都是字段
闭合的 JSON object，只允许以下形状：

| `kind` | 其余唯一字段 | 定位 |
| --- | --- | --- |
| `attribute` | `name: string` | op 的命名 attribute |
| `property` | `name: string` | op 的命名 property |
| `field` | `name: string` | 当前 dictionary/type/复合值的命名字段 |
| `operand` | `index: uint32` | 第 N 个 operand 的类型 |
| `result` | `index: uint32` | 第 N 个 result 的类型 |
| `region` | `index: uint32` | 进入第 N 个 region |
| `block` | `index: uint32` | 进入当前 region 的第 N 个 block |
| `argument` | `index: uint32` | 当前 block 的第 N 个 argument |
| `element` | `index: uint32` | 当前 array/type/复合容器的第 N 个子元素 |

固定 `kind` 词表序为表中顺序。所有 `name` 必须非空；所有 `index` 必须非负且不超过
uint32。segment 不允许额外字段。block argument 必须使用完整路径
`region → block → argument`，不得省略 region/block 或引入默认 block。

因此下面是三个彼此独立的 `target` 示例：

```json
[{"kind":"attribute","name":"initial"},{"kind":"field","name":"width"}]
```

```json
[{"kind":"operand","index":0},{"kind":"field","name":"width"}]
```

```json
[{"kind":"region","index":1},{"kind":"block","index":0},{"kind":"argument","index":2}]
```

以上三个 target 依次表示：attribute `initial` 的 `width` 子字段；第 0 个 operand
类型的 `width` spec；第 1 个 region、第 0 个 block 的第 2 个 argument。

规范要求：`target` 的最后一层是「含 origin/location 的 StaticExpr 所在位置」；
前面的层依次是「从 op 根到该位置的容器路径」。`operation_id` 先定位 op，
`target` 再在 op 内定位，二者组合唯一定位一个 StaticExpr。

### operation identity（合同，无备选）

- **`operation_id` 是唯一采用的身份方案**（不用 `operation_path`、不用 symbol
  hierarchy）。它是 uint32，从 0 连续递增。
- **分配顺序（合同，保证可复现）**：按 **IR 的确定性前序遍历（pre-order walk）**
  顺序分配，即按 op 在「父模块 → 子 region → 子 block → 内部 op」中的**源码出现
  顺序**（MLIR 的 `walk()` 默认 order，`WalkOrder::PreOrder`）依次编号。
  同一 op 的多个 `static_expr` record 引用同一个 `operation_id`。
- `operation` record 拥有 `operation_id`；`static_expr` record 通过相同的
  `operation_id` 引用所属 op。
- `operation_id` 仅在**同一份 debug 文件内**有唯一性，跨文件无意义；
  跨阶段不保证一致。
- ACIR/GFIR/HWIR 中每个遍历到的 IR operation（包括根 module 和 `UnknownLoc` op）都必须
  生成恰好一条 `operation` record；不得按 location、SourceOwner 或 op 名过滤。
  无可登记 SourceOwner 的 op 按各阶段规则输出 `source: null`。
- validator 必须校验 `operation_id`：`operation` record 的 `operation_id`
  连续从 0 起、无重复；`static_expr` record 引用的 `operation_id` 必须在
  同文件存在对应 `operation` record。

### 字段值的序列化约定（唯一选择，无备选）

- **`location_dict` 用结构化 JSON**（`{"path","line","column","end_line","end_column"}`，
  坐标用 JSON number）。`path` 必须是非空 string；四个坐标必须是
  `1..4294967295` 范围内的整数，且 `(end_line,end_column)` 不早于
  `(line,column)`。`authored_site` 的值由 `authoredSiteSpan` 从解码后的 authored
  location 生成；`static_expr` 的值直接来自该 `StaticExprAttr` tree 内已验证的
  `location`（即 importer 的 `sourceSpan`），不得把两种来源互换或重新推断。
- **`mlir_location` 用规范化 MLIR 文本字符串**（`Location::print` 产出、
  `parseAttribute` round-trip 校验）。
- **location 各类表示的最终映射（唯一，无 `opaque_location` 备选字段）**：
  - `FileLineColLoc` → 直接采用 `Location::print` 的结果，例如
    `"mlir_location": "loc(\"file\":3:8)"`。
  - `FileLineColRange` → 直接采用 `Location::print` 的结果，例如同一行范围可打印为
    `"mlir_location": "loc(\"file\":3:8 to :15)"`；不得自行拼接位置语法。
  - `UnknownLoc` → **字段缺失**（`UnknownLoc` 语义即「无位置」，不输出该字段）。
  - `fused` / `callsite` / 其他**有 location 但无法还原为单一文件位置**的条件 →
    `"mlir_location": null`（有值但不可表示）。
  - **判定规则（消除歧义，唯一）**：
    - `op.getLoc()` 是 `UnknownLoc` → 字段缺失；
    - 是 `FileLineColLoc`/`FileLineColRange` → 输出规范化文本；
    - 是其他（fused、callsite、Opaque 等）→ `null`。
  - 字段缺失 = 无位置；`null` = 有位置但不可表示。二者语义不同，validator 须区分。
  - exporter 负责依据原始 IR 区分 Unknown/file/range/其他 location，并生成
    缺失/string/null。standalone JSON validator 无法观察原始 IR，只负责接受缺失或
    null，并对 string 执行 `parseAttribute` → `Location::print` 完全相等的 round-trip；
    string 解析结果必须是 `FileLineColLoc` 或 `FileLineColRange`。它不推断缺失/null
    是否忠实对应原始 location 分类。
- **FlatSymbolRefAttr** → JSON string（保留 `@` 前缀，如 `"@Top"`）。
- **`origin` / `occurrence`** 使用独立的封闭 `DebugOccurrence` grammar。它由 ACIR
  `Occurrence` 投影得到，但不是原 grammar 的直接 JSON 复刻：对象固定字段为 `site`、
  `expansion`；`site` 固定字段为 `definition`（FlatSymbolRefAttr 字符串）、
  `ast_path`（数组）；`ast_path` 项为 `{ "kind": "field", "name": string }` 或
  `{ "kind": "index", "value": uint64 }`。`expansion` 项只允许两种：
  `{ "kind": "call", "site": Site, "callee": FlatSymbolRefAttr string }`；
  `{ "kind": "iteration", "site": Site, "ordinal": canonical-u64-string }`。
  iteration frame 只允许 `kind`、`site`、`ordinal` 三个字段；debug schema 不包含
  `StaticValue`，exporter 不读取或序列化静态值，validator 遇到 `value` 或任何其他
  额外字段必须拒绝。`ordinal` 必须是覆盖完整 u64 的 canonical unsigned decimal
  string：`"0"` 或 `[1-9][0-9]*`，数值不超过 `18446744073709551615`；禁止符号和
  前导零。C++ validator 实现专用 `DebugOccurrence` 检查，可复用 Site/path/u64
  helpers，但不得直接调用要求 iteration `value` 的完整 ACIR `verifyOccurrence()`。

### 确定性排序与 canonical 输出（保证 byte-for-byte，合同）

为保证 byte-for-byte 可复现，排序规则必须完备、无歧义。**不同 `record_kind` 的
排序键不同**（不能把 `operation_id`/`target` 硬套到没有这些字段的 kind 上，
否则会制造伪重复）：

1. **顶层 `sources`**：ACIR 只有一个元素；GFIR/HWIR 必须逐项保持 `ac.source_units`
   的既有顺序。exporter 不重排该数组；validator 必须验证它已按 `(package, path)`
   两个字段的字典序（UTF-8 字节序）排序且没有重复。
2. **`records` 排序**：先按 `record_kind` 分组，组内按各 kind 自己的主键排序，
   组间按固定词表序 `operation` < `static_expr` < `authored_site` 拼接：
   - **`operation`**：按 `operation_id`（升序）。
   - **`static_expr`**：按 `(operation_id, target)` 升序（`operation_id` 数值序；
     `target` 逐 segment 比较，先按下文固定 `kind` 词表序，再按 `name` 的 UTF-8
     字节序或 `index` 的数值序比较）。
   - **`authored_site`**：按 `(source, operation, anchor_presence, anchor, location_dict, origin)` 升序；
     `anchor_presence` 缺失为 `0`、存在为 `1`（缺失与空字符串不相同）；`location_dict` 按其规范化 JSON 文本的
     UTF-8 字节序比较；`origin` 按其规范化 JSON 文本的 UTF-8 字节序比较。
     `location_dict` 与 `origin` 都只作为**稳定 tie-breaker**，不改变记录语义。
     exporter 必须在排序前按上述完整 tuple 去重；只有 tuple 的全部分量都相同才是
     重复，任一分量不同都必须保留。重复次数不承载任何诊断或定位语义。去重并完成
     此排序后，按最终数组顺序为每条记录分配从 0 连续递增的 `authored_site_id`；该
     派生 ID 不参与排序键。原始 `ac.source_sites` 中映射到同一完整 tuple 的多个行
     必须映射到同一个 `authored_site_id`。
3. **JSON 序列化格式**：对象 key 按 UTF-8 字典序排列；紧凑输出（无多余空白）；
   整数不打印成浮点。
4. **canonical encoder（完整规则，保证 byte-for-byte）**：
   - 输出 **UTF-8**，**非 ASCII 字符直接按 UTF-8 原样输出，不转义为 `\uXXXX`**；
   - 必须转义：`"`、`\` 以及控制字符 `< 0x20`。U+0008、U+0009、U+000A、
     U+000C、U+000D 分别且只能写成 `\b`、`\t`、`\n`、`\f`、`\r`；其余
     `< 0x20` 的控制字符分别且只能写成 `\u00XX`，十六进制字母**大写**；
   - `/` **不转义**；
   - 文件**末尾恰好一个换行符 `\n`**（LF），无尾随空格、无 BOM。
5. validator 必须重排并比对规范形式；同一 kind 内两条记录的主键相等都视为
   schema 错误（不允许重复）。尤其对于 `authored_site`，validator 必须拒绝输入中的
   重复记录，不得静默去重或归一化；去重是 exporter 在发布 canonical 文件前的责任。
   validator 还必须验证 `authored_site_id` 按 authored-site 的最终排序顺序恰为
   `0..N-1`，以及每个 `authored_site_ref` 都引用同文件中存在的 `authored_site` ID。
   当 operation record 的 `source` 非 null 时，目标记录的 `source` 必须与其相同；
   operation record 的 `source` 为 null 时表示该 op 自身没有明确 owner，不从引用目标
   反推 owner，仍允许引用具有明确 `source` 的 authored-site。

- **可选字段缺失 vs 显式 null**：字段缺失 = 不存在/未采集；显式 `null` = 存在但
  无法用目标格式表示。validator 区分二者。
- 禁止占位符；示例必须是可被 JSON 解析器接受的文案。

### 完整 JSON 示例

```json
{
  "keys": {"an":"anchor","ao":"acir_origins","asr":"authored_site_ref","i":"operation_id","id":"authored_site_id","k":"record_kind","ld":"location_dict","ml":"mlir_location","oc":"occurrence","op":"operation","org":"origin","s":"source","tg":"target"},
  "kind": "pycircuit-debug-info",
  "records": [
    {"i": 0, "k": "operation", "ml": "loc(\"a.py\":3:8)", "op": "ac.source.state", "s": 0},
    {
      "i": 0,
      "k": "static_expr",
      "ld": {"path": "a.py", "line": 3, "column": 8, "end_line": 3, "end_column": 15},
      "org": {"site": {"definition": "@Top", "ast_path": [{"kind": "index", "value": 1}]}, "expansion": []},
      "s": 0,
      "tg": [{"kind": "attribute", "name": "initial"}, {"kind": "field", "name": "width"}]
    },
    {
      "an": "update",
      "id": 0,
      "k": "authored_site",
      "ld": {"path": "a.py", "line": 9, "column": 5, "end_line": 9, "end_column": 20},
      "op": "ac.rule",
      "org": {"site": {"definition": "@Top", "ast_path": [{"kind": "index", "value": 2}]}, "expansion": []},
      "s": 0
    }
  ],
  "sources": [{"package": "pkg.a", "path": "a.py"}],
  "stage": "acir",
  "version": 2
}
```

> 示例仅覆盖 `FileLineColLoc` 有值的情况。`operation` record 的 `mlir_location`（线上
> key `ml`）还有两种合法形态未在上例展示：op 是 `UnknownLoc` 时该字段**整项缺失**；
> op 是 fused/callsite/其他不可表示 location 时该字段为 `null`。实现者不得因示例而
> 假设 `operation` record 总是携带 `mlir_location` 字符串。

> 示例按 canonical 规则展开以便阅读；实际文件是紧凑输出（无缩进、key 按 UTF-8 字节序），
> 顶层顺序为 `keys`、`kind`、`records`、`sources`、`stage`。

## ACIR 阶段（`pycircuit compile`）

### 输入与数据边界

#### 数据来源必须区分（重要）

- `operation` 和 `static_expr` 记录来自**对编译后 ACIR IR 的完整遍历**
  ——`ac.source_sites` 只由 `authoredSites` 填充，**不是 StaticExpr 的索引**，
  `encodeAuthoredSites` 完成不代表 StaticExpr 已被它覆盖。
- `authored_site` 记录才来自 side table（`ac.source_sites`）。
- 因此 ACIR exporter 不能只依赖 `ac.source_sites`，仍需遍历 ACIR IR。

#### StaticExpr 的完整遍历范围（不只属性树）

StaticExpr 不只存在于 operation attributes/properties，还嵌在**类型**里。但要区分
两种宽度形态（见 `ACIRPacketTypes.cpp` 的 `BitsType` 宽度构造）：

- **字面量宽度**（如 `bits[8]` 的 `8`）：importer 直接构造 `MathIntAttr`
  （`PythonImportAggregates.inc` 的 `Importer::bits(uint64_t, ...)`），**不生成
  StaticExprAttr、不带 origin/location**，因此不会产出 `static_expr` record。
- **复合宽度**（array 总宽、slice 结果宽、concat 等，见 `PythonImportAggregates.inc`
  里的 `total`/`difference` 表达式）：用 `StaticExprAttr` 构造，带 origin/location，
  才会产出 `static_expr` record。

`BitsType` 的 `getWidthSpec()` 返回 `Attribute`（`MathIntAttr` 或 `StaticExprAttr` 二选一，
见 `StateDeclarationContracts.cpp` 中对 `dyn_cast_or_null<StaticExprAttr>` 的检查）。collector
只在遇 `StaticExprAttr` 且带 origin/location 时才收集，因此遍历必须覆盖：

1. operation attributes 与 properties；
2. operand 类型与 result 类型；
3. block argument 类型；
4. 属性与类型的递归 sub-elements。

仅遍历 operation attributes 会漏掉类型里嵌为 `StaticExprAttr` 的复合宽度。

### 收集挂载点（必须在 strip 之前、且只能在 native 函数内部收集）

`compileStructuredPythonSourceUnit()` **内部**、`stripStructuredProvenance(*body)`
之后才返回 body。公开 native `source-unit`
工具拿到的是**已 strip 的结果**，外部 Python driver 在该点无法恢复那些
StaticExpr 内嵌来源属性。

所以：

- ❌ 「产出 `.acir` 后立即收集」——太晚，且外部拿不到未 strip 数据。
- ✅ 导出逻辑必须放进 `compileStructuredPythonSourceUnit` 内部、`strip` 之前的
  某个时点，随编译产物一起返回 debug 内容。

### source 规则

`static_expr` 和 `authored_site` 的 `source` 固定为 `0`。`operation.source` 允许为
`0` 或 `null`：只有 op 自身明确携带的 owner 属性等于当前 unit owner 时填 `0`；imported
declaration snapshot（owner 属于依赖 unit）以及没有自身 owner 的 op 均填 `null`。不得沿
父 op 链继承，也不得把依赖 owner 错记为当前 unit。

ACIR 阶段 owner 属性名按 op 类型区分：`ac.source.module`（`SourceModuleOp`）读自身的
`source_owner` 属性；其余源 op 不携带 owner，其 `source` 为 `null`。unit 级 owner 由
`ac.source_owner` 属性承载（`SourceUnitValidation.cpp` 的 `readStructuredInterface`），
但 exporter 不据此推断单个 op 的归属——只有 op 自身的 `source_owner` 才计入。

### records 收集内容

- ① 每个 op 的 `mlir_location`（operation record）；② 每个带来源的
  StaticExpr 的 origin + location 字典（static_expr record）+ `target`；
  ③ `ac.source_sites`（authored_site record，若有）。
- 前两者来自对 ACIR IR 的**完整遍历**（op 属性树 + 类型树，见"StaticExpr 的完整
  遍历范围"），后者来自 side table。

### 文件命名与登记

- 导出 `<stem>.acir.debug.json`，与 `<stem>.acir` 同目录；每个源一份，一一对应。
- `unit.json.files` 增加可选 `"debug": "<stem>.acir.debug.json"`，**不套用 role 体系**。

## GFIR 阶段（`pycircuit link --target gfir`）

### 输入与收集挂载点（ACIR identity + linker 显式转换映射 + 最终 package）

请求 `--emit-debug-info` 时，每个 link 输入必须同时提供并验证对应的 ACIR debug
sidecar。sidecar 的 `stage`、source owner、连续 identity 必须合法；已发布 ACIR body 中
每个经 strip 后仍存活的 op 必须携带唯一私有 identity，并在 sidecar 中指向 operation
name 相同的记录；body envelope 中记录的 sidecar SHA-256 必须匹配。已发布 MLIR 文本
重新解析后的 `getLoc()` 是 artifact 文件位置，不能用于复核原始 Python location；原始
location 由摘要绑定的 ACIR debug 权威保存。sidecar 可包含 strip 时被删除、因而没有
body/GFIR 后继的 op；
缺失、过期或错配时 link 失败且不得发布 GFIR。
普通 link 不读取也不依赖 ACIR debug。

linker 仅在实际生成了 `ac.debug_origins` 时执行转换前预检，不为完全没有 debug
identity 的普通输入额外遍历最终 GFIR。预检必须在任何会排序、合并或删除 origin 的
转换之前完成，并验证每个 owner 属于 `ac.source_units`、`operation_id` 可表示为
`uint32`、单个数组内无重复；请求 `--emit-debug-info`、因而已有逐项验证过的 ACIR
sidecar inventory 时，还必须验证每个 ID 小于对应 sidecar 的 operation count。

linker 在 ACIR→GFIR 转换过程中显式传播 `(SourceOwner, ACIR operation_id)`；不得在
link 完成后依据 location、symbol、operation name、AST path 或 authored-site inventory
反向猜测。一个 ACIR op 可成为多个 GFIR op 的来源，一个 GFIR op 也可记录多个已排序、
去重的 ACIR origins；没有直接 ACIR 来源的 linker 合成 op 明确输出空数组。
纯 helper 内联时，派生 GFIR op 的 origins 必须是 helper 定义内部源 op 与当前调用栈
全部 `func.call` origins 的并集；嵌套调用由内到外全部保留，随后按
`(SourceOwner, operation_id)` 排序、去重。同一 helper 在不同调用点展开时共享定义
origin，但分别携带各自的调用点 origin。该规则同样覆盖 helper 控制流展开产生的
select/get/create/map 等辅助 operation。剪枝将多个来源折叠到同一个存活 operation 时，
存活 operation 必须合并所有被删除 operation 的 origins，不能只保留首个来源。

`StructuredLink.cpp` 的 `buildPackage()` 在 `return success()` 前的实际顺序是：

1. `1619` `stripStructuredProvenance(*package_)` — 擦除 StaticExpr 内嵌来源；
2. `1620` `attachSourceSites(owners)` — attach **过滤 + 排序 + 去重后**的
   side table 到最终 package；
3. `1622` `verify(*package_)`。

因此 `linkStructuredUnits()` **成功返回**的 GFIR package **已经带有过滤、排序、
验证后的 `ac.source_sites`**。

- ✅ GFIR exporter 应在 `linkStructuredUnits()` 成功后，**直接读最终 package 的
  `ac.source_sites`**。
- ❌ 不能导出 linker 内部原始 `sourceSites_`：它含**未选中的 module**
  （`attachSourceSites` 里 `!selected_.contains(subject)` 才过滤），直接导出会
  **泄漏未进入设计闭包的记录**。
- 无需「前移」或「strip 前快照」。

GFIR 阶段的唯一例外：参数特化（`specializeRoot()`，`933`）内部还有一处更早的
`stripStructuredProvenance`，但那发生在 `attachSourceSites` 之前；只要 exporter
在 link 成功返回后读取，就必然拿到最终表，不受该中间 strip 影响。

### source 规则

`authored_site.source` 必须是非负且 `< sources.size()` 的整数。`operation.source`
允许为该范围内的整数或 `null`：exporter 只检查 op 自身的 `source_owner` 与
`ac.source_owner`。两者都没有时输出 `null`；只有一个时验证并匹配 `ac.source_units`；
两者同时存在且相等时使用该 owner；两者不同或 owner 不在 inventory 时 exporter
报错。不得沿父 op 链继承，也不得从 location、symbol、occurrence 或 `ac.source_sites`
推断。

### records 收集内容

- 输入：已验证的 ACIR debug identities、linker 记录的显式转换映射，以及
  `linkStructuredUnits()` 成功返回的**最终 GFIR package**；从 `ac.source_units`
  逐项复制 `sources`，从已过滤、排序、验证的 `ac.source_sites` 解码 authored sites，
  并对最终 package 做确定性前序遍历。
- 内容：① 每个 GFIR op 的 `operation` record（含当前 `mlir_location`、必填
  `acir_origins`，owner 只按 op 自身属性解析，有显式 site 引用时包含
  `authored_site_ref`）；② 多 SourceOwner 的最终 `authored_site` records；不输出
  `static_expr`，也不从已 strip 的 GFIR 重新推断 StaticExpr provenance。
- `origin_positions` 从已经验证的各 Source ACIR `operation` records 一次提取，并按
  `sources` 分组；只记录 owner 与本 source 一致且文件名精确匹配 source path 的 authored
  `FileLineColLoc`/`FileLineColRange`。它是 identity carry 的紧凑位置索引，不扫描 GFIR
  反推，也不把位置复制到每个派生 op。
- GFIR op 的 `mlir_location` 只有在文件名与 `ac.source_units` 中某个 source path
  精确匹配时才允许输出；重新解析临时 `*.body.acir` 得到的 artifact 坐标按无位置
  处理并省略字段，不得泄漏临时目录或把 artifact 行号冒充 Python 位置。
- `operation_id` 按最终 GFIR package 的确定性前序遍历从 0 连续分配；跨阶段或跨文件
  不保证一致。
- 最终 GFIR 遍历只负责枚举存活 op、分配 GFIR identity 并序列化 linker 已建立的
  provenance；不得用该遍历重新推断 ACIR 来源。
- GFIR 发布前仍从 IR 删除 `ac.debug_origins`，位置索引只存在于 sidecar；
  `--from-gfir --carry-debug-identities` 在验证 sidecar 与 GFIR package 对应后，同时恢复
  origins 和包级私有 `ac.debug_origin_positions`，GFIR→HWIR lowering 原样复制该包级表。

### 文件命名与登记

- 导出 `<dir>/debug.json`（单文件）；闭包内所有 SourceOwner 汇总为 1 个文件。
- `gfir.json` 增加可选 debug descriptor（path + sha256）；debug records 不进入 IR，
  但其 `ac.debug_sha256` 绑定摘要进入 GFIR artifact，因而受 design hash 保护；旁路文件
  仍受目录闭合校验和自身摘要校验。

## HWIR 阶段（`pycircuit emit`）

### 输入与收集挂载点（target 分支之前，target 无关）

输入：降级后仍存活的 `getLoc()`/`ac.origin`/`occurrence`，加上整体复制的
`ac.source_sites`（由 `LowerStructured.cpp` 的复制点保留）。默认的 `--from-gfir`
不携带任何私有 identity，因此 final 字节与"从未启用 debug"的产物一致。只有在
`--from-gfir --carry-debug-identities` 显式请求、且 GFIR 目录登记了 debug descriptor
时，才会校验该 sidecar、按 GFIR `operation_id`（前序，打印/解析保序）把 `acir_origins`
贴回解析后的 op，再交给 `--gfir-to-hwir` 传播；此时 final 有意携带私有
`ac.debug_origins` 供后续 emit 导出，它不参与任何语义或 lowering 决策，
`--verify-only` 照常接受。缺少 GFIR debug 信息时该开关报错，不得静默降级为"无来源"。
debug exporter 位于 target 分支之前
或作为 target 无关的共享步骤，确保相同 final HWIR 的 C++ 与 Verilog debug canonical
字节相同。该一致性只在两个 backend 都能发射的设计上可验证：Verilog 尚未实现
expect/observe 的 instrumentation（见"records 收集内容"末条），因此含观测的设计目前
只走 C++，其 debug 内容没有 Verilog 对照。

backend 在 HWIR op 上报告可归因的失败时，必须优先用显式 `ac.source_site`/
`ac.control_site` 从 `ac.source_sites` 解析 authored Python location；无显式引用时才使用
已验证的 `ac.location`，两者都不存在时才回退到内部 MLIR location。该诊断定位不依赖
emit 阶段是否请求输出 `debug.json`，不得向用户退化为 `<stdin>` 或临时 artifact 位置。

physical fault metadata 遵循同一规则：guarded 区域内创建的 control carrier（以及 guard
谓词本身）继承该 guard 的 `ac.control_site`，使 fault 的 `source` 指向 authored 站点；
没有 authored site 的合成 control 线必须把 `source` 记为 `null`，不得回退到 artifact
路径或模拟器输入名。

final artifact（`ac.stage = "final"`）必须携带 `ac.source_sites`。缺失时 HWIR exporter
报错，不得发布空 `authored_site` inventory —— 那会让"设计没有站点"与"站点表被丢弃"
无法区分。

### source 规则

- `operation` record 可能对应**合成的 op**（如 dff primitive、collection），这些 op
  **没有 SourceOwner**。因此 HWIR 的 `operation` record 允许 `source` 为 `null`
  （表示"无 SourceOwner 的合成 op"）；有来源的照常填整数。`authored_site` record
  始终来自 `ac.source_sites`，**必有整数 `source`**。
- HWIR operation 的 owner 只从该 op 自身读取，不沿父 op 链继承：`ac::ModuleOp`
  读取 `source_owner`，`StructOp`/`EnumOp` 读取 `ac.source_owner`，其他 op 的
  `source` 一律为 `null`。**只有这三类 op 参与 owner 解析**：其他 op 即使携带
  `source_owner`（例如 `ac.module.import` 指向 `pycircuit.__builtins__`）也输出
  `null`，且不参与 `ac.source_units` 清单校验——这是有意的收窄，不是遗漏。
  相关属性缺失时同样输出 `source: null`；属性存在时，其
  SourceOwner 必须与 `ac.source_units` 中一项完全相等，并以该项下标作为 `source`，
  否则 exporter 报错且不发布 debug 文件。同一 op 正常路径不会同时具有
  `source_owner` 与 `ac.source_owner`；作为异常输入防御，若两者同时存在且值不同，
  exporter 必须报错。
- `authored_site.source` 通过 owner 精确匹配 `ac.source_units` 得到下标：先从
  `ac.source_units` 建立 owner → index 映射，再用 `ac.source_sites` 相应记录的 owner
  查表。owner 不在清单中属于错误，exporter 不得发布 debug 文件。
- GFIR/HWIR 的 `sources` 以最终 package 的 `ac.source_units` 为**唯一权威清单**：
  exporter 必须逐项复制并保持原下标顺序，不得重新排序、重新去重，也不得扫描 op、
  location、symbol、occurrence 或 `ac.source_sites` 反推或补充 owner。若
  `ac.source_units` 缺失，或未通过合法性、唯一性及 `(package,path)` UTF-8 规范顺序
  校验，exporter 报错且不发布 debug 文件。

### records 收集内容

- **数据模型与统一 schema 一致**：HWIR debug 也走顶层 `sources` + `records`
  结构，使用两种 `record_kind`（HWIR 无 `static_expr`）：
  - `operation`：HWIR op 当前**实际存在**的来源字段，**丢失则不猜、不补**。
    - `acir_origins`（可选）：GFIR sidecar 提供、由 lowering 传播的 ACIR identity。
      它让 HWIR op 能直接 join 到 ACIR operation record（而不只是 authored site）；
      没有对应 GFIR 语句的合成 op 不携带该字段；
      当诊断无法从显式 authored reference、`ac.location`/`location` 或 reportable MLIR
      location 得到位置时，resolver 才使用该 identity 查询包级
      `ac.debug_origin_positions`。多个可解析 origins 按 `(source,operation_id)` 选择最小者
      作为稳定 primary；dangling origin 忽略，全部不可解析则仍为无位置。此回退只用于
      编译诊断，不改变 source map、生成的 `#line` 或运行时 fault metadata；
    - `location_dict`：op 自身携带的已验 span（authored Python 位置）。观测使用
      `ac.location`，check 使用其注册的 `location`；两者必须是 `verifySourceSpan`
      接受的五字段 span。这是 v1 中**每条可归因 HWIR op 都能拿到的源码位置**；
      没有这两个属性的 op 不输出字段；
    - `mlir_location`：op 的 `getLoc()`；缺失则字段缺失、不可表示则 `null`；
      若它只是解析 artifact 得到的文件回退位置（文件名等于输入 artifact），按
      "无位置"处理、字段缺失，避免导出 `<stdin>` 或 artifact 行号，也保证同一 final
      内容无论从 stdin 还是文件路径输入都产生相同字节；
    - `occurrence`：从 op 的 `ac.origin` 或 `occurrence` 属性取得，**作为独立可选
      字段 `occurrence` 输出**（递归 JSON object）。选择规则唯一固定为：仅有其中
      一个属性时输出该属性；两者都存在且值相等时输出该共同值；两者都存在但值不等
      时 exporter 报错，不发布 debug 文件；两者都不存在时字段缺失。合成值也如实
      输出，不猜测其是否"真源"；
    - `authored_site_ref`：仅当 op 上存在显式 `ac.source_site` 或 `ac.control_site` 时
      输出；两个属性互斥，同一 op 同时具有二者时 exporter 报错。两种属性都必须是
      `[owner-record, definition-group, authored-row]` 三元引用。exporter 先解析到原始
      `ac.source_sites` 行，再映射到该行经完整 tuple 去重、排序后获得的
      `authored_site_id`。operation kind 匹配规则固定为：`ac.source_expect` 的
      `ac.source_site` 仅可引用 `operation="ac.expect"`；`ac.source_observe` 的
      `ac.source_site` 仅可引用 `operation="ac.observe"`；`ac.control_site` 仅可引用
      `operation="ac.control"`，且只允许出现在 dialect verifier 接受的 control carrier
      op 上。其他 op/属性组合均非法。引用无效、operation kind 不匹配或无法映射时
      exporter 报错且不发布文件；两者均不存在时字段缺失。
      exporter 负责依据 IR 属性名与 carrier op 校验上述对应关系；JSON validator
      看不到原始属性名，只验证 `authored_site_ref` 存在、目标 ID 有效、operation
      record 的 `source` 非 null 时与目标记录的 `source` 相同，以及被引用记录的
      `operation` 属于 `ac.expect`、`ac.observe`、`ac.control` 之一；operation record
      的 `source` 为 null 时不从引用目标反推 owner。
    - **显式引用通道覆盖 observe、expect 与 control carrier**：lowering 把 GFIR
      effect 的 `source_site` 传播到 HWIR observe 与 assert check，不再要求
      `ac.observation_id.flattened_owner`；`flattened_owner` 只决定观测的注册位置,
      不是携带引用的前提。control site 由 lowering 附着到 guard/if 谓词的合法 HWIR
      carrier（`bits.compare`/`bits.unary`/`bits.binary`/`bits.select`）上；谓词是块
      参数时没有 carrier，该 guard 不带 control 引用。ACIR 的
      `verifySourceEffectSpan` 要求引用解析到同 kind 的 authored 行、该行的 span 与
      op 的 `ac.location` 完全相等，且属于 `ac.source_units` 中的 lexical owner，
      否则拒绝。因此 `authored_site_ref` 与 `location_dict` 对同一条观测/check 给出
      同一 authored 站点。
  - `authored_site`：直接从顶层 `ac.source_sites` 解码的源端 inventory
    （字段同 GFIR 阶段的 `authored_site`，含可选 `anchor`）。inventory 中暂时没有
    任何 operation 引用的行是合法的，不得据此裁剪。
- **不保证每个 HWIR op 都有 authored provenance**：
  - 通用 lowering 主要复制属性，但 instance 的
    `occurrence` 会**合成新值**（`LowerStructuredClocked.cpp` 的
    `occurrence("child", graphOperations.size())`）；
  - `getLoc()` 可能是 unknown / compound location，按上文映射为 `null` 或字段缺失。
- **v1 不做推测性反向映射**：`authored_site_ref` 只来自显式 `ac.source_site` 或
  `ac.control_site`；不依据 location/symbol/空 ast_path 猜测 HWIR↔ACIR 对应。
- `ac.source_sites` 是「源站点表」，不是「HWIR op → 源 op」的反向索引。
- **体积**：`debug.json` 随 op 数线性增长。字段名缩写前，一个 54 op 的 HWIR 设计上它是
  `generated.json` 的约 8 倍，其中 36% 是重复的字段名；缩写后同一文档从 14,482 B 降到
  10,402 B（−28%）。`authored_site` inventory 仍与 final artifact 里的 `ac.source_sites`
  重复，这是保持单文件自包含的既定代价。调优必须保持既有字段语义与离线可读性，
  **不得为了体积裁剪 operation record、不得让文档依赖外部 artifact，也不得改用需要解码
  步骤的压缩承载**；把 location 重新推断回 artifact 坐标同样禁止。

### 文件命名与登记

- 导出到生成目录的 `<dir>/debug.json`，作为唯一的 `role="debug"` 聚合文件；现有
  每 SourceOwner 的 `role="source-map"` 文件照常发布并保持原 schema。IR 变换后同步
  适配，产出最终清单。

## 跨阶段约束

### CLI 开关：`--emit-debug-info`

在 `compile`、`link`、`emit` 三个公开命令上统一使用布尔开关 `--emit-debug-info`：

- 由 Python driver（`python/pycircuit/cli.py`）解析，**显式传给 native helper**；
- **不用环境变量**（破坏可复现性，难进构建系统依赖），也**不让 C++ helper 自行读环境变量**；
- 不用 `--emit-debug`（易误解为调试日志）、不用 `--debug-info`（像带参数配置项）。

### CLI 开关语义（明确）

`--emit-debug-info` 是 compile / link / emit **各自独立启用**，**默认关闭**，
一次 pipeline 不跨阶段继承：

- 未开启时，**完全不生成 debug descriptor / 文件**（不存在空占位）。
  producer 不运行 exporter，debug 路径不得令原命令新增失败。
- `link --from-gfir` 只做重载降级，**不应凭空补 GFIR debug**（GFIR debug 只由
  `link --target gfir` 阶段产生）。若输入 `gfir.json` 已登记 debug descriptor，
  `--from-gfir` 必须在读取快照时验证 debug 文件存在、路径安全、sha256、schema 和
  canonical 字节，并将 sidecar 的 `sources`、确定性前序 operation ID/name、最终
  authored-site inventory 及每个 op 的 site 引用与 `design.gfir.mlir` 联合校验；验证
  成功后 final lowering 仍只消费 `design.gfir.mlir`，不得依赖
  debug 内容决定任何语义或 lowering 结果。旧 package 未登记 debug 时保持合法。

### link 各 target 组合的行为（必须定义）

`link` 有多个 target/输入组合，`--emit-debug-info` 的行为要明确：

| 组合 | 行为 |
| --- | --- |
| `link <units> --target gfir --emit-debug-info` | 产出 GFIR debug（合法） |
| `link <units> --target final --emit-debug-info` | **v1 选择：不接受，直接报错**。理由见下。 |
| `link --from-gfir <dir> --target final --emit-debug-info` | **v1 选择：不接受，直接报错**。 |

**理由**：`--target final` 当前发布为**单个 `.ac` 文件**，不能未经协议变更就在
旁边静默增加 sidecar。v1 明确：

- **HWIR debug 只由 `pycircuit emit` 产生**（emit 本就产出目录 bundle + receipt，
  可登记 `role="debug"`）。
- `link` 的 `--emit-debug-info` **只允许搭配 `--target gfir`**；其余组合直接拒绝
  （清晰报错，不静默忽略）。
- 若未来需要 `link --target final` 也发布 debug，须先把 final artifact 改为
  目录 bundle（带 manifest），或设计独立受管理的 debug 输出——列为第二阶段。

### 文件角色、验证职责与原子发布

「旁路产物」不等于「不登记的额外文件」；当前三种发布产物都是闭合文件集，
必须各自显式登记 debug 文件：

| 产物 | 现状约束 | 变更 |
| --- | --- | --- |
| ACIR `unit.json` | `files` 只允许 `{body, interface, depfile}`（`_source_unit_files.py`） | 增加可选 `"debug": "<stem>.acir.debug.json"`，**不套用 role 体系** |
| GFIR `gfir.json` | 目录严格限定 `design.gfir.mlir` + `gfir.json`（`_driver.py` 闭合校验） | 增加可选 debug descriptor（path + sha256）；debug records 保持旁路，GFIR package 仅保存 `ac.debug_sha256` 绑定摘要，并受目录闭合校验 + 自身摘要校验 |
| emit `generated.json` | `files[].role` 是闭合集合（`_generated_bundle.py` 的 `_GENERATED_ROLES`） | 保留现有 `role="source-map"`，并增加 `role="debug"`；HWIR debug 聚合文件不属于任何 source_group |

- debug 内容**不决定** ACIR/GFIR/HWIR 的硬件语义、验证结论或 lowering 结果；但当
  用户显式开启 `--emit-debug-info` 时，debug 是本次命令要求的正式产物。任何收集、
  序列化、schema/canonical 验证、写入、登记或摘要失败都必须使整个命令失败，不得
  静默省略、降级为 warning 或发布空占位。
- debug 与主体文件及 receipt/manifest 必须在同一个现有 publication transaction 中
  原子发布。新 staging 的任一环节失败时不得修改已有产物、已有 receipt 或其字节；
  不得遗留半成品 debug。目标已存在且未指定 `--replace` 时继续按现有协议拒绝，不能
  直接向旧目录追加 debug；指定 `--replace` 时也只能在完整新 staging 验证通过后替换。
- C++ 共享实现是 debug 内容合同的唯一权威：统一负责构建数据、canonical 序列化与
  完整 schema validator。ACIR/GFIR/HWIR producer 必须复用该实现，不得各自定义 JSON
  规则。Python 不重复实现 occurrence、target、排序、ID 或引用语义，只负责路径安全、
  文件集闭合、descriptor/role、sha256、原子发布，并调用 native verify-only 入口验证
  debug 内容。
- emit 发布前由 Python 复核：debug 文档的 `stage` 必须为 `hwir`，其 `sources` 必须与
  receipt 的 `source_groups` owner 按 `(package,path)` UTF-8 字节序逐项相等。native
  `--verify-debug-info` 只看到文档本身，无法完成这项跨文件绑定。
- emit v1 继续发布现有的每 SourceOwner `role="source-map"` 文件；新的聚合
  `role="debug"` 与它们并存，不替代、不改写现有 source-map schema。每个 emit bundle
  在开启开关时必须且只能有一份 `role="debug"`，关闭时不得出现。该聚合文件不进入
  任一 `source_group`。同一 final HWIR 输入分别 emit C++ 与 Verilog 时，两边的
  `debug.json` canonical 字节必须完全相同，debug 生成不得依赖 backend target。

### GFIR manifest 的 hash/owner 语义（明确）

`gfir.json` 当前用 `design.gfir.mlir.sha256` 校验 IR 内容，并按闭合集合验证目录。
加入 debug 后需明确：

- debug 作为**独立可选 descriptor**（`{"path": "debug.json", "sha256": "..."}`）；
- debug records **不进入** `design.gfir.mlir`；开启 debug 时，package 仅增加
  `ac.debug_sha256` 字符串，用于把旁路文件的完整 canonical 字节绑定到该 GFIR。
  该摘要不参与硬件语义或 lowering，但作为 IR 文本的一部分自然受 design hash 保护；
- 即使只对裸 `design.gfir.mlir` 执行 `--verify-only`、没有 sidecar 可供内容比对，
  `ac.debug_sha256` 也必须是恰好 64 个小写十六进制字符；
- 但 debug 文件本身**仍受发布目录闭合校验**，且用自身 sha256 校验完整性；
- 旧 manifest（无 debug 字段）必须保持兼容（可选字段缺失 = 未开启 debug）。
- 否则「debug 不参与语义验证」和「manifest 登记」的边界不清。

### 编译时间控制

1. **默认关闭**，`--emit-debug-info` 显式开启。
2. **性能目标**：每阶段"一次 IR walk，递归访问其属性"（operation 与 StaticExpr
   记录可在同一次 walk 中边访问属性边产出）+ "side table（`ac.source_sites`）
   单次解码"。实际能否把 operation/StaticExpr 合并成单次 walk 取决于 MLIR walker
   设计（walker 默认只遍历 op，属性树需在回调里手动递归）；文档不承诺"更少的
   独立扫描次数"，只承诺"不重复扫描同一结构"。
3. 复用已存在的 `ac.source_sites` 与 op provenance，不重新计算。

### 第二阶段（后续，不在 v1）

若需要**逐 HWIR op 回溯到源 op**：为 authored site 分配稳定 ID，并要求各 lowering
显式传播 provenance。不能仅靠导出 pass 补出。
