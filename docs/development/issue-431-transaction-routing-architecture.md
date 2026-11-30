# Issue #431：Transaction Planning、Routing 与后端架构

本文说明 Issue #431 的七个架构阶段和边界：

1. Transaction Planning；
2. Routing 与独立 Source Proof；
3. GFIR 最终验证与 Hardware Analysis；
4. Source Check、Queue/Memory Proof 与局部缓存；
5. 发布、链接与产物保护；
6. HardwareEmissionPlan 与 C++/Verilog 先计划后渲染；
7. 跨阶段预算计量与端到端验证。

改造不改变 Transaction、Queue、Memory 或后端执行语义。目标是减少重复扫描、重复索引和按调用次数复制的静态数据，同时保留完整的源码证明、最终硬件验证、资源证明和双后端回归保护。

## 一、Transaction Planning

### 1. 核心原则

静态结构按 definition 保存一次；每次实际调用或实例只保存动态差量。

```text
一份 definition 蓝图
    +
多份 occurrence 动态差量
```

definition 是 Transaction 或 Method 的源码定义。occurrence 是该定义在某个实例和调用路径中的一次实际出现。

### 2. 原有问题

#### 重复分析静态结构

同一个 Method 被多次调用时，编译器会重复：

- 发现 operation 和 block 顺序；
- 扫描 branch 子树；
- 查找 operation 的父 definition；
- 统计 read、write 和 call；
- 保存相同的 Method body 结构。

调用和实例越多，静态分析与计划内存增长越快。

#### lowering 缺少稳定的发布边界

旧的 lowering preparation 只借用 analysis 内部指针，并且 preparation 仍可修改。生成和验证之间没有不可变、生命周期独立的输入。

### 3. 建立 definition 级蓝图

每个 Transaction 或 Method 只建立一份 `TransactionDefinitionPlan`：

```cpp
struct TransactionDefinitionPlan {
  Operation *callable;
  ModuleOp lexicalModule;

  SmallVector<Operation *> operations;
  SmallVector<TransactionDefinitionBlockPlan> blocks;
  DenseMap<Block *, TransactionDefinitionBlockPlanId> blockIndex;

  TransactionDefinitionSemanticFacts semanticFacts;
};
```

蓝图记录：

- operation 的稳定顺序和编号；
- block 与 branch 结构；
- block 中 statement 的执行顺序；
- read、write、call 等静态数量；
- 哪些 branch 包含 effect，需要 selection。

block schedule 使用 operation 编号，而不是再复制 operation 指针：

```cpp
struct TransactionDefinitionBlockPlan {
  Block *block;
  SmallVector<TransactionDefinitionOperationId> statements;
};
```

因此同一个 operation 只保存在 definition inventory 中一次。

definition 蓝图不保存实例绑定、状态版本、动态 effect 或 proof verdict。

### 4. 构建 occurrence 动态差量

每次具体调用只记录相对 definition 蓝图发生变化的内容。

调用 frame 通过 ID 引用共享蓝图：

```cpp
struct InvocationFrame {
  TransactionDefinitionPlanId definitionPlan;
  optional<InvocationFrameId> parent;

  HardwareBindings bindings;
  SmallVector<TransactionValueBinding> guardArguments;
  SmallVector<TransactionValueBinding> bodyArguments;
  SmallVector<optional<StateOwnerId>> formalOwners;

  TransactionPoint entry;
  TransactionPoint exit;
};
```

Method 调用只保存调用差量：

```cpp
struct TransactionCallDelta {
  TransactionDefinitionPlanId calleeDefinitionPlan;
  InvocationFrameId caller;
  InvocationFrameId callee;

  SmallVector<BoundValueId> arguments;
  SmallVector<BoundValueId> captures;
  SmallVector<OwnerVersionBinding> entryVersions;
  SmallVector<OwnerVersionBinding> exitVersions;
  SmallVector<TransactionResultBinding> results;
};
```

动态差量主要包括：

- 目标模块实例；
- 实际参数和 capture；
- caller/callee 关系；
- 状态进入和退出版本；
- branch 条件与路径；
- 本次产生的 read、write、effect 和结果。

同一个 Method 被调用 32 次时，结构变为：

```text
1 × TransactionDefinitionPlan
32 × InvocationFrame / TransactionCallDelta
```

编译器仍会计算每次调用的动态语义，因为参数、实例和状态版本不同；但不再重复发现和保存相同的静态结构。

### 5. 发布冻结的 routing facts

Transaction Analysis 完成后，结果被封装为只读的 `FrozenRoutingFacts`：

```cpp
class FrozenRoutingFacts {
  shared_ptr<const PreparedTransactionLowering> storage;
};
```

occurrence 计划也由只读所有权保存：

```cpp
struct TransactionPreparation {
  shared_ptr<const TransactionStatePlan> plan;
  // lowering 所需的 controls、resources、proposals 和 outputs
};
```

发布流程为：

```text
Transaction Analysis
    ↓
TransactionDefinitionPlan + TransactionStatePlan
    ↓
prepareTransactionLowering()
    ↓
FrozenRoutingFacts
```

职责划分如下：

- Analysis 发现语义事实；
- `FrozenRoutingFacts` 稳定发布事实；
- Materializer 使用事实生成候选；
- Source Proof 独立验证候选。

### 6. 改造效果

- definition 静态结构只分析一次；
- occurrence 只保存实例、绑定、版本和 effect；
- block、branch 和 call 使用稳定 ID 定位；
- 减少重复扫描、父节点查找和索引构建；
- 降低计划内存占用；
- 为 Routing 建立不可变的阶段边界。

## 二、Routing 与独立 Source Proof

### 1. 核心原则

Routing 使用冻结事实生成候选 GFIR；Source Proof 从原始 Source ACIR 出发，独立验证候选。

```text
FrozenRoutingFacts
    ├─ Materializer → 候选 GFIR
    └─ Source Proof → 独立验证候选
```

生成成功不代表证明成功。

### 2. 原有问题

#### 生成和证明边界不清晰

生成阶段使用的数据仍可修改，候选也没有记录自己来自哪一份语义计划，容易出现 candidate 与 preparation 错配。

#### Proof 重复构建结构索引

Source Proof 会重复扫描 definition body、module state declaration 和 block operation，重新建立 Analysis 已经生成的索引。

#### 相同 payload 被重复遍历

纯组合 payload 的 clone 结构认证和 SSA availability 验证分别遍历同一个子树。

#### proof verdict 不能安全复用

一次验证成功只适用于当前源码、当前 occurrence 和当前候选。它不能用于其他实例、其他候选或源码修改后的下一次验证。

### 3. 使用冻结事实生成候选 GFIR

Routing 分为三个入口：

```cpp
prepareTransactionLowering();
materializeTransactionLowering();
verifyTransactionMaterialization();
```

Materializer 将 Source ACIR 中隐含的事务语义转换为显式硬件结构，包括：

- Transaction Rule；
- state candidate 和 commit；
- guard 与 admission control；
- branch selection 和 state join；
- Queue、Memory proposal 与 pin；
- value availability；
- expect 和 observation 的目标结构。

候选保存生成它的 frozen facts identity：

```cpp
struct MaterializedTransactionLowering {
  shared_ptr<const PreparedTransactionLowering> routingFacts;
  OwningOpRef<ModuleOp> module;
  IRMapping packageMap;
  // 生成的 transaction、commit、Queue 和 Memory 结构
};
```

验证开始时先检查 identity：

```cpp
if (candidate.routingFacts != frozen.sharedFacts())
  return failure();
```

这只能防止计划错配，不能证明候选正确。

### 4. 从原始 Source ACIR 独立证明候选

候选生成后，`OriginalSourceProof` 使用三类输入：

```text
原始 Source ACIR
FrozenRoutingFacts
候选 GFIR
```

主要验证：

- package、definition 和 occurrence 是否完整且顺序正确；
- Method 的参数、capture 和实例绑定是否正确；
- state read、write 和版本关系是否正确；
- guard、admission、branch selection 和 join 是否正确；
- Queue、Memory effect 与资源连接是否正确；
- expect、observe、commit 和输出映射是否正确；
- operation、属性、类型和 SSA 接线是否忠实于源码。

验证调用链为：

```cpp
verifyTransactionMaterialization(...) {
  verifyPreparedEffectInventory(...);
  OriginalSourceProof(...).run();
  verifyRoutedPackage(...);
}
```

### 5. Facts 可共享，Verdict 不共享

Facts 是证明所需的客观输入，可以共享，例如：

- definition operation inventory；
- block statement schedule；
- module state declaration index；
- branch 是否包含 effect；
- Transaction occurrence plan。

Verdict 是“当前候选是否正确”的证明结论，不能共享。

```text
Facts：拿什么来证明，可以共享
Verdict：这一次证明是否成立，必须重新计算
```

即使两个 occurrence 使用同一个 definition，它们的参数、实例、状态版本和生成结果仍可能不同，因此必须分别验证。

### 6. 复用 definition 级索引

Source Proof 直接消费 Transaction Planning 发布的冻结索引：

```cpp
const auto &definition =
    sourceProof.definitions[frame.definitionPlan];

const auto *schedule = definition.lookupBlock(&sourceBlock);

for (auto operationId : schedule->statements) {
  Operation *operation = definition.operation(operationId);
  // 对当前 occurrence 执行独立证明
}
```

Proof 不再重复发现 block 中有哪些 statement，也不再通过父节点查找它们所属的 definition。

冻结索引在使用前仍会与当前 Source ACIR 重新认证。共享的是结构索引，不是验证结论。

### 7. 合并 payload 的重复证明遍历

修改前：

```text
第一次遍历：验证 Source ACIR 与候选的 clone 结构
第二次遍历：验证当前 occurrence 的 SSA availability
```

修改后，`exactClone()` 在同一次递归中完成：

- opcode、属性和类型认证；
- operand SSA 映射认证；
- region 与 block 结构认证；
- operand availability 检查；
- result validity 更新。

```cpp
struct PayloadReplay {
  SourceReplayValues &values;
  LexicalInstanceId anchor;
  InvocationFrameId frame;
  TransactionPoint point;
  Operation *root;
};

exactClone(source, target, authenticated, locators,
           logicalBindings, &payloadReplay);
```

删除的是相同 payload 的第二次遍历，Source Proof 本身仍完整执行。

### 8. 补充 GFIR 自身验证

Source Proof 回答：候选是否忠实实现 Source ACIR。

`verifyRoutedPackage()` 回答：候选自身是否满足 routed GFIR 的合法性约束。

```text
与 Source ACIR 语义一致
    +
GFIR 自身合法
    =
允许进入后续阶段
```

### 9. 改造效果

- preparation、materialization 和 proof 的职责清晰；
- candidate 与 frozen facts identity 不会错配；
- definition 和 state declaration 索引不再重复构建；
- block replay 不再重复扫描 statement inventory；
- payload 结构认证与 SSA replay 合并为一次遍历；
- 每个候选仍执行独立 Source Proof；
- 性能优化没有削弱源码等价性验证。

## 三、GFIR 最终验证与 Hardware Analysis

### 1. 核心原则

Routing 产生的 GFIR 必须先通过自身验证，才能物理化为最终硬件。物理化后的候选还要通过对应关系证明和最终硬件验证。

```text
候选 GFIR
    ↓ verifyRoutedPackage()
已验证 GFIR
    ↓ GFIR → final hardware refinement
候选最终硬件
    ↓ HardwareStateProof
    ↓ verifyHardwarePackage()
已验证最终硬件
```

当前主线不引入独立的 `hwir.*` dialect。最终硬件仍使用公共 ACIR 硬件结构表达。

### 2. 原有问题

#### 同一个硬件包被多个消费者重复扫描

Package Verification、Value Availability、Source Check 和 Observer 等阶段都需要回答相似的结构问题，例如：

- package 中有哪些 operation；
- definition 中有哪些 operation；
- operation 属于哪个 definition；
- definition operation 的稳定顺序是什么。

如果每个消费者都执行自己的 `package.walk()`、`module.walk()` 或 `definition.walk()`，同一份不可变 IR 会被反复当作数据库扫描。

#### operation owner 被反复向父节点查找

operation 的 definition ownership 是稳定结构事实。旧方式在每个消费者中沿父节点重复查找，工作量会随 operation 数和消费者数共同增长。

#### GFIR 与最终硬件不能共用同一份结构清单

状态物理化会把 `gfir.state/update` 替换为 DFF/DFFE `ac.instance` 或 `ac.collection`，因此 GFIR 与最终硬件是两个不同的 IR 快照。旧快照的 operation handle 和索引不能直接用于新快照。

### 3. 建立 definition 级硬件语义清单

`HardwareAnalysis` 为每个硬件 definition 建立一份只读结构清单：

```cpp
struct HardwareDefinitionSemanticPlan {
  HardwareDefinitionPlanId id;
  ModuleOp definition;
  SmallVector<Operation *> operations;
};
```

同时保存 package 和 ownership 索引：

```cpp
SmallVector<Operation *> packageOperations;
SmallVector<HardwareDefinitionSemanticPlan> definitionPlans;
DenseMap<Operation *, HardwareDefinitionPlanId> definitionPlanIndex;
DenseMap<Operation *, HardwareDefinitionPlanId> definitionOperationIndex;
```

构建 `HardwareAnalysis` 时，一次 `package.walk()` 同时完成：

- package operation inventory；
- definition operation inventory；
- definition → plan ID 索引；
- operation → definition plan ID 索引。

该计划只保存结构事实，不保存 Value Availability、Source Check 或资源证明的 verdict。

### 4. 共享结构清单，独立执行验证

后续消费者直接读取同一份 inventory：

- Package Verification 使用 `getPackageOperations()`；
- Value Availability 使用 `lookupDefinitionPlan(module)`；
- Source Check Preflight 使用相同的 package 和 definition inventory；
- operation owner 使用 `lookupOperationPlan(operation)` 定位。

在发布和验证边界，`authenticateSemanticPlan()` 集中认证 operation 顺序和 definition ownership 是否仍与当前 package 一致。

```text
一次构建 walk
    ↓
共享结构清单
    ├─ Package Verification
    ├─ Value Availability
    └─ Source Check Preflight
    ↓
边界上的集中认证 walk
```

集中认证仍会扫描当前 package，但它替代的是各消费者自行发现和认证结构，而不是复用旧的证明结论。

### 5. definition 与 bindings 分层

definition 清单保存不随实例变化的静态结构；具体证明仍携带实际绑定。

```text
HardwareDefinitionSemanticPlan
    definition 静态结构

BoundDefinition
    definition + 实际 HardwareBindings
```

相同 definition 在不同参数、类型或实例路径下可能产生不同语义，因此共享 definition inventory 不等于共享 binding-dependent proof。

### 6. GFIR 物理化与对应关系证明

GFIR 到最终硬件的流程为：

1. `verifyRoutedPackage()` 验证输入 GFIR；
2. 将 `gfir.state/update` 物理化为 DFF/DFFE `ac.instance` 或 `ac.collection`；
3. `HardwareStateProof` 独立证明候选硬件与输入 GFIR 的状态语义对应；
4. `verifyHardwarePackage()` 验证最终硬件自身合法。

物理化改变了 operation 集合和 ownership，因此最终硬件会建立新的 `HardwareAnalysis`，不会沿用 GFIR 的旧索引。

### 7. 改造效果

- 每个 IR 快照集中建立 package 和 definition 结构清单；
- 多个消费者不再各自发现相同 operation inventory；
- operation ownership 通过稳定索引定位；
- 结构 facts 可以共享，各项 proof verdict 仍独立计算；
- GFIR 合法性、物理化对应关系和最终硬件合法性保持三个独立验证边界。

## 四、Source Check、Queue/Memory Proof 与局部缓存

### 1. 核心原则

Source Check 从已认证的硬件语义清单出发，建立当前 package 的检查计划。Queue/Memory proof 可以复用结构事实和表达式解析结果，但每个 occurrence、binding 和资源关系仍要独立证明。

```text
HardwareAnalysis
    ↓
definition catalog
    ↓
bound definitions
    ↓
compact dependencies
    ↓
Queue/Memory resource wiring
    ↓
transaction wiring
    ↓
occurrence summary / materialization
```

### 2. 建立 Source Check Plan

`HardwareSourceCheckPlan` 汇总最终硬件需要执行的 source check：

```cpp
struct HardwareSourceCheckPlan {
  HardwareResetSemantics resetSemantics;
  SmallVector<HardwareCheckBinding> bindings;
  SmallVector<HardwareCheckOwnerOccurrence> owners;
  SmallVector<HardwareResolvedSourceCheck> checks;
  SmallVector<HardwareCheckCommitEndpoint> commits;
  SmallVector<HardwareCheckSamplingBinding> samplingBindings;
  SmallVector<HardwareCheckSamplingOccurrence> samplingOccurrences;
};
```

计划区分 definition 级目录、实际 bindings、owner occurrence、sampling occurrence 和 commit endpoint，避免把 occurrence 语义复制回 definition 清单。

### 3. Queue proof 的复用边界

Queue wiring 按 `Module + HardwareBindings` 执行验证，主要证明：

- push、pop 和 peek 接线；
- child summary 与 private routing；
- transaction sampling 和 domain；
- 当前 definition/bindings 下的资源所有权。

只有一个 root 在相同 bindings 下完成完整 proof 后，结果才可在该次验证调用中复用。父 root 遍历过某个 child，不代表该 child 已作为独立 root 完成证明。

### 4. Memory proof 为什么昂贵

Memory proof 不只是检查一根线。它需要完成：

- proposal 到物理 Memory 的归属解析；
- 同一端口 proposal 的 conflict/disjointness proof；
- read coverage；
- pin reconstruction 和 selection chain；
- 未被选择路径的 idle fallback；
- Struct、Table 和 Enum 聚合值的叶子访问。

同一个 endpoint 可能在 conflict、coverage、pin 和 idle 阶段反复进行 normalization、类型绑定和常量解析，宽聚合值会进一步放大这些访问。

### 5. 按物理 Memory 冻结 proposal membership

批次 8 先把 proposal 按物理 Memory identity 分组：

```cpp
struct MemoryProposalGroup {
  size_t representative;
  SmallVector<size_t> ordinals;
};
```

identity 包含值、scope root、实例路径、bindings 和 resolved type。后续 conflict 与 pin proof 只消费本物理 Memory 的 proposal ordinals，不再各自重新发现 membership。

```text
全部 proposals
    ↓ physical Memory identity
MemoryProposalGroup
    ├─ conflict proof
    └─ pin proof
```

这里缓存的是“哪些 proposal 属于同一个物理 Memory”，不是“这些 proposal 一定无冲突”的结论。

### 6. 建立局部 MemoryExpressionFacts

同一次 `QueueWiringProof` 内保存表达式事实缓存：

```cpp
struct MemoryExpressionFacts {
  DenseMap<Value, SmallVector<NormalizedEntry>> normalized;
  DenseMap<Value, SmallVector<BitsEntry>> bits;
};
```

`NormalizedEntry` 实际匹配 value、scope root、实例路径和 bindings；`BitsEntry` 保存 resolved width 与可选常量。

缓存严格限制在单个 Queue proof 内：

- 不进入持久 `HardwareSourceCheckPlan`；
- 不跨 module 或 bindings；
- 不跨 package 或 IR mutation；
- 不保存 conflict、coverage、pin 或 idle verdict。

因此它减少的是重复表达式解析，不会把一个 occurrence 的验证结论错误复用于另一个 occurrence。

### 7. 精确计量 memoryIdle 与表达式访问

`memoryIdle()` 需要递归判断聚合 fallback 的每个叶子。批次 8 分别记录：

- idle 调用、work、aggregate node 和 leaf visit；
- normalization query、hit、miss、work 和 reused work；
- constant query 与 type-binding work；
- expression fact entries、bytes 和 reuse；
- closure、proposal collection、grant、read coverage、index、conflict 和 pin 各阶段 work。

这些指标只用于定位开销和验证优化是否真正减少工作，不参与语义 admission。

### 8. Facts 与 Verdict 的边界

可以复用的事实：

- expression normalization；
- resolved width 和常量；
- physical Memory proposal membership。

必须重新计算的结论：

- occurrence/domain proof；
- conflict/disjointness verdict；
- read coverage verdict；
- pin correspondence verdict；
- idle verdict。

```text
局部缓存：减少重复解析
独立 proof：保留当前绑定和候选的语义验证
```

### 9. 为什么暂不引入全局 expression DAG

局部缓存已经覆盖同一次 Memory proof 中最直接的重复 endpoint 访问，而且生命周期与证明作用域一致。只有计量继续显示大量相同 endpoint 重复解析，并且局部缓存不足以控制开销时，才考虑显式 expression DAG。

这样可以先解决 Issue #431 的实际热点，避免为所有硬件表达式引入更大的全局身份、失效和内存管理成本。

### 10. 改造效果

- Source Check 使用共享硬件语义清单建立检查计划；
- definition、bindings 和 occurrence 的职责保持分离；
- Memory proposal membership 只发现一次；
- normalization、类型和常量事实可在局部 proof 内复用；
- 资源证明 verdict 仍按当前 root、bindings 和候选独立计算；
- 细分指标可以判断预算开销是否真正减少，而不是转移到下一阶段。

## 五、发布、链接与产物保护

### 1. 核心原则

编译器先在私有候选上完成分析、lowering 和验证，成功后再一次性发布产物。发布保护是跨阶段的提交机制，不是 GFIR 后端中的新 IR 或 proof。

```text
稳定输入快照
    ↓
私有候选上完成编译与验证
    ↓
验证产物身份和完整性
    ↓
原子发布
```

### 2. 发布 Source Unit

每个 Python 源文件独立编译并发布一份 Source Unit：

```text
Python source
    ↓ capture + native source lowering
Source ACIR body
    + source interface
    + dependency file
    + unit receipt
```

body 保存完整定义，interface 保存其他 Source Unit 可以导入的声明。两者必须携带相同的 `SourceOwner`，并在发布前验证接口快照、export、import binding 和定义身份一致。

发布目录包含：

```text
<stem>.ac
<stem>.interface.ac
<stem>.d
unit.json
```

上游接口在命令级共享锁内读取为稳定快照。Native compiler 只消费私有 scratch 中的快照，不会在编译过程中重新打开可能被替换的 provider 文件。

### 3. 链接显式闭包

Link 只消费调用者显式提供的 Source Unit 集合，不重新捕获 Python，也不隐式搜索缺失 provider。

```text
Source Unit bodies + interfaces
    ↓
SourceHeaderRegistry
    ↓
body/interface authority verification
    ↓
definition/import resolution
    ↓
selected root + actual parameter bindings
    ↓
linked Source ACIR package
```

链接 admission 主要检查：

- body、interface 和 `SourceOwner` 是否匹配；
- 是否存在重复 owner 或冲突 definition；
- import snapshot 是否与 owning header 一致；
- provider、namespace、nominal type 和 helper snapshot 是否闭合；
- 每个 body 是否通过 native verification。

链接完成后，Transaction Planning、Routing、GFIR 验证和最终硬件 refinement 都先在内存中的 linked candidate 上运行。任一阶段失败，都不会产生可发布的最终设计。

### 4. 区分 Anchor 与 Final Artifact

Link 可以发布两个不同阶段的产物：

```text
Source Units
    ├─ target=anchor → 已验证 routed GFIR
    └─ target=final  → 已验证最终硬件

已验证 Anchor
    ↓ 重新认证 provenance 和 GFIR
GFIR → final hardware refinement
    ↓
Final Artifact
```

Anchor 用于隔离 Routing 与 GFIR 后端的成本，但不是跳过验证的缓存。从 Anchor 继续 refinement 时，仍要重新验证 artifact 身份、routed GFIR 合法性、状态物理化对应关系和最终硬件合法性。

同一份 Final Artifact 是 C++ 和 Verilog 的共同输入，两个后端不会分别重新执行 Python capture、Transaction Planning 或 Routing。

### 5. 原子发布与失败恢复

发布协议使用命令级锁、私有 stage、journal 和原子 rename：

```text
journal = preparing
    ↓
构建并验证 stage
    ↓
journal = prepared
    ↓
旧产物 → previous
    ↓
stage → destination
    ↓
重新验证 destination
    ↓
journal = committed
```

如果 native compilation、proof、final verification、写入或 rename 失败，协议只清理本次 stage，或者根据 journal 恢复 previous。半写入文件不会成为有效 Source Unit、Anchor、Final Artifact 或后端输出。

`replace=false` 不覆盖已有目标；`replace=true` 也只能替换由该协议管理并且 owner 验证一致的旧产物。

### 6. 对 Issue #431 的作用

发布和链接不是 Issue #431 的主要性能修复。它们提供的是可复现、可隔离和可回退的优化边界：

- 稳定 Source Unit 闭包固定 definition、call 和 instance 输入；
- Anchor 可以把 Routing 与 GFIR 后端分开计量；
- 单一 Final Artifact 避免两个后端重复执行前面的语义流水线；
- 原子发布保证预算超限或验证失败不会污染已有证据；
- owner 和 receipt 验证防止 fixture 或 provider 被意外替换。

它们不消除 definition 按 occurrence 重复展开、IR 全树扫描或 Memory expression 重复解析；这些开销由前四部分的语义计划和局部缓存解决。

### 7. 改造效果

- Python capture、Source Unit、Anchor、Final Artifact 和后端 bundle 形成清晰发布边界；
- Link 使用完整显式闭包，不从文件系统猜测依赖；
- 每个阶段先验证私有候选，再提交公开产物；
- C++ 与 Verilog 共享同一份已验证 Final Artifact；
- 失败和中断不会留下可被误认为成功结果的半成品。

## 六、HardwareEmissionPlan 与 C++/Verilog 先计划后渲染

### 1. 核心原则

后端先从已验证最终硬件建立冻结的公共发射事实，再执行 C++ 或 Verilog 的目标 lowering，最后只做确定性的输出拼接。

```text
已验证最终硬件
    ↓
HardwareEmissionPlan
    ├─ C++ target lowering → FinalCppSourceParts
    └─ Verilog target lowering → FinalVerilogSourceParts
                            ↓
                      最终 render
```

当前代码中，包级 `HardwareEmissionPlan` 由完成 `prepareNativeChecks()` 的 `HardwareEmitContext` 持有；definition 级事实保存在 `HardwareDefinitionEmissionPlan` 中。

### 2. 原有问题

如果后端直接把最终 IR 当作数据库，C++ 和 Verilog 会分别重复：

- 扫描 definition body 和 child instance；
- 发现 definition dependency 与 root reachability；
- 查找独立 Work 子树和 observation；
- 推导标准 RTL source 与 Table region lowering；
- 为相同 definition 的不同 occurrence 重复发现静态结构。

当结构发现、目标 lowering 和文本输出混在同一个递归过程中时，也难以判断开销来自计划、代码生成还是最终序列化。

### 3. 建立 definition 级发射计划

每个最终硬件 definition 建立一份公共计划：

```cpp
struct HardwareDefinitionEmissionPlan {
  HardwareDefinitionId id;
  ModuleOp definition;
  SmallVector<Operation *> operations;
  SmallVector<HardwareEmissionChild> children;
  SmallVector<HardwareDefinitionId> dependencies;
  SmallVector<Operation *> independentWorkSubtrees;
  SmallVector<Operation *> observations;
  DenseMap<Operation *, HardwareTableRegionEmissionPlan> tableRegions;
  bool reachableFromRoot;
};
```

计划从 `HardwareAnalysis` 已建立的 definition inventory 出发，补充：

- child occurrence、callee 和 `DefinitionId`；
- definition dependency；
- root reachability；
- independent Work schedule；
- observation inventory；
- Table map/match 的 procedural 或 generated lowering；
- C++/Verilog 名称和需要发布的标准 RTL source。

静态拓扑和依赖使用 `DefinitionId` 共享。child occurrence handle 仍保留给 binding-dependent lowering 和诊断，不被描述成纯诊断用途。

### 4. 冻结 package identity

发射计划建立后，`HardwareEmitContext` 记录当前 package 的 operation、block、属性、operand、result type、successor 和 location identity。

目标 lowering 开始前执行：

```cpp
context.verifyPreparedPackage();
```

它检查计划建立后 package 是否发生变化，但不会重建或复用 Source Check proof verdict。任何 IR mutation 都使已准备计划失效，必须重新建立计划和验证。

### 5. C++ 与 Verilog 共享公共事实

两个目标共同消费：

- definition inventory 与 dependency；
- root reachability；
- Source Check Plan；
- Work schedule；
- observation plan；
- source-owner inventory；
- resolved name、type、shape 和静态参数事实。

目标相关的表达仍各自生成：

```text
公共 HardwareEmissionPlan
    ├─ C++：field planes、gfsim lifecycle、C++ source groups
    └─ RTL：packed values、module wiring、SystemVerilog source groups
```

共享的是经过验证的硬件事实，不是把一个后端生成的文本转换成另一个后端文本。

公开的 C++ 和 Verilog emit 命令运行在独立进程中，会分别从同一份 Final Artifact 建立内存中的 prepared context；共享的是计划结构、事实来源和验证规则，不是跨进程保存同一个可变对象。组合式 native 回归可以准备一个 context 后依次消费两个目标入口，用来检查公共计划的一致性。

### 6. 先准备 Source Parts，再最终渲染

目标 lowering 分别产生：

```cpp
struct FinalCppSourceParts {
  string supportHeader;
  vector<FinalCppSourceGroup> sourceGroups;
  string systemHeader;
  string simulationMain;
  string portMap;
};

struct FinalVerilogSourceParts {
  vector<FinalVerilogSourceGroup> sourceGroups;
  vector<string> standardSources;
  string core;
  string runtimeGlue;
  string simulationTop;
  string portMap;
};
```

这些 Source Parts 已包含大量完整 source text。因此当前职责边界是：

```text
emit*SourceParts()
    = target lowering + 文本生成 + 发布清单准备

render*SourceParts()
    = 确定性的最终序列化或拼接
```

“先计划后渲染”并不表示存在新的结构化目标 IR；复杂 lowering 仍发生在 Source Parts 准备阶段。

### 7. 改造效果

- 在一次 prepared context 内，每个 definition 的静态发射结构只计划一次；
- C++ 与 Verilog 使用相同的已验证最终硬件事实；
- child inventory、dependency 和 root reachability 不再由每个消费者重新发现；
- package mutation 不会静默复用旧计划；
- 目标 lowering 与最终输出拼接的成本可以分别理解和计量；
- 两个后端保持不同物理表示，但共享 source ownership、端口布局、检查和提交语义。

## 七、跨阶段预算计量与端到端验证

### 1. 核心原则

性能指标只记录已经发生的工作，不参与 admission、lowering、proof 或 emitted semantics。优化必须同时满足预算下降和行为不变。

```text
语义流水线
    ├─ 产生已验证产物
    └─ 旁路记录 metrics

metrics 不能反向决定语义结果
```

### 2. 统一阶段指标

每个稳定阶段使用统一结构记录：

```cpp
struct CompilerPhaseMetrics {
  string name;
  uint64_t work;
  uint64_t slots;
  uint64_t occurrences;
  uint64_t definitions;
  uint64_t calls;
  uint64_t instances;
  uint64_t irWalks;
  uint64_t visitedNodes;
  uint64_t planEntries;
  uint64_t planBytes;
  double wallSeconds;
};
```

`pycircuit compile`、`link` 和 `emit` 通过 `--metrics-out` 记录：

- import；
- transaction planning；
- routing；
- independent source proof；
- final verification；
- emission planning；
- compile、link、C++ emit 和 Verilog emit 总耗时。

细分 `details` 继续记录 Source Check、Memory proof、expression cache、observation 和 Table lowering 等内部工作。失败调用也尽量保留部分报告，从而定位第一个超限阶段。

### 3. 固定 WSE 40 节点基线

Issue #431 使用锁定的 reproducer 固定：

- consumer repository 和 revision；
- materialized `timed_machine.py` digest；
- CPython 3.14.6；
- 40 nodes、2 early slots、56 seen slots；
- 64-byte beat、timed model、`O1`；
- build parallelism 1。

固定输入的目的不是让测试只适配一个 fixture，而是保证修改前后测量的是同一规模、同一源码和同一工具链身份。

### 4. 防止预算转移

只观察一个阶段下降是不够的。例如：

```text
Transaction Planning work 下降
    但 Routing 或 Proof work 等量上升
    → 不能认为总问题已解决
```

每次优化需要同时检查：

- compile/link/emit 总耗时；
- 各阶段 Work、Slots 和 Occurrences；
- IR walk 次数与 visited nodes；
- plan entries 和估算内存；
- Memory normalization hit/miss 与 reused work；
- C++/Verilog 输出和运行结果。

现有固定预算上限不会因为 reproducer 较大而提高。计量用于减少真实工作，不用于绕过或放宽 admission。

### 5. 小规模双后端回归

小规模回归验证完整公共路径：

```text
Python source
    ↓ compile
Source Units
    ↓ link
同一 Final Artifact
    ├─ C++ emit → build → native simulation
    └─ Verilog emit → elaborate → RTL simulation
```

基线要求现有 14 个发布结果都包含 C++ 与 Verilog 的 `generated.json`，并由验证 receipt 记录两个后端输入。小规模用例负责快速检查：

- 两个后端确实来自同一 Final Artifact；
- state、Queue/Memory、commit、reset 和 four-state 行为没有回归；
- 生成目录及已有输出在失败时保持不变。

一个后端通过不能替代另一个后端，也不能用仅生成文本代替编译和执行。

### 6. 大规模 WSE 端到端闭环

固定 WSE runner 执行真实 compile、link 和双目标 emission，并为每次 native 命令保存独立 metrics。可选 `--rtl-closure` 继续使用 Verilator 编译和执行大规模 RTL，receipt 记录 backend、编译时间、仿真时间、是否真正运行以及独立通过的场景数。

```text
锁定 WSE source
    ↓ compile + link
Final Artifact
    ├─ C++ bundle / gfsim execution
    └─ Verilog bundle
          ↓ Verilator compile
          ↓ RTL simulation
    ↓
metrics + execution receipt
```

Icarus 继续负责小规模 four-state 和 managed-memory 语义；大规模 WSE 使用 Verilator 解决工程规模上的 RTL compile/execute 闭环。不能通过缩小节点数、减少 slot、提高预算或只完成 emission 来报告 Issue #431 已解决。

### 7. 验收边界

端到端结果分别回答：

```text
metrics：真实工作是否下降并保持在固定预算内
verification：各阶段候选是否满足 IR 和来源契约
simulation：生成硬件是否保持预期行为
publication：失败是否保持旧产物不变
```

只有四类证据同时成立，才能说明优化没有把开销转移到下一阶段、删减验证，或改变 C++/Verilog 的可观察语义。

### 8. 改造效果

- 从 import 到 emission planning 都有一致的阶段指标；
- 固定 WSE 输入可以稳定比较修改前后成本；
- 小规模回归快速保护双后端语义；
- 大规模 RTL closure 验证真实后端编译和执行能力；
- 失败报告、metrics 和 publication evidence 相互独立；
- Issue #431 的完成标准从“某次编译成功”提升为“固定预算内通过完整验证与执行”。

## 八、完整架构关系

```text
Python Source
    ↓ capture + Source Unit publication
Source ACIR
    ↓ explicit closed-unit link
Linked Source ACIR
    ↓
Transaction Planning
    ├─ TransactionDefinitionPlan
    └─ TransactionStatePlan / occurrence delta
    ↓
FrozenRoutingFacts
    ├─ Materializer → 候选 GFIR
    └─ Independent Source Proof
    ↓
GFIR Package Verification
    ↓
HardwareAnalysis / HardwareDefinitionSemanticPlan
    ↓
GFIR → final hardware state refinement
    ↓
HardwareStateProof + final package verification
    ↓
HardwareSourceCheckPlan
    ├─ Queue/Memory proof
    └─ MemoryExpressionFacts
    ↓
Verified Final Artifact
    ↓ atomic publication
HardwareEmissionPlan
    ├─ C++ target lowering → FinalCppSourceParts
    └─ Verilog target lowering → FinalVerilogSourceParts
    ↓
deterministic rendering + generated bundle publication
    ↓
C++ build/simulation + RTL elaboration/simulation

全流程旁路记录：
import / transaction planning / routing / proof /
final verification / emission planning metrics
```

总体原则可以概括为：

> 静态结构按 definition 共享，动态语义按 occurrence 记录；每个稳定 IR 快照建立可索引的语义清单；生成与证明共享事实，但不共享证明结论；局部缓存只保存可重算事实，不保存验证 verdict；所有阶段先验证私有候选再发布，所有性能结论同时接受固定预算和双后端端到端行为约束。
