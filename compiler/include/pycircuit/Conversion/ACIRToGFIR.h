#ifndef PYCIRCUIT_CONVERSION_ACIRTOGFIR_H
#define PYCIRCUIT_CONVERSION_ACIRTOGFIR_H

#include "llvm/ADT/DenseSet.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "pycircuit/Dialect/ACIR/SourceTransactionStateAnalysis.h"
#include "pycircuit/Analysis/CompilerPhaseMetrics.h"
#include <memory>

namespace mlir {
class Pass;
}

namespace acir::ac::detail {
class SourceCheckBudget;
}

namespace acir::detail {
using RoutingKey = std::pair<mlir::ArrayAttr, mlir::Value>;

struct Route {
  llvm::SmallVector<ac::InstanceOp> path;
  mlir::Value value;
  mlir::Type type, enableType;
};

struct QueueRoute {
  llvm::SmallVector<ac::InstanceOp> path;
  ac::InstanceOp allocation;
  bool push = false;
  mlir::Type payloadType, predicateType;
};
struct QueuePopSummaryRoute {
  llvm::SmallVector<ac::InstanceOp> path;
  ac::InstanceOp allocation;
  mlir::Type predicateType;
};
using QueueRoutingKey = std::pair<RoutingKey, unsigned>;

struct MemoryPinRoute {
  llvm::SmallVector<ac::InstanceOp> path;
  ac::InstanceOp allocation;
  unsigned operand = 0;
  mlir::Type type, predicateType;
};

struct AsyncMemoryReadChannel {
  uint64_t transaction = 0, access = 0;
  llvm::SmallVector<ac::InstanceOp> path;
  ac::InstanceOp allocation;
  mlir::Type payloadType;
  mlir::Type addressType, predicateType;
};

struct AsyncMemoryReadRoute {
  uint64_t channel = 0;
  llvm::SmallVector<ac::InstanceOp> path;
  mlir::Type payloadType;
  mlir::Type addressType, predicateType;
};

struct DefinitionRouting {
  ac::ModuleOp module;
  llvm::SmallVector<Route> upward, downward;
  llvm::DenseMap<RoutingKey, unsigned> upwardIndex, downwardIndex;
  llvm::SmallVector<unsigned> transactionIndices, stateIndices, queueIndices;
  llvm::SmallVector<QueueRoute, 0> queueIncoming;
  llvm::DenseMap<QueueRoutingKey, unsigned> queueIncomingIndex;
  llvm::SmallVector<QueuePopSummaryRoute, 0> queuePopSummaries;
  llvm::DenseMap<RoutingKey, unsigned> queuePopSummaryIndex;
  llvm::SmallVector<MemoryPinRoute, 0> memoryIncoming;
  llvm::DenseMap<QueueRoutingKey, unsigned> memoryIncomingIndex;
  llvm::SmallVector<AsyncMemoryReadRoute, 0> memoryReadOutputs;
  llvm::DenseMap<uint64_t, unsigned> memoryReadOutputIndex;
  unsigned sourceInputs = 0, sourceOutputs = 0;
  mlir::DictionaryAttr expectedWiring, expectedQueueWiring, expectedReturns;
};

struct TransactionCandidatePreparation {
  ac::OwnerVersionBinding binding;
  uint64_t dataResult, enableResult;
};

struct TransactionValueRequirement {
  mlir::Operation *site = nullptr;
  ac::InvocationFrameId frame = 0;
  ac::BoundValueId payload = 0;
  std::optional<ac::BoundValueId> rawPath;
  ac::TransactionPoint point;
  mlir::StringAttr kind;
  uint64_t operand = 0, control = 0;
  mlir::DictionaryAttr occurrence, location;
};
struct TransactionQueueResource {
  ac::QueueAccessId access = 0;
  uint64_t control = 0;
  ac::BoundValueId predicate = 0;
  mlir::StringAttr kind;
  llvm::SmallVector<uint64_t, 0> priorPops;
  std::optional<uint64_t> externalPop;
  std::optional<uint64_t> memoryAccess;
};
inline ac::TransactionPoint resourcePoint(const ac::TransactionStatePlan &plan,
    const TransactionQueueResource &resource) {
  return resource.memoryAccess ? plan.memoryAccesses[*resource.memoryAccess].point
                               : plan.queueAccesses[resource.access].point;
}
inline mlir::Operation *resourceOperation(const ac::TransactionStatePlan &plan,
    const TransactionQueueResource &resource) {
  return resource.memoryAccess ? plan.memoryAccesses[*resource.memoryAccess].operation
                               : plan.queueAccesses[resource.access].operation;
}
inline ac::InvocationFrameId resourceFrame(const ac::TransactionStatePlan &plan,
    const TransactionQueueResource &resource) {
  return resource.memoryAccess ? plan.memoryAccesses[*resource.memoryAccess].frame
                               : plan.queueAccesses[resource.access].frame;
}
inline mlir::DictionaryAttr resourceOccurrence(const ac::TransactionStatePlan &plan,
    const TransactionQueueResource &resource) {
  return resource.memoryAccess ? plan.memoryAccesses[*resource.memoryAccess].occurrence
                               : plan.queueAccesses[resource.access].occurrence;
}
inline mlir::DictionaryAttr resourceLocation(const ac::TransactionStatePlan &plan,
    const TransactionQueueResource &resource) {
  return resource.memoryAccess ? plan.memoryAccesses[*resource.memoryAccess].location
                               : plan.queueAccesses[resource.access].location;
}
struct TransactionMemoryProposal {
  uint64_t access = 0, rawResult = 0, pathResult = 0;
  std::optional<uint64_t> physicalReuse;
  std::optional<uint64_t> readChannel;
  uint64_t reachedControlEnd = 0;
  llvm::SmallVector<uint64_t, 0> excludedControls;
  llvm::SmallVector<uint64_t, 0> argumentResults;
};
struct TransactionQueueExternalPop {
  ac::QueueOwnerId owner = 0;
  uint64_t capture = 0;
};
struct TransactionQueueProposal {
  ac::QueueAccessId access = 0;
  uint64_t rawResult = 0, pathResult = 0;
  std::optional<uint64_t> dataResult, resource;
  bool unreachable = false;
  llvm::SmallVector<uint64_t, 0> excludedControls;
};
struct TransactionWriteDomain {
  ac::StateWriteId write = 0;
  uint64_t candidate = 0, result = 0;
  mlir::ArrayAttr selectors, prefix, suffix;
  ac::TableType table;
  std::optional<ac::BoundValueId> index;
  mlir::Type maskType;
};

struct TransactionPreparedControl {
  std::optional<ac::AdmissionControlId> source;
  std::optional<uint64_t> requirement;
  std::optional<uint64_t> resource;
};

struct TransactionPreparation {
  /// Immutable occurrence delta owned by the frozen routing facts. Source IR
  /// handles inside the plan remain borrowed, but the semantic plan object no
  /// longer depends on the lifetime of an analysis-manager instance.
  std::shared_ptr<const ac::TransactionStatePlan> plan;
  llvm::SmallVector<ac::BoundValueId> liveIns;
  llvm::SmallVector<TransactionCandidatePreparation> outputs;
  llvm::SmallVector<TransactionValueRequirement, 0> requirements;
  llvm::SmallVector<TransactionPreparedControl, 0> controls;
  llvm::SmallVector<TransactionQueueResource, 0> resources;
  llvm::SmallVector<TransactionQueueExternalPop, 0> externalPops;
  llvm::SmallVector<TransactionQueueProposal, 0> queueProposals;
  llvm::SmallVector<TransactionMemoryProposal, 0> memoryProposals;
  /// Definition-routed async read values captured by the isolated Rule body,
  /// in first source-use order. Entries are global read-channel ordinals.
  llvm::SmallVector<uint64_t, 0> memoryReadCaptures;
  llvm::SmallVector<TransactionWriteDomain, 0> writeDomains;
  llvm::SmallVector<uint64_t, 0> sourceControls;
  uint64_t clockCapture = 0, resetCapture = 0, fireResult = 0;
  uint64_t checkBase = 0, totalResults = 0;
  llvm::SmallVector<uint64_t, 0> observationPathResults;
  mlir::DictionaryAttr expectedAdmission;
  mlir::ArrayAttr expectedRequiredChecks;
};

/// Definition-owned facts needed to replay original-source state accesses.
/// Names and operation handles describe immutable source structure only; they
/// carry no occurrence binding, value fact, or proof verdict.
struct SourceProofModuleFacts {
  ac::ModuleOp module;
  llvm::DenseMap<mlir::StringAttr, mlir::Operation *> stateDeclarations;
};

/// Frozen source facts shared by every occurrence proof. Callable entries keep
/// the definition-relative operation inventory and branch-effect summary built
/// by transaction analysis. Module entries keep the state declaration index
/// built while routing already inventories each module body. Verification
/// independently authenticates these borrowed identities against the current
/// source IR before any occurrence consumes them.
struct FrozenSourceProofPlan {
  std::shared_ptr<
      const llvm::SmallVector<ac::TransactionDefinitionPlan, 0>>
      definitions;
  llvm::SmallVector<SourceProofModuleFacts, 0> modules;
  llvm::DenseMap<mlir::Operation *, unsigned> moduleIndex;
};

/// Mutable storage used only while routing facts are being prepared. Published
/// consumers receive FrozenRoutingFacts instead of this builder representation.
/// Borrowed source and analysis handles must outlive materialization and
/// verification of the detached candidate.
struct PreparedTransactionLowering {
  mlir::ModuleOp original;
  llvm::SmallVector<TransactionPreparation, 0> transactions;
  llvm::SmallVector<ac::SourceStateOp> states;
  llvm::SmallVector<ac::InstanceOp> queues;
  llvm::SmallVector<AsyncMemoryReadChannel, 0> memoryReadChannels;
  llvm::SmallVector<uint64_t> transactionSchedule;
  llvm::SmallVector<DefinitionRouting, 0> definitions;
  llvm::DenseMap<mlir::Operation *, unsigned> definitionIndex;
  FrozenSourceProofPlan sourceProof;
  bool valueAvailability = false;
};

/// Published, immutable routing facts shared by candidate generation and the
/// independent original-source proof. Sharing this storage grants no proof
/// authority: every candidate is still checked against the current source IR.
class FrozenRoutingFacts {
public:
  FrozenRoutingFacts() = default;
  explicit FrozenRoutingFacts(PreparedTransactionLowering &&facts)
      : storage(std::make_shared<const PreparedTransactionLowering>(
            std::move(facts))) {}

  explicit operator bool() const { return bool(storage); }
  const PreparedTransactionLowering *operator->() const {
    return storage.get();
  }
  const PreparedTransactionLowering &facts() const { return *storage; }
  const std::shared_ptr<const PreparedTransactionLowering> &sharedFacts() const {
    return storage;
  }

private:
  std::shared_ptr<const PreparedTransactionLowering> storage;
};

struct MaterializedVersion {
  mlir::Value data, rawIntent;
};
struct MaterializedBranchResult {
  mlir::Value value;
  llvm::SmallVector<mlir::Operation *, 0> generated;
};

struct MaterializedSelectedWrite {
  mlir::Value data, mask, rawPath;
  llvm::SmallVector<mlir::Operation *, 0> generated;
};

struct MaterializedAdmissionControl {
  mlir::Value raw, selectedPath, reached, accepted, bypass;
  ac::SourceExpectOp terminal;
};
struct MaterializedResourceDemand {
  mlir::Value demand, mayExecute;
  llvm::SmallVector<mlir::Value, 0> reached;
  llvm::SmallVector<mlir::Operation *, 0> generated;
};
struct MaterializedSelection {
  mlir::Value whenTrue, whenFalse;
};

struct MaterializedCommit {
  MaterializedBranchResult data;
  mlir::Value enable;
  llvm::SmallVector<mlir::Operation *, 0> enableGenerated;
  bool domainMerge = false;
};

struct MaterializedTransaction {
  ac::RuleOp rule;
  llvm::SmallVector<mlir::Value, 0> prefixes;
  llvm::SmallVector<MaterializedAdmissionControl, 0> controls;
  llvm::SmallVector<MaterializedSelection, 0> selections;
  llvm::SmallVector<mlir::Value, 0> boundValues;
  llvm::SmallVector<MaterializedVersion, 0> versions;
  llvm::SmallVector<MaterializedBranchResult, 0> branchResults, stateJoins,
      conditionalWrites;
  llvm::SmallVector<MaterializedCommit, 0> commits;
  llvm::SmallVector<mlir::IRMapping, 0> frames;
  llvm::SmallVector<ac::SourceExpectOp, 0> bodyChecks;
  llvm::SmallVector<ac::SourceObserveOp, 0> observations;
  llvm::SmallVector<ac::ValueRequireOp, 0> requirements;
  llvm::SmallVector<ac::BitsSelectOp, 0> resources;
  llvm::SmallVector<mlir::Value, 0> queuePaths;
  llvm::SmallVector<mlir::Value, 0> memoryPaths, memoryReadPrefixes;
  llvm::SmallVector<MaterializedSelectedWrite, 0> selectedWrites;
  MaterializedResourceDemand resourceDemand;
  llvm::SmallVector<std::pair<uint64_t, uint64_t>, 0> validityCaptures;
};

/// The mappings locate actual surviving candidate objects; they do not grant
/// semantic authority. The production verifier compares them to original IR.
struct MaterializedQueueMerge {
  ac::ModuleOp module;
  QueueRoutingKey key;
  llvm::SmallVector<MaterializedBranchResult, 0> data;
  llvm::SmallVector<mlir::Value, 0> enables;
};

struct MaterializedIncomingCommit {
  ac::ModuleOp module;
  RoutingKey key;
  MaterializedBranchResult data;
};

struct MaterializedMemoryPin {
  ac::ModuleOp module;
  QueueRoutingKey key;
  mlir::Value active, data, idle;
  llvm::SmallVector<MaterializedBranchResult, 0> selections;
};

struct MaterializedTransactionLowering {
  /// Identity of the frozen facts used to generate this candidate. This is not
  /// a cached proof verdict; verification still replays the current source.
  std::shared_ptr<const PreparedTransactionLowering> routingFacts;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  mlir::IRMapping packageMap;
  llvm::SmallVector<MaterializedTransaction, 0> transactions;
  llvm::SmallVector<MaterializedIncomingCommit, 0> incomingCommits;
  llvm::SmallVector<mlir::Operation *, 0> availabilityOperations;
  llvm::SmallVector<MaterializedQueueMerge, 0> queueMerges;
  llvm::SmallVector<mlir::Value, 0> queueDisabled;
  llvm::SmallVector<MaterializedMemoryPin, 0> memoryPins;
  llvm::SmallVector<ac::InstanceOp, 0> memoryReadInstances;
  llvm::SmallVector<MaterializedBranchResult, 0> memoryReadSelections;
  llvm::SmallVector<std::pair<mlir::Value, mlir::Value>, 0>
      memoryReadInputs;
};

mlir::FailureOr<FrozenRoutingFacts>
prepareTransactionLowering(mlir::ModuleOp original,
                           const ac::SourceTransactionStateAnalysis &analysis,
                           ac::detail::SourceCheckBudget &budget);
mlir::FailureOr<MaterializedTransactionLowering>
materializeTransactionLowering(const FrozenRoutingFacts &prepared,
                               ac::detail::SourceCheckBudget &budget);
mlir::LogicalResult verifyTransactionMaterialization(
    const FrozenRoutingFacts &prepared,
    const MaterializedTransactionLowering &candidate,
    ac::detail::SourceCheckBudget &budget,
    acir::metrics::CompilerPhaseMetrics *metrics = nullptr);
} // namespace acir::detail

namespace acir {
struct TransactionRoutingMetrics {
  acir::metrics::CompilerPhaseMetrics *routing = nullptr;
  acir::metrics::CompilerPhaseMetrics *proof = nullptr;
};
std::unique_ptr<mlir::Pass>
createRouteTransactionsPass(TransactionRoutingMetrics metrics = {});
void registerACIRToGFIRPasses();
} // namespace acir
#endif
