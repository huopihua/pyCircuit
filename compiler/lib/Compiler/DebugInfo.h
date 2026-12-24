#ifndef ACIR_LIB_COMPILER_DEBUGINFO_H
#define ACIR_LIB_COMPILER_DEBUGINFO_H

#include "Dialect/ACIR/ACIRSourceContracts.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

namespace acir::ac {
class ProvenanceResolver;
}

namespace acir::compiler {

// One validated ACIR sidecar: its source owner and the exclusive upper bound of
// the operation identities it records. GFIR origins index into that range.
struct SourceACIRDebugIdentityRange {
  mlir::DictionaryAttr owner;
  uint64_t operationCount;
  // Sparse, operation-ID ordered authored positions decoded while the ACIR
  // sidecar is already being validated. Link uses these rows to publish one
  // compact GFIR carry table instead of copying a location onto every derived
  // operation.
  mlir::ArrayAttr operationPositions;
};

// Canonical private GFIR provenance order: source owner first, then the ACIR
// operation identity within that source. Inputs have passed origin preflight.
bool gfirDebugOriginLess(mlir::Attribute left, mlir::Attribute right);

// Validate private ACIR-to-GFIR identity arrays before linker transformations
// sort, merge or erase them.
mlir::LogicalResult verifyGFIRDebugOrigins(
    mlir::ModuleOp package,
    llvm::ArrayRef<SourceACIRDebugIdentityRange> acirIdentities = {});

// Collect the ACIR stage sidecar. Assigns `ac.debug_operation_id` to every
// operation in deterministic pre-order, serializes the collected document and,
// on success, stores its `ac.debug_sha256` on the unit. The unit is therefore
// modified: callers run this before provenance stripping and publish the result.
// A failure removes the assigned identities again so a rejected compile leaves
// no half-built debug state behind.
mlir::FailureOr<std::string>
collectSourceACIRDebug(mlir::ModuleOp unit, mlir::DictionaryAttr sourceOwner,
                       ac::detail::EmitError emitError);

// Collect the GFIR stage sidecar from a linked package. Requires one identity
// range per `ac.source_units` entry; every operation record carries its sorted,
// unique `acir_origins` instead of being inferred from the final package.
mlir::FailureOr<std::string>
collectGFIRDebug(mlir::ModuleOp package,
                 llvm::ArrayRef<SourceACIRDebugIdentityRange> acirIdentities,
                 ac::detail::EmitError emitError);

// Collect the HWIR stage sidecar. Target independent: C++ and Verilog emission
// of the same final design must produce identical canonical bytes.
mlir::FailureOr<std::string> collectHWIRDebug(mlir::ModuleOp package,
                                              ac::detail::EmitError emitError);
mlir::FailureOr<std::string>
collectHWIRDebug(mlir::ModuleOp package,
                 const ac::ProvenanceResolver &provenance,
                 ac::detail::EmitError emitError);

// Standalone canonical-schema check of a debug document. It cannot see the IR,
// so it validates shape, ordering, identifiers and byte-for-byte canonical form
// only; `expectedStage` pins the document to one stage when known.
mlir::LogicalResult validateDebugInfoText(llvm::StringRef text,
                                          mlir::MLIRContext &context,
                                          ac::detail::EmitError emitError,
                                          llvm::StringRef expectedStage = {});

// Bind a sidecar to the body it claims to describe: canonical schema, recorded
// digest, source owner, and every surviving operation's identity and order.
// Returns the number of operation records, which bounds GFIR `acir_origins`.
mlir::FailureOr<uint64_t>
validateSourceACIRDebugAgainstUnit(llvm::StringRef text, mlir::ModuleOp unit,
                                   mlir::DictionaryAttr sourceOwner,
                                   ac::detail::EmitError emitError,
                                   mlir::ArrayAttr *operationPositions = nullptr);

// Bind a canonical GFIR sidecar to the published package whose final pre-order
// operation inventory it describes. Provenance payloads remain sidecar-only;
// the package carries only their digest, plus the IR fields independently
// checked against the document.
mlir::LogicalResult
validateGFIRDebugAgainstPackage(llvm::StringRef text, mlir::ModuleOp package,
                                ac::detail::EmitError emitError);

} // namespace acir::compiler

#endif
