#ifndef PYCIRCUIT_CONVERSION_GFIRTOHWIR_LOWERSTRUCTUREDDEBUG_H
#define PYCIRCUIT_CONVERSION_GFIRTOHWIR_LOWERSTRUCTUREDDEBUG_H

#include "Dialect/ACIR/ACIRSourceContracts.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace acir::detail {

// The linker performs the stronger owner-inventory and operation-bound check.
// The standalone lowering pass still has to reject malformed private arrays
// before mergeDebugOrigins casts or sorts their entries.
inline mlir::LogicalResult verifyLoweringDebugOrigins(mlir::ModuleOp package) {
  mlir::WalkResult walked = package.walk([&](mlir::Operation *operation) {
    mlir::Attribute raw = operation->getAttr("ac.debug_origins");
    if (!raw)
      return mlir::WalkResult::advance();
    auto origins = mlir::dyn_cast<mlir::ArrayAttr>(raw);
    if (!origins) {
      operation->emitOpError("ac.debug_origins must be an array");
      return mlir::WalkResult::interrupt();
    }
    llvm::DenseSet<mlir::Attribute> seen;
    for (mlir::Attribute rawOrigin : origins) {
      auto origin = mlir::dyn_cast<mlir::DictionaryAttr>(rawOrigin);
      auto owner = origin
                       ? origin.getAs<mlir::DictionaryAttr>("owner")
                       : mlir::DictionaryAttr();
      auto operationID = origin
                             ? origin.getAs<mlir::IntegerAttr>("operation_id")
                             : mlir::IntegerAttr();
      auto error = [&] { return operation->emitOpError(); };
      if (!origin || origin.size() != 2 || !owner || !operationID ||
          failed(ac::detail::verifySourceOwner(owner, error)) ||
          failed(ac::detail::decodeU64(operationID, "debug operation ID",
                                       error)) ||
          !seen.insert(origin).second) {
        operation->emitOpError(
            "ac.debug_origins contains an invalid identity");
        return mlir::WalkResult::interrupt();
      }
    }
    return mlir::WalkResult::advance();
  });
  return walked.wasInterrupted() ? mlir::failure() : mlir::success();
}

// Debug identities are private, validated input. Lowering only has to preserve
// their canonical owner/operation order while combining several source ops
// into one HWIR op.
inline mlir::ArrayAttr mergeDebugOrigins(mlir::MLIRContext *context,
                                         mlir::Attribute left,
                                         mlir::Attribute right = {}) {
  llvm::SmallVector<mlir::Attribute> origins;
  auto append = [&](mlir::Attribute raw) {
    if (auto values = mlir::dyn_cast_if_present<mlir::ArrayAttr>(raw))
      llvm::append_range(origins, values);
  };
  append(left);
  append(right);
  if (origins.empty())
    return {};
  llvm::sort(origins, [](mlir::Attribute lhs, mlir::Attribute rhs) {
    auto leftOrigin = mlir::cast<mlir::DictionaryAttr>(lhs);
    auto rightOrigin = mlir::cast<mlir::DictionaryAttr>(rhs);
    int owner = ac::detail::compareClosedSourceStructure(
        leftOrigin.get("owner"), rightOrigin.get("owner"));
    if (owner)
      return owner < 0;
    return leftOrigin.getAs<mlir::IntegerAttr>("operation_id")
        .getValue()
        .ult(rightOrigin.getAs<mlir::IntegerAttr>("operation_id").getValue());
  });
  origins.erase(std::unique(origins.begin(), origins.end()), origins.end());
  return mlir::ArrayAttr::get(context, origins);
}

inline void addDebugOrigins(mlir::OperationState &state,
                            mlir::MLIRContext *context,
                            mlir::Attribute left,
                            mlir::Attribute right = {}) {
  if (auto origins = mergeDebugOrigins(context, left, right))
    state.addAttribute("ac.debug_origins", origins);
}

} // namespace acir::detail

#endif
