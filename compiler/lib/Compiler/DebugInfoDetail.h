#ifndef ACIR_LIB_COMPILER_DEBUGINFODETAIL_H
#define ACIR_LIB_COMPILER_DEBUGINFODETAIL_H

#include "DebugInfo.h"

#include "llvm/ADT/STLFunctionalExtras.h"

namespace acir::compiler::detail {

mlir::FailureOr<std::string> collectGFIRDebugWithMatcher(
    mlir::ModuleOp package,
    llvm::ArrayRef<SourceACIRDebugIdentityRange> acirIdentities,
    llvm::function_ref<bool(mlir::Operation *, llvm::StringRef)> siteMatches,
    ac::detail::EmitError emitError);

} // namespace acir::compiler::detail

#endif
