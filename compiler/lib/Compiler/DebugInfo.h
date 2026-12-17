#ifndef ACIR_LIB_COMPILER_DEBUGINFO_H
#define ACIR_LIB_COMPILER_DEBUGINFO_H

#include "Dialect/ACIR/ACIRSourceContracts.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"

#include <string>

namespace acir::compiler {

mlir::FailureOr<std::string>
collectSourceACIRDebug(mlir::ModuleOp unit, mlir::DictionaryAttr sourceOwner,
                       ac::detail::EmitError emitError);

mlir::FailureOr<std::string> collectGFIRDebug(mlir::ModuleOp package,
                                              ac::detail::EmitError emitError);

mlir::FailureOr<std::string> collectHWIRDebug(mlir::ModuleOp package,
                                              ac::detail::EmitError emitError);

mlir::LogicalResult validateDebugInfoText(llvm::StringRef text,
                                          mlir::MLIRContext &context,
                                          ac::detail::EmitError emitError,
                                          llvm::StringRef expectedStage = {});

mlir::LogicalResult validateSourceACIRDebugAgainstUnit(
    llvm::StringRef text, mlir::ModuleOp unit, mlir::DictionaryAttr sourceOwner,
    ac::detail::EmitError emitError);

} // namespace acir::compiler

#endif
