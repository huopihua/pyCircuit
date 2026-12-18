#include "DebugInfoDetail.h"

#include "pycircuit/Dialect/GFIR/GFIROps.h"

using namespace mlir;

namespace acir::compiler {

FailureOr<std::string>
collectGFIRDebug(ModuleOp package,
                 llvm::ArrayRef<SourceACIRDebugIdentityRange> acirIdentities,
                 ac::detail::EmitError emitError) {
  return detail::collectGFIRDebugWithMatcher(
      package, acirIdentities,
      [](Operation *operation, llvm::StringRef authoredOperation) {
        auto effect = dyn_cast<gfir::EffectOp>(operation);
        if (!effect)
          return false;
        return (effect.getKind() == "assert" &&
                authoredOperation == "ac.expect") ||
               (effect.getKind() != "assert" &&
                authoredOperation == "ac.observe");
      },
      emitError);
}

} // namespace acir::compiler
