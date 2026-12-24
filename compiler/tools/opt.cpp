#include "Compiler/DebugInfo.h"
#include "Dialect/ACIR/SourceProvenance.h"

#include "pycircuit/Dialect/ACIR/ACIRDialect.h"
#include "pycircuit/Dialect/ACIR/HWIRPackageValidation.h"
#include "pycircuit/Dialect/ACIR/TransactionalContracts.h"
#include "pycircuit/Dialect/GFIR/GFIRDialect.h"
#include "pycircuit/Dialect/GFIR/StructuredProgram.h"
#include "pycircuit/Conversion/GFIRToHWIR.h"
#include "Compiler/SourceRuleWrites.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir;

namespace {

// Refine `link --from-gfir` keeps only the printed GFIR text, which no longer
// carries the private ACIR identities. Reattach them from the validated debug
// sidecar so the lowerer can propagate operation-level provenance into HWIR.
class AttachGFIRDebugOriginsPass
    : public PassWrapper<AttachGFIRDebugOriginsPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AttachGFIRDebugOriginsPass)

  Option<std::string> file{*this, "file",
                           llvm::cl::desc("Validated GFIR debug.json path")};

  AttachGFIRDebugOriginsPass() = default;
  AttachGFIRDebugOriginsPass(const AttachGFIRDebugOriginsPass &other)
      : PassWrapper(other) {
    file = other.file;
  }

  StringRef getArgument() const final { return "attach-gfir-debug-origins"; }
  StringRef getDescription() const final {
    return "Reattach ACIR identities from a GFIR debug document";
  }

  void runOnOperation() final {
    ModuleOp package = getOperation();
    auto fail = [&](Twine message) {
      package.emitError() << message;
      signalPassFailure();
    };
    if (file.empty())
      return fail("--attach-gfir-debug-origins requires a debug file");
    auto buffer = llvm::MemoryBuffer::getFile(file);
    if (!buffer)
      return fail("cannot read GFIR debug file '" + file + "'");
    if (failed(acir::compiler::validateDebugInfoText(
            (*buffer)->getBuffer(), *package.getContext(),
            [&] { return package.emitError(); }, "gfir")))
      return fail("GFIR debug file is invalid");

    auto parsed = llvm::json::parse((*buffer)->getBuffer());
    auto object = parsed ? parsed->getAsObject() : nullptr;
    auto sources = object ? object->getArray("sources") : nullptr;
    auto records = object ? object->getArray("records") : nullptr;
    if (!sources || sources->empty() || !records)
      return fail("GFIR debug file has no source or record inventory");

    Builder builder(package.getContext());
    SmallVector<DictionaryAttr> owners;
    for (const auto &raw : *sources) {
      auto row = raw.getAsObject();
      auto packageName = row ? row->getString("package") : std::nullopt;
      auto path = row ? row->getString("path") : std::nullopt;
      if (!packageName || !path)
        return fail("GFIR debug source entry is invalid");
      owners.push_back(builder.getDictionaryAttr(
          {builder.getNamedAttr("package", builder.getStringAttr(*packageName)),
           builder.getNamedAttr("path", builder.getStringAttr(*path))}));
    }
    auto originPositions = object->getArray("origin_positions");
    if (!originPositions || originPositions->size() != owners.size())
      return fail("GFIR debug origin positions do not match sources");
    SmallVector<Attribute> positionGroups;
    for (const auto &rawGroup : *originPositions) {
      auto group = rawGroup.getAsArray();
      if (!group)
        return fail("GFIR debug origin position group is invalid");
      SmallVector<Attribute> positions;
      for (const auto &rawPosition : *group) {
        auto position = rawPosition.getAsObject();
        auto operation = position ? position->getInteger("i") : std::nullopt;
        auto spelling = position ? position->getString("ml") : std::nullopt;
        auto location = spelling
                            ? dyn_cast_or_null<LocationAttr>(
                                  parseAttribute(*spelling, package.getContext()))
                            : LocationAttr();
        if (!operation || *operation < 0 || !location)
          return fail("GFIR debug origin position is invalid");
        positions.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("operation_id",
                                  builder.getI64IntegerAttr(*operation)),
             builder.getNamedAttr("location", location)}));
      }
      positionGroups.push_back(builder.getArrayAttr(positions));
    }
    package->setAttr(acir::ac::detail::debugOriginPositionsAttr,
                     builder.getArrayAttr(positionGroups));
    SmallVector<const llvm::json::Object *> operations;
    for (const auto &raw : *records) {
      auto record = raw.getAsObject();
      if (record && record->getString("k") == "operation")
        operations.push_back(record);
    }

    uint64_t index = 0;
    bool mismatched = false;
    package.walk<WalkOrder::PreOrder>([&](Operation *operation) {
      if (mismatched)
        return WalkResult::interrupt();
      if (index >= operations.size()) {
        package.emitError() << "GFIR debug operation inventory is shorter than "
                               "the package";
        mismatched = true;
        return WalkResult::interrupt();
      }
      const llvm::json::Object *record = operations[index];
      auto recorded = record->getInteger("i");
      if (!recorded || uint64_t(*recorded) != index) {
        package.emitError() << "GFIR debug operation identity is not the "
                               "package pre-order";
        mismatched = true;
        return WalkResult::interrupt();
      }
      ++index;
      auto origins = record->getArray("ao");
      if (!origins)
        return WalkResult::advance();
      SmallVector<Attribute> rows;
      for (const auto &rawOrigin : *origins) {
        auto origin = rawOrigin.getAsObject();
        auto source = origin ? origin->getInteger("s") : std::nullopt;
        auto operationID = origin ? origin->getInteger("i") : std::nullopt;
        if (!origin || !source || !operationID || *source < 0 ||
            size_t(*source) >= owners.size() || *operationID < 0) {
          operation->emitError()
              << "GFIR debug origin is not a valid ACIR identity";
          mismatched = true;
          return WalkResult::interrupt();
        }
        rows.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("operation_id",
                                  builder.getI64IntegerAttr(*operationID)),
             builder.getNamedAttr("owner", owners[size_t(*source)])}));
      }
      if (!rows.empty())
        operation->setAttr("ac.debug_origins", builder.getArrayAttr(rows));
      return WalkResult::advance();
    });
    if (mismatched) {
      signalPassFailure();
      return;
    }
    if (index != operations.size())
      fail("GFIR debug operation inventory is longer than the package");
  }
};

} // namespace

int main(int argc, char **argv) {
  mlir::DialectRegistry dialects;
  dialects.insert<acir::ac::ACIRDialect, acir::gfir::GFIRDialect,
                  mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::scf::SCFDialect>();
  acir::gfir::registerStructuredGFIRPasses();
  acir::registerHWIRValidationPasses();
  acir::registerGFIRToHWIRPasses();
  acir::compiler::detail::registerSourceCompilerPasses();
  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  mlir::PassRegistration<AttachGFIRDebugOriginsPass>();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "pycircuit IR optimizer\n", dialects));
}
