#include "Compiler/DebugInfo.h"
#include "Compiler/ArtifactDigest.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/Support/JSON.h"

#include "gtest/gtest.h"

namespace {
using namespace mlir;

DictionaryAttr owner(Builder &builder, StringRef path) {
  return builder.getDictionaryAttr(
      {builder.getNamedAttr("package", builder.getStringAttr("debug")),
       builder.getNamedAttr("path", builder.getStringAttr(path))});
}

DictionaryAttr origin(Builder &builder, DictionaryAttr source, uint64_t id) {
  return builder.getDictionaryAttr(
      {builder.getNamedAttr("operation_id", builder.getI64IntegerAttr(id)),
       builder.getNamedAttr("owner", source)});
}

DictionaryAttr occurrence(Builder &builder, StringRef definition = "Top") {
  auto site = builder.getDictionaryAttr(
      {builder.getNamedAttr("ast_path", builder.getArrayAttr({})),
       builder.getNamedAttr(
           "definition",
           FlatSymbolRefAttr::get(builder.getContext(), definition))});
  return builder.getDictionaryAttr(
      {builder.getNamedAttr("expansion", builder.getArrayAttr({})),
       builder.getNamedAttr("site", site)});
}

TEST(DebugInfo, GFIRCollectorRejectsDuplicateOrigins) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));

  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute("ac.debug_origins",
                     builder.getArrayAttr({origin(builder, source, 7),
                                           origin(builder, source, 3),
                                           origin(builder, source, 7)}));
  package.getBody()->push_back(Operation::create(state));

  acir::compiler::SourceACIRDebugIdentityRange identities[] = {{source, 8}};
  std::string diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(diagnostics);
    diagnostic.print(stream);
    diagnostics += '\n';
    return success();
  });
  auto debug = acir::compiler::collectGFIRDebug(
      package, identities, [&] { return package.emitError(); });
  EXPECT_TRUE(failed(debug));
  EXPECT_NE(diagnostics.find("repeats an ACIR origin"), std::string::npos)
      << diagnostics;
}

TEST(DebugInfo, GFIROriginMustExistInValidatedACIRDebug) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));

  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute("ac.debug_origins",
                     builder.getArrayAttr({origin(builder, source, 8)}));
  package.getBody()->push_back(Operation::create(state));

  acir::compiler::SourceACIRDebugIdentityRange identities[] = {{source, 8}};
  ScopedDiagnosticHandler quiet(&context,
                                [](Diagnostic &) { return success(); });
  auto debug = acir::compiler::collectGFIRDebug(
      package, identities, [&] { return package.emitError(); });
  EXPECT_TRUE(failed(debug));
}

TEST(DebugInfo, GFIRRejectsNonArrayOriginAttribute) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));

  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute("ac.debug_origins", builder.getStringAttr("invalid"));
  package.getBody()->push_back(Operation::create(state));

  acir::compiler::SourceACIRDebugIdentityRange identities[] = {{source, 1}};
  ScopedDiagnosticHandler quiet(&context,
                                [](Diagnostic &) { return success(); });
  auto debug = acir::compiler::collectGFIRDebug(
      package, identities, [&] { return package.emitError(); });
  EXPECT_TRUE(failed(debug));
}

TEST(DebugInfo, ACIRCollectorAssignsAndBindsIdentity) {
  MLIRContext context;
  Builder builder(&context);
  auto unit = ModuleOp::create(builder.getUnknownLoc());
  auto debug = acir::compiler::collectSourceACIRDebug(
      unit, owner(builder, "source.py"), [&] { return unit.emitError(); });
  ASSERT_TRUE(succeeded(debug));
  auto identity = unit->getAttrOfType<IntegerAttr>("ac.debug_operation_id");
  ASSERT_TRUE(identity);
  EXPECT_EQ(identity.getInt(), 0);
  auto digest = unit->getAttrOfType<StringAttr>("ac.debug_sha256");
  ASSERT_TRUE(digest);
  EXPECT_EQ(digest.getValue(), acir::compiler::artifactSha256(*debug));
  EXPECT_TRUE(StringRef(*debug).ends_with("\n"));
  EXPECT_FALSE(StringRef(*debug).ends_with("\n\n"));
  EXPECT_TRUE(succeeded(acir::compiler::validateDebugInfoText(
      *debug, context, [&] { return unit.emitError(); }, "acir")));
}

TEST(DebugInfo, HWIRCollectorSerializesCanonicalOccurrence) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));

  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute("ac.origin", occurrence(builder));
  package.getBody()->push_back(Operation::create(state));

  auto debug = acir::compiler::collectHWIRDebug(
      package, [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(debug));
  EXPECT_TRUE(succeeded(acir::compiler::validateDebugInfoText(
      *debug, context, [&] { return package.emitError(); }, "hwir")));
  auto parsed = llvm::json::parse(*debug);
  ASSERT_TRUE(parsed);
  auto *records = parsed->getAsObject()->getArray("records");
  ASSERT_EQ(records->size(), 2u);
  auto *operation = (*records)[1].getAsObject();
  ASSERT_TRUE(operation);
  EXPECT_TRUE(operation->getObject("occurrence"));
}

TEST(DebugInfo, HWIRCollectorRejectsConflictingOccurrences) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  package->setAttr("ac.source_units",
                   builder.getArrayAttr({owner(builder, "source.py")}));

  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute("ac.origin", occurrence(builder, "First"));
  state.addAttribute("occurrence", occurrence(builder, "Second"));
  package.getBody()->push_back(Operation::create(state));
  ScopedDiagnosticHandler quiet(&context,
                                [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
      package, [&] { return package.emitError(); })));
}

TEST(DebugInfo, ValidatorRejectsFloatingPointWithSpecificDiagnostic) {
  MLIRContext context;
  std::string diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(diagnostics);
    diagnostic.print(stream);
    diagnostics += '\n';
    return success();
  });
  StringRef text = R"({"kind":"pycircuit-debug-info","records":[],"sources":[{"package":"debug","path":"source.py"}],"stage":0.5}
)";
  EXPECT_TRUE(failed(acir::compiler::validateDebugInfoText(
      text, context, [&] { return emitError(UnknownLoc::get(&context)); })));
  EXPECT_NE(diagnostics.find("debug JSON numbers must be integers"),
            std::string::npos)
      << diagnostics;
}

TEST(DebugInfo, ValidatorRejectsAuthoredSiteReferenceAcrossSources) {
  MLIRContext context;
  std::string diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(diagnostics);
    diagnostic.print(stream);
    diagnostics += '\n';
    return success();
  });
  StringRef text = R"({"kind":"pycircuit-debug-info","records":[{"authored_site_ref":0,"operation":"test.operation","operation_id":0,"record_kind":"operation","source":0},{"authored_site_id":0,"location_dict":{"column":1,"end_column":1,"end_line":1,"line":1,"path":"b.py"},"operation":"ac.expect","origin":{"expansion":[],"site":{"ast_path":[],"definition":"@Top"}},"record_kind":"authored_site","source":1}],"sources":[{"package":"debug","path":"a.py"},{"package":"debug","path":"b.py"}],"stage":"hwir"}
)";
  EXPECT_TRUE(failed(acir::compiler::validateDebugInfoText(
      text, context, [&] { return emitError(UnknownLoc::get(&context)); })));
  EXPECT_NE(diagnostics.find("authored_site_ref crosses source ownership"),
            std::string::npos)
      << diagnostics;
}

} // namespace
