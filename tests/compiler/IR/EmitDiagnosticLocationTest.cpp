// The emit-time diagnostic location must never fall back to the artifact's own
// coordinates. A package parsed from `final.ac` gives every operation the
// coordinates of the IR text, which name the input file rather than the Python
// source the author wrote. Reporting them would point a backend rejection, or a
// generated `#line` directive, at a temporary `.acir`/`<stdin>`/`final.ac` path
// that does not exist where the design is built.

#include "Dialect/ACIR/ProvenanceResolver.h"
#include "Dialect/ACIR/SourceProvenance.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "pycircuit/Dialect/ACIR/ACIRDialect.h"

#include "gtest/gtest.h"

namespace {
using namespace mlir;

DictionaryAttr authoredSpan(Builder &builder) {
  return builder.getDictionaryAttr(
      {builder.getNamedAttr("path", builder.getStringAttr("source.py")),
       builder.getNamedAttr("line", builder.getI64IntegerAttr(7)),
       builder.getNamedAttr("column", builder.getI64IntegerAttr(3)),
       builder.getNamedAttr("end_line", builder.getI64IntegerAttr(7)),
       builder.getNamedAttr("end_column", builder.getI64IntegerAttr(12))});
}

ArrayAttr authoredSites(Builder &builder, DictionaryAttr source,
                        StringRef operation, bool anchor = false) {
  SmallVector<Attribute> row{builder.getStringAttr(operation),
                             builder.getArrayAttr({}),
                             builder.getDenseI64ArrayAttr({7, 3, 7, 12})};
  if (anchor)
    row.push_back(builder.getStringAttr("go"));
  auto group = builder.getArrayAttr(
      {FlatSymbolRefAttr::get(builder.getContext(), "Top"),
       builder.getArrayAttr({}),
       builder.getArrayAttr({builder.getArrayAttr(row)})});
  return builder.getArrayAttr({builder.getArrayAttr(
      {source, builder.getArrayAttr({group}), builder.getDictionaryAttr({})})});
}

Location diagnosticLocation(const acir::ac::ProvenanceResolver &resolver,
                            Operation *operation) {
  auto position = resolver.position(
      operation, acir::ac::ProvenancePositionPolicy::Display);
  return position.location
             ? Location(position.location)
             : Location(UnknownLoc::get(operation->getContext()));
}
} // namespace

TEST(EmitDiagnosticLocation, DropsArtifactFallbackLocation) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto artifact = FileLineColLoc::get(builder.getStringAttr("final.ac"), 1, 1);
  auto package = ModuleOp::create(artifact);
  auto source = builder.getDictionaryAttr(
      {builder.getNamedAttr("package", builder.getStringAttr("debug")),
       builder.getNamedAttr("path", builder.getStringAttr("source.py"))});
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  auto resolver = acir::ac::ProvenanceResolver::build(
      package, {acir::ac::ProvenanceStage::HWIR, {}},
      [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(resolver));

  OperationState state(
      FileLineColLoc::get(builder.getStringAttr("final.ac"), 7, 3),
      "test.operation");
  package.getBody()->push_back(Operation::create(state));
  Operation *operation = &package.getBody()->front();

  // No `ac.source_site` and no `ac.location`: only the artifact's coordinates
  // remain, so the operation reports no position at all.
  EXPECT_TRUE(isa<UnknownLoc>(diagnosticLocation(*resolver, operation)));

  // A verified authored span still wins over the artifact fallback.
  operation->setAttr("ac.location", authoredSpan(builder));
  auto location = diagnosticLocation(*resolver, operation);
  auto range = dyn_cast<FileLineColRange>(location);
  ASSERT_TRUE(range);
  EXPECT_EQ(range.getFilename().getValue(), "source.py");
  EXPECT_EQ(range.getStartLine(), 7u);
  EXPECT_EQ(range.getStartColumn(), 3u);
}

TEST(EmitDiagnosticLocation, UsesControlSiteAndRegisteredCheckSpan) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  context.loadDialect<acir::ac::ACIRDialect>();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = builder.getDictionaryAttr(
      {builder.getNamedAttr("package", builder.getStringAttr("debug")),
       builder.getNamedAttr("path", builder.getStringAttr("source.py"))});
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  package->setAttr(acir::ac::detail::sourceSitesAttr,
                   authoredSites(builder, source, "ac.control", true));
  auto resolver = acir::ac::ProvenanceResolver::build(
      package, {acir::ac::ProvenanceStage::HWIR, {}},
      [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(resolver));

  OperationState controlState(builder.getUnknownLoc(),
                              acir::ac::BitsUnaryOp::getOperationName());
  controlState.addAttribute("ac.control_site",
                            builder.getDenseI32ArrayAttr({0, 0, 0}));
  Operation *control = Operation::create(controlState);
  package.getBody()->push_back(control);
  auto controlLocation =
      dyn_cast<FileLineColRange>(diagnosticLocation(*resolver, control));
  ASSERT_TRUE(controlLocation);
  EXPECT_EQ(controlLocation.getFilename().getValue(), "source.py");
  EXPECT_EQ(controlLocation.getStartLine(), 7u);
  EXPECT_EQ(controlLocation.getStartColumn(), 3u);

  OperationState checkState(builder.getUnknownLoc(), "test.check");
  checkState.addAttribute("location", authoredSpan(builder));
  Operation *check = Operation::create(checkState);
  package.getBody()->push_back(check);
  auto checkLocation =
      dyn_cast<FileLineColRange>(diagnosticLocation(*resolver, check));
  ASSERT_TRUE(checkLocation);
  EXPECT_EQ(checkLocation.getFilename().getValue(), "source.py");
  EXPECT_EQ(checkLocation.getStartLine(), 7u);
  EXPECT_EQ(checkLocation.getStartColumn(), 3u);
}
