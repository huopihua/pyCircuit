#include "Compiler/DebugInfo.h"
#include "Compiler/ArtifactDigest.h"
#include "Dialect/ACIR/ProvenanceResolver.h"
#include "Dialect/ACIR/SourceProvenance.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "pycircuit/Dialect/ACIR/ACIRAttributes.h"
#include "pycircuit/Dialect/ACIR/ACIRDialect.h"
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

// Records abbreviate their repeated field names and the document carries this
// legend so it stays readable on its own. hand-written documents below only
// spell out the fields they exercise.
constexpr StringRef kKeyLegend =
    R"("keys":{"an":"anchor","ao":"acir_origins","asr":"authored_site_ref",)"
    R"("i":"operation_id","id":"authored_site_id","k":"record_kind",)"
    R"("ld":"location_dict","ml":"mlir_location","oc":"occurrence",)"
    R"("op":"operation","org":"origin","s":"source","tg":"target"})";

// `version` sorts after `stage`, so it stays the last top-level field.
std::string debugDocument(StringRef fields) {
  return "{" + kKeyLegend.str() + "," + fields.str() + ",\"version\":2}\n";
}

TEST(DebugInfo, GFIROriginsSortByOwnerBeforeOperationIdentity) {
  MLIRContext context;
  Builder builder(&context);
  auto first = origin(builder, owner(builder, "a.py"), 9);
  auto second = origin(builder, owner(builder, "b.py"), 1);
  SmallVector<Attribute> origins{second, first};
  llvm::sort(origins, acir::compiler::gfirDebugOriginLess);
  EXPECT_EQ(origins[0], first);
  EXPECT_EQ(origins[1], second);
}

TEST(DebugInfo, ProvenanceResolverIndexesSourcesSitesAndFallbacksOnce) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto artifact = FileLineColLoc::get(&context, "final.ac", 1, 1);
  auto package = ModuleOp::create(artifact);
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  package->setAttr("ac.source_sites",
                   authoredSites(builder, source, "ac.control", true));

  auto resolver = acir::ac::ProvenanceResolver::build(
      package, {acir::ac::ProvenanceStage::HWIR, {}},
      [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(resolver));
  ASSERT_EQ(resolver->getSources().size(), 1u);
  ASSERT_EQ(resolver->getSites().size(), 1u);
  EXPECT_EQ(resolver->getSites().front().source, 0u);
  EXPECT_EQ(resolver->getSites().front().reference,
            (std::array<int32_t, 3>{0, 0, 0}));
  // Control anchors are not identities: one reused predicate can have several
  // authored occurrences. They remain addressable through their exact table
  // reference instead of entering the unique declaration-anchor index.
  EXPECT_EQ(resolver->findAnchored(
                FlatSymbolRefAttr::get(&context, "Top"), "ac.control",
                builder.getStringAttr("go")),
            nullptr);

  OperationState state(artifact, "test.control");
  state.addAttribute("ac.control_site", builder.getDenseI32ArrayAttr({0, 0, 0}));
  Operation *operation = Operation::create(state);
  package.getBody()->push_back(operation);
  auto site = resolver->controlSite(operation, [&] { return operation->emitError(); });
  ASSERT_TRUE(succeeded(site));
  ASSERT_NE(*site, nullptr);
  auto authored = dyn_cast<FileLineColRange>((*site)->authored.location);
  ASSERT_TRUE(authored);
  EXPECT_EQ(authored.getFilename().getValue(), "source.py");
  EXPECT_EQ(authored.getStartLine(), 7u);
  EXPECT_EQ(authored.getStartColumn(), 3u);
  EXPECT_EQ(authored.getEndLine(), 7u);
  EXPECT_EQ(authored.getEndColumn(), 12u);
  auto position = resolver->position(
      operation, acir::ac::ProvenancePositionPolicy::Display);
  EXPECT_EQ(position.evidence,
            acir::ac::ProvenancePositionEvidence::AuthoredReference);
  EXPECT_EQ(position.source, 0u);

  OperationState syntheticState(artifact, "test.synthetic");
  Operation *synthetic = Operation::create(syntheticState);
  package.getBody()->push_back(synthetic);
  auto fallback = resolver->position(
      synthetic, acir::ac::ProvenancePositionPolicy::Display);
  EXPECT_EQ(fallback.evidence,
            acir::ac::ProvenancePositionEvidence::None);
  EXPECT_FALSE(fallback.location);
}

TEST(DebugInfo, ProvenanceResolverRejectsDanglingExplicitReference) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  package->setAttr("ac.source_sites",
                   authoredSites(builder, source, "ac.control", true));
  auto resolver = acir::ac::ProvenanceResolver::build(
      package, {acir::ac::ProvenanceStage::HWIR, {}},
      [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(resolver));

  OperationState state(builder.getUnknownLoc(), "test.control");
  state.addAttribute("ac.control_site", builder.getDenseI32ArrayAttr({0, 0, 9}));
  Operation *operation = Operation::create(state);
  package.getBody()->push_back(operation);
  EXPECT_TRUE(failed(resolver->controlSite(
      operation, [&] { return operation->emitError(); })));
}

TEST(DebugInfo, ProvenanceDisplayFallsBackPastInvalidReferences) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto artifact = FileLineColLoc::get(&context, "final.ac", 1, 1);
  auto package = ModuleOp::create(artifact);
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  package->setAttr("ac.source_sites",
                   authoredSites(builder, source, "ac.control", true));
  auto resolver = acir::ac::ProvenanceResolver::build(
      package, {acir::ac::ProvenanceStage::HWIR, {}},
      [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(resolver));

  OperationState state(FileLineColLoc::get(&context, "fallback.py", 9, 4),
                       "test.control");
  state.addAttribute("ac.control_site", builder.getDenseI32ArrayAttr({0, 0, 9}));
  state.addAttribute(
      "ac.location",
      builder.getDictionaryAttr(
          {builder.getNamedAttr("path", builder.getStringAttr("span.py")),
           builder.getNamedAttr("line", builder.getI64IntegerAttr(5)),
           builder.getNamedAttr("column", builder.getI64IntegerAttr(2)),
           builder.getNamedAttr("end_line", builder.getI64IntegerAttr(5)),
           builder.getNamedAttr("end_column", builder.getI64IntegerAttr(8))}));
  Operation *operation = Operation::create(state);
  package.getBody()->push_back(operation);
  auto position = resolver->position(
      operation, acir::ac::ProvenancePositionPolicy::RuntimeFault);
  ASSERT_EQ(position.evidence,
            acir::ac::ProvenancePositionEvidence::LocationDictionary);
  EXPECT_EQ(cast<FileLineColRange>(position.location).getFilename().getValue(),
            "span.py");

  operation->removeAttr("ac.location");
  position = resolver->position(
      operation, acir::ac::ProvenancePositionPolicy::Display);
  ASSERT_EQ(position.evidence,
            acir::ac::ProvenancePositionEvidence::MLIRLocation);
  EXPECT_EQ(cast<FileLineColLoc>(position.location).getFilename().getValue(),
            "fallback.py");
  EXPECT_FALSE(position.span);
}

TEST(DebugInfo, ProvenanceFallsBackToCarriedACIRIdentityPosition) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto artifact = FileLineColLoc::get(&context, "final.ac", 1, 1);
  auto package = ModuleOp::create(artifact);
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  auto authored = FileLineColRange::get(&context, "source.py", 11, 5, 11, 14);
  auto position = builder.getDictionaryAttr(
      {builder.getNamedAttr("operation_id", builder.getI64IntegerAttr(7)),
       builder.getNamedAttr("location", authored)});
  package->setAttr(acir::ac::detail::debugOriginPositionsAttr,
                   builder.getArrayAttr({builder.getArrayAttr({position})}));

  OperationState state(
      FileLineColLoc::get(&context, "final.ac", 9, 2), "ac.bits.binary");
  state.addAttribute("ac.debug_origins",
                     builder.getArrayAttr({origin(builder, source, 7)}));
  Operation *operation = Operation::create(state);
  package.getBody()->push_back(operation);

  auto resolver = acir::ac::ProvenanceResolver::build(
      package, {acir::ac::ProvenanceStage::HWIR, {}},
      [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(resolver));
  auto resolved = resolver->position(
      operation, acir::ac::ProvenancePositionPolicy::Diagnostic);
  EXPECT_EQ(resolved.evidence,
            acir::ac::ProvenancePositionEvidence::ACIRIdentity);
  auto range = dyn_cast<FileLineColRange>(resolved.location);
  ASSERT_TRUE(range);
  EXPECT_EQ(range.getFilename().getValue(), "source.py");
  EXPECT_EQ(range.getStartLine(), 11u);
  EXPECT_EQ(range.getStartColumn(), 5u);
  ASSERT_TRUE(resolved.span);
  EXPECT_EQ(resolved.source, 0u);

  operation->removeAttr("ac.debug_origins");
  resolved = resolver->position(
      operation, acir::ac::ProvenancePositionPolicy::Diagnostic);
  EXPECT_EQ(resolved.evidence, acir::ac::ProvenancePositionEvidence::None);
}

TEST(DebugInfo, ProvenanceGFIREffectKindSelectsAuthoredOperation) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  package->setAttr("ac.source_sites",
                   authoredSites(builder, source, "ac.observe"));
  auto resolver = acir::ac::ProvenanceResolver::build(
      package, {acir::ac::ProvenanceStage::GFIR, {}},
      [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(resolver));

  OperationState state(builder.getUnknownLoc(), "gfir.effect");
  state.addAttribute("kind", builder.getStringAttr("observe"));
  state.addAttribute("source_site", builder.getDenseI32ArrayAttr({0, 0, 0}));
  Operation *effect = Operation::create(state);
  package.getBody()->push_back(effect);
  auto position = resolver->position(
      effect, acir::ac::ProvenancePositionPolicy::Display);
  EXPECT_EQ(position.site, &resolver->getSites().front());
}

TEST(DebugInfo, GFIRCollectorAssignsContinuousIdentityDuringFinalWalk) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));

  OperationState parentState(builder.getUnknownLoc(), "test.parent");
  Region *region = parentState.addRegion();
  region->push_back(new Block());
  Operation *parent = Operation::create(parentState);
  package.getBody()->push_back(parent);

  OperationState childState(builder.getUnknownLoc(), "test.child");
  childState.addAttribute("ac.debug_origins",
                          builder.getArrayAttr({origin(builder, source, 3)}));
  parent->getRegion(0).front().push_back(Operation::create(childState));

  acir::compiler::SourceACIRDebugIdentityRange identities[] = {{source, 4}};
  auto debug = acir::compiler::collectGFIRDebug(
      package, identities, [&] { return package.emitError(); });
  ASSERT_TRUE(succeeded(debug));

  auto parsed = llvm::json::parse(*debug);
  ASSERT_TRUE(parsed);
  auto *records = parsed->getAsObject()->getArray("records");
  ASSERT_TRUE(records);
  ASSERT_EQ(records->size(), 3u);
  for (auto [expected, raw] : llvm::enumerate(*records)) {
    auto *record = raw.getAsObject();
    ASSERT_TRUE(record);
    EXPECT_EQ(record->getInteger("i"), int64_t(expected));
  }
  EXPECT_EQ((*records)[0].getAsObject()->getString("op"), "builtin.module");
  EXPECT_EQ((*records)[1].getAsObject()->getString("op"), "test.parent");
  EXPECT_EQ((*records)[2].getAsObject()->getString("op"), "test.child");

  // GFIR identities exist only in the sidecar; collection must not annotate
  // the final package and require a second cleanup traversal.
  package.walk([](Operation *operation) {
    EXPECT_FALSE(operation->hasAttr("ac.debug_operation_id"));
  });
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

TEST(DebugInfo, GFIRPreflightRejectsOriginsBeforeTransformations) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto source = owner(builder, "source.py");
  for (auto [attribute, expected] :
       {std::pair<Attribute, StringRef>(builder.getStringAttr("invalid"),
                                        "must be an array"),
        {builder.getArrayAttr({builder.getStringAttr("invalid")}),
         "contains an invalid identity"}}) {
    auto package = ModuleOp::create(builder.getUnknownLoc());
    package->setAttr("ac.source_units", builder.getArrayAttr({source}));
    OperationState state(builder.getUnknownLoc(), "test.operation");
    state.addAttribute("ac.debug_origins", attribute);
    package.getBody()->push_back(Operation::create(state));

    std::string diagnostics;
    ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
      llvm::raw_string_ostream stream(diagnostics);
      diagnostic.print(stream);
      diagnostics += '\n';
      return success();
    });
    EXPECT_TRUE(failed(acir::compiler::verifyGFIRDebugOrigins(package)));
    EXPECT_NE(diagnostics.find(expected), std::string::npos) << diagnostics;
  }
}

TEST(DebugInfo, GFIRPreflightEnforcesOriginInventoryAndBounds) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto source = owner(builder, "source.py");
  auto other = owner(builder, "other.py");
  for (auto [identity, ranges] : {
           std::pair(origin(builder, other, 0),
                     SmallVector<acir::compiler::SourceACIRDebugIdentityRange>{}),
           {origin(builder, source, uint64_t(UINT32_MAX) + 1), {}},
           {origin(builder, source, 4), {{source, 4}}},
       }) {
    auto package = ModuleOp::create(builder.getUnknownLoc());
    package->setAttr("ac.source_units", builder.getArrayAttr({source}));
    OperationState state(builder.getUnknownLoc(), "test.operation");
    state.addAttribute("ac.debug_origins", builder.getArrayAttr({identity}));
    package.getBody()->push_back(Operation::create(state));
    ScopedDiagnosticHandler quiet(&context,
                                  [](Diagnostic &) { return success(); });
    EXPECT_TRUE(failed(
        acir::compiler::verifyGFIRDebugOrigins(package, ranges)));
  }

  auto package = ModuleOp::create(builder.getUnknownLoc());
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute("ac.debug_origins",
                     builder.getArrayAttr({origin(builder, source, 3)}));
  package.getBody()->push_back(Operation::create(state));
  acir::compiler::SourceACIRDebugIdentityRange ranges[] = {{source, 4}};
  EXPECT_TRUE(succeeded(
      acir::compiler::verifyGFIRDebugOrigins(package, ranges)));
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

TEST(DebugInfo, ACIRCollectorFailureRollsBackPrivateState) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  context.loadDialect<acir::ac::ACIRDialect>();
  Builder builder(&context);
  auto unit = ModuleOp::create(builder.getUnknownLoc());

  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute(
      "incomplete",
      acir::ac::StaticExprAttr::get(
          &context,
          builder.getDictionaryAttr(
              {builder.getNamedAttr("origin", occurrence(builder))})));
  unit.getBody()->push_back(Operation::create(state));

  ScopedDiagnosticHandler quiet(&context,
                                [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(acir::compiler::collectSourceACIRDebug(
      unit, owner(builder, "source.py"), [&] { return unit.emitError(); })));
  unit.walk([](Operation *operation) {
    EXPECT_FALSE(operation->hasAttr("ac.debug_operation_id"));
  });
  EXPECT_FALSE(unit->hasAttr("ac.debug_sha256"));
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
  EXPECT_TRUE(operation->getObject("oc"));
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

TEST(DebugInfo, HWIRCollectorRejectsControlSiteOnNonControlCarrier) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));
  package->setAttr(acir::ac::detail::sourceSitesAttr,
                   authoredSites(builder, source, "ac.control", true));

  OperationState state(builder.getUnknownLoc(), "test.not_control");
  state.addAttribute("ac.control_site",
                     builder.getDenseI32ArrayAttr({0, 0, 0}));
  package.getBody()->push_back(Operation::create(state));
  ScopedDiagnosticHandler quiet(&context,
                                [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
      package, [&] { return package.emitError(); })));
}

TEST(DebugInfo, HWIRCollectorRejectsMalformedOptionalAttributes) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto source = owner(builder, "source.py");
  for (StringRef name : {"ac.location", "location", "ac.origin", "occurrence",
                         "ac.source_site", "ac.control_site"}) {
    auto package = ModuleOp::create(builder.getUnknownLoc());
    package->setAttr("ac.source_units", builder.getArrayAttr({source}));
    OperationState state(builder.getUnknownLoc(), "test.operation");
    state.addAttribute(name, builder.getStringAttr("invalid"));
    package.getBody()->push_back(Operation::create(state));
    ScopedDiagnosticHandler quiet(&context,
                                  [](Diagnostic &) { return success(); });
    EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
        package, [&] { return package.emitError(); })))
        << name.str();
  }
}

TEST(DebugInfo, HWIRCollectorRejectsMalformedDefinitionOwner) {
  MLIRContext context;
  context.getOrLoadDialect<acir::ac::ACIRDialect>();
  Builder builder(&context);
  auto package = ModuleOp::create(builder.getUnknownLoc());
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));

  OperationState state(builder.getUnknownLoc(),
                       acir::ac::StructOp::getOperationName());
  state.addAttribute("sym_name", builder.getStringAttr("Record"));
  state.addAttribute("fields", builder.getArrayAttr({}));
  Operation *definition = Operation::create(state);
  package.getBody()->push_back(definition);
  ASSERT_TRUE(isa<acir::ac::StructOp>(definition));
  definition->setAttr("ac.source_owner", builder.getStringAttr("invalid"));

  ScopedDiagnosticHandler quiet(&context,
                                [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
      package, [&] { return package.emitError(); })));
}

TEST(DebugInfo, HWIRCollectorRequiresCompleteFinalInventories) {
  MLIRContext context;
  Builder builder(&context);
  auto source = owner(builder, "source.py");
  for (Attribute stage : {Attribute(builder.getStringAttr("gfir")),
                          Attribute(builder.getI64IntegerAttr(1))}) {
    auto package = ModuleOp::create(builder.getUnknownLoc());
    package->setAttr("ac.stage", stage);
    ScopedDiagnosticHandler quiet(&context,
                                  [](Diagnostic &) { return success(); });
    EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
        package, [&] { return package.emitError(); })));
  }

  auto missingUnits = ModuleOp::create(builder.getUnknownLoc());
  missingUnits->setAttr("ac.stage", builder.getStringAttr("final"));
  missingUnits->setAttr(acir::ac::detail::sourceSitesAttr,
                        builder.getArrayAttr({}));
  auto missingSites = ModuleOp::create(builder.getUnknownLoc());
  missingSites->setAttr("ac.stage", builder.getStringAttr("final"));
  missingSites->setAttr("ac.source_units", builder.getArrayAttr({source}));
  for (ModuleOp package : {missingUnits, missingSites}) {
    ScopedDiagnosticHandler quiet(&context,
                                  [](Diagnostic &) { return success(); });
    EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
        package, [&] { return package.emitError(); })));
  }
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
  std::string text = debugDocument(
      R"("kind":"pycircuit-debug-info","records":[],"sources":[{"package":"debug","path":"source.py"}],"stage":0.5)");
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
  std::string text = debugDocument(
      R"("kind":"pycircuit-debug-info","records":[{"asr":0,"i":0,"k":"operation","op":"test.operation","s":0},{"id":0,"k":"authored_site","ld":{"column":1,"end_column":1,"end_line":1,"line":1,"path":"b.py"},"op":"ac.expect","org":{"expansion":[],"site":{"ast_path":[],"definition":"@Top"}},"s":1}],"sources":[{"package":"debug","path":"a.py"},{"package":"debug","path":"b.py"}],"stage":"hwir")");
  EXPECT_TRUE(failed(acir::compiler::validateDebugInfoText(
      text, context, [&] { return emitError(UnknownLoc::get(&context)); })));
  EXPECT_NE(diagnostics.find("authored_site_ref crosses source ownership"),
            std::string::npos)
      << diagnostics;
}

DictionaryAttr span(Builder &builder, StringRef path = "source.py") {
  return builder.getDictionaryAttr(
      {builder.getNamedAttr("path", builder.getStringAttr(path)),
       builder.getNamedAttr("line", builder.getI64IntegerAttr(7)),
       builder.getNamedAttr("column", builder.getI64IntegerAttr(3)),
       builder.getNamedAttr("end_line", builder.getI64IntegerAttr(7)),
       builder.getNamedAttr("end_column", builder.getI64IntegerAttr(12))});
}

TEST(DebugInfo, HWIRCollectorExportsAuthoredSpanAndDropsArtifactFallback) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto artifact =
      FileLineColLoc::get(builder.getStringAttr("final.ac"), 1, 1);
  auto package = ModuleOp::create(artifact);
  package->setAttr("ac.source_units",
                   builder.getArrayAttr({owner(builder, "source.py")}));

  OperationState state(
      FileLineColLoc::get(builder.getStringAttr("final.ac"), 7, 3),
      "test.operation");
  state.addAttribute("ac.location", span(builder));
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
  // The artifact's own coordinates are not a debug location: both the module
  // and the operation fall back to the input file, so neither reports one.
  EXPECT_EQ((*records)[0].getAsObject()->get("ml"), nullptr);
  auto *operation = (*records)[1].getAsObject();
  ASSERT_TRUE(operation);
  EXPECT_EQ(operation->get("ml"), nullptr);
  auto *location = operation->getObject("ld");
  ASSERT_NE(location, nullptr);
  EXPECT_EQ(location->getString("path"), "source.py");
  EXPECT_EQ(location->getInteger("line"), 7);
  EXPECT_EQ(location->getInteger("column"), 3);
}

TEST(DebugInfo, ValidatorRestrictsOperationLocationDictToHWIR) {
  MLIRContext context;
  std::string hwir = debugDocument(
      R"("kind":"pycircuit-debug-info","records":[{"i":0,"k":"operation","ld":{"column":3,"end_column":12,"end_line":7,"line":7,"path":"source.py"},"op":"test.operation","s":null}],"sources":[{"package":"debug","path":"source.py"}],"stage":"hwir")");
  EXPECT_TRUE(succeeded(acir::compiler::validateDebugInfoText(
      hwir, context, [&] { return emitError(UnknownLoc::get(&context)); },
      "hwir")));

  std::string acir(hwir);
  acir.replace(acir.find("\"hwir\""), 6, "\"acir\"");
  ScopedDiagnosticHandler quiet(&context,
                                [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(acir::compiler::validateDebugInfoText(
      acir, context, [&] { return emitError(UnknownLoc::get(&context)); },
      "acir")));
}

} // namespace

TEST(DebugInfo, HWIRCollectorExportsRegisteredCheckLocation) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(UnknownLoc::get(&context));
  package->setAttr("ac.source_units",
                   builder.getArrayAttr({owner(builder, "source.py")}));

  // A check keeps its verified span in the registered `location` attribute.
  OperationState state(builder.getUnknownLoc(), "test.check");
  state.addAttribute("location", span(builder));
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
  auto *check = (*records)[1].getAsObject();
  ASSERT_NE(check, nullptr);
  auto *location = check->getObject("ld");
  ASSERT_NE(location, nullptr);
  EXPECT_EQ(location->getString("path"), "source.py");
  EXPECT_EQ(location->getInteger("line"), 7);
}

TEST(DebugInfo, HWIRCollectorNamesTheFailingOperation) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(UnknownLoc::get(&context));
  package->setAttr("ac.source_units",
                   builder.getArrayAttr({owner(builder, "source.py")}));

  auto invalid = builder.getDictionaryAttr(
      {builder.getNamedAttr("path", builder.getStringAttr("source.py")),
       builder.getNamedAttr("line", builder.getI64IntegerAttr(9)),
       builder.getNamedAttr("column", builder.getI64IntegerAttr(1)),
       builder.getNamedAttr("end_line", builder.getI64IntegerAttr(2)),
       builder.getNamedAttr("end_column", builder.getI64IntegerAttr(1))});
  OperationState state(builder.getUnknownLoc(), "test.check");
  state.addAttribute("location", invalid);
  package.getBody()->push_back(Operation::create(state));

  std::string diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(diagnostics);
    diagnostic.print(stream);
    diagnostics += '\n';
    return success();
  });
  EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
      package, [&] { return package.emitError(); })));
  EXPECT_NE(diagnostics.find("debug operation collection failed at "
                             "'test.check'"),
            std::string::npos)
      << diagnostics;
}

TEST(DebugInfo, FinalHWIRDebugRequiresAuthoredSites) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(UnknownLoc::get(&context));
  package->setAttr("ac.stage", builder.getStringAttr("final"));
  package->setAttr("ac.source_units",
                   builder.getArrayAttr({owner(builder, "source.py")}));

  std::string diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(diagnostics);
    diagnostic.print(stream);
    diagnostics += '\n';
    return success();
  });
  EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
      package, [&] { return package.emitError(); })));
  EXPECT_NE(diagnostics.find("final HWIR debug requires ac.source_sites"),
            std::string::npos)
      << diagnostics;
}

TEST(DebugInfo, FinalHWIRDebugRejectsMalformedAuthoredSiteInventory) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(UnknownLoc::get(&context));
  package->setAttr("ac.stage", builder.getStringAttr("final"));
  package->setAttr("ac.source_units",
                   builder.getArrayAttr({owner(builder, "source.py")}));
  package->setAttr(acir::ac::detail::sourceSitesAttr,
                   builder.getStringAttr("invalid"));

  std::string diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(diagnostics);
    diagnostic.print(stream);
    diagnostics += '\n';
    return success();
  });
  EXPECT_TRUE(failed(acir::compiler::collectHWIRDebug(
      package, [&] { return package.emitError(); })));
  EXPECT_NE(diagnostics.find("ac.source_sites to be an array"),
            std::string::npos)
      << diagnostics;
}

TEST(DebugInfo, ValidatorReportsAStageMismatchDistinctly) {
  MLIRContext context;
  std::string diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(diagnostics);
    diagnostic.print(stream);
    diagnostics += '\n';
    return success();
  });
  std::string text = debugDocument(
      R"("kind":"pycircuit-debug-info","records":[],"sources":[{"package":"debug","path":"source.py"}],"stage":"hwir")");
  EXPECT_TRUE(failed(acir::compiler::validateDebugInfoText(
      text, context, [&] { return emitError(UnknownLoc::get(&context)); },
      "acir")));
  EXPECT_NE(diagnostics.find("does not match the expected 'acir'"),
            std::string::npos)
      << diagnostics;
}

TEST(DebugInfo, HWIRCollectorExportsACIROrigins) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Builder builder(&context);
  auto package = ModuleOp::create(UnknownLoc::get(&context));
  auto source = owner(builder, "source.py");
  package->setAttr("ac.source_units", builder.getArrayAttr({source}));

  OperationState state(builder.getUnknownLoc(), "test.operation");
  state.addAttribute("ac.debug_origins",
                     builder.getArrayAttr({origin(builder, source, 3)}));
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
  ASSERT_NE(operation, nullptr);
  auto *origins = operation->getArray("ao");
  ASSERT_NE(origins, nullptr);
  ASSERT_EQ(origins->size(), 1u);
  EXPECT_EQ((*origins)[0].getAsObject()->getInteger("s"), 0);
  EXPECT_EQ((*origins)[0].getAsObject()->getInteger("i"), 3);
}
