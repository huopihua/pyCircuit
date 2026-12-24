#include "Dialect/ACIR/ProvenanceResolver.h"

#include "Dialect/ACIR/ACIRSourceContracts.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
namespace acir::ac {
namespace {

std::optional<LocationAttr> locationFromSpanForDisplay(DictionaryAttr span) {
  if (!span || span.size() != 5)
    return std::nullopt;
  auto path = span.getAs<StringAttr>("path");
  auto line = span.getAs<IntegerAttr>("line");
  auto column = span.getAs<IntegerAttr>("column");
  auto endLine = span.getAs<IntegerAttr>("end_line");
  auto endColumn = span.getAs<IntegerAttr>("end_column");
  auto coordinate = [](IntegerAttr value) -> std::optional<unsigned> {
    if (!value || value.getValue().isNegative() ||
        value.getValue().getActiveBits() > 32)
      return std::nullopt;
    uint64_t number = value.getValue().getZExtValue();
    if (number < 1 || number > std::numeric_limits<unsigned>::max())
      return std::nullopt;
    return static_cast<unsigned>(number);
  };
  auto firstLine = coordinate(line), firstColumn = coordinate(column);
  auto lastLine = coordinate(endLine), lastColumn = coordinate(endColumn);
  if (!path || !firstLine || !firstColumn || !lastLine || !lastColumn ||
      std::pair(*lastLine, *lastColumn) <
          std::pair(*firstLine, *firstColumn))
    return std::nullopt;
  return FileLineColRange::get(path, *firstLine, *firstColumn, *lastLine,
                               *lastColumn);
}

std::string symbolName(FlatSymbolRefAttr symbol) {
  return symbol ? symbol.getValue().str() : std::string();
}

} // namespace

FailureOr<ProvenanceResolver>
ProvenanceResolver::build(mlir::ModuleOp package, ProvenanceBuildOptions options,
                          detail::EmitError emitError) {
  if (!package)
    return emitError() << "provenance resolver requires a package";
  ProvenanceResolver result;
  result.package = package;
  result.stage = options.stage;

  auto appendSource = [&](DictionaryAttr owner) -> LogicalResult {
    if (!owner || failed(detail::verifySourceOwner(owner, emitError)) ||
        result.sourcesByOwner.contains(owner))
      return emitError() << "provenance sources contain an invalid or duplicate owner";
    uint32_t index = result.sources.size();
    result.sources.push_back({index, owner});
    result.sourcesByOwner.try_emplace(owner, index);
    return success();
  };
  if (options.stage == ProvenanceStage::SourceACIR) {
    if (failed(appendSource(options.sourceACIROwner)))
      return failure();
  } else {
    Attribute raw = package->getAttr("ac.source_units");
    auto owners = dyn_cast_or_null<ArrayAttr>(raw);
    if (!owners || owners.empty())
      return emitError() << "provenance package requires nonempty ac.source_units";
    for (Attribute rawOwner : owners)
      if (failed(appendSource(dyn_cast<DictionaryAttr>(rawOwner))))
        return failure();
  }

  if (Attribute rawPositions =
          package->getAttr(detail::debugOriginPositionsAttr)) {
    auto groups = dyn_cast<ArrayAttr>(rawPositions);
    if (!groups || groups.size() != result.sources.size())
      return emitError()
             << "ac.debug_origin_positions must match ac.source_units";
    for (auto [source, rawGroup] : llvm::enumerate(groups)) {
      auto group = dyn_cast<ArrayAttr>(rawGroup);
      if (!group)
        return emitError()
               << "ac.debug_origin_positions group must be an array";
      std::optional<uint64_t> previous;
      for (Attribute rawPosition : group) {
        auto position = dyn_cast<DictionaryAttr>(rawPosition);
        auto operation = position
                             ? position.getAs<IntegerAttr>("operation_id")
                             : IntegerAttr();
        auto location = position ? position.getAs<LocationAttr>("location")
                                 : LocationAttr();
        if (!position || position.size() != 2 || !operation ||
            isa<BoolAttr>(operation) || operation.getValue().isNegative() ||
            operation.getValue().getActiveBits() > 32 || !location)
          return emitError() << "ac.debug_origin_positions entry is invalid";
        uint64_t id = operation.getValue().getZExtValue();
        if ((previous && *previous >= id) ||
            !result.positionsByOrigin
                 .try_emplace({static_cast<uint32_t>(source),
                               static_cast<uint32_t>(id)},
                              location)
                 .second)
          return emitError()
                 << "ac.debug_origin_positions entries are not sorted and unique";
        previous = id;
      }
    }
  }

  auto appendTable = [&](uint32_t fileIndex, DictionaryAttr owner,
                         ArrayAttr groups) -> LogicalResult {
    auto source = result.sourceIndex(owner);
    if (!source)
      return emitError() << "authored source table has an unknown owner";
    detail::AuthoredSiteTable table;
    if (failed(detail::AuthoredSiteTable::read(owner, groups, table, emitError)))
      return failure();
    for (const detail::AuthoredSiteRecord &record : table.records()) {
      std::array<int32_t, 3> reference{
          static_cast<int32_t>(fileIndex), record.reference[1],
          record.reference[2]};
      if (result.sitesByReference.contains(reference))
        return emitError() << "authored source table repeats a reference";
      auto siteData = record.site.occurrence.getAs<DictionaryAttr>("site");
      auto definition =
          siteData ? siteData.getAs<FlatSymbolRefAttr>("definition")
                   : FlatSymbolRefAttr();
      if (!definition)
        return emitError() << "authored source site has no definition";
      uint32_t index = result.sites.size();
      result.sites.push_back({index, *source, reference, record.site, definition,
                              detail::authoredSiteSpan(record.site.location)});
      result.sitesByReference.try_emplace(reference, index);
      if (record.site.anchor &&
          (record.site.operation.getValue() == "ac.instance" ||
           record.site.operation.getValue() == "ac.rule")) {
        AnchorKey key{symbolName(definition),
                      record.site.operation.getValue().str(),
                      record.site.anchor.getValue().str()};
        if (!result.sitesByAnchor.try_emplace(std::move(key), index).second)
          return emitError() << "authored source table repeats an anchor";
      }
    }
    return success();
  };

  Attribute rawSites = package->getAttr(detail::sourceSitesAttr);
  if (!rawSites)
    return result;
  auto encoded = dyn_cast<ArrayAttr>(rawSites);
  if (!encoded)
    return emitError() << "ac.source_sites must be an array";
  if (options.stage == ProvenanceStage::SourceACIR) {
    if (failed(appendTable(0, options.sourceACIROwner, encoded)))
      return failure();
  } else {
    for (auto [fileIndex, rawRecord] : llvm::enumerate(encoded)) {
      if (fileIndex > size_t(std::numeric_limits<int32_t>::max()))
        return emitError() << "authored source table is too large";
      auto record = dyn_cast<ArrayAttr>(rawRecord);
      auto owner = record && record.size() == 3
                       ? dyn_cast<DictionaryAttr>(record[0])
                       : DictionaryAttr();
      auto groups = record && record.size() == 3
                        ? dyn_cast<ArrayAttr>(record[1])
                        : ArrayAttr();
      auto aliases = record && record.size() == 3
                         ? dyn_cast<DictionaryAttr>(record[2])
                         : DictionaryAttr();
      if (!owner || !groups || !aliases ||
          failed(appendTable(fileIndex, owner, groups)))
        return failure();
      for (NamedAttribute alias : aliases) {
        auto authored = dyn_cast<FlatSymbolRefAttr>(alias.getValue());
        if (!authored)
          return emitError() << "source definition alias must be a flat symbol reference";
        auto [entry, inserted] = result.definitionAliases.try_emplace(
            alias.getName(), authored);
        if (!inserted && entry->second != authored)
          return emitError() << "source definition alias has conflicting targets";
      }
    }
  }
  return result;
}

std::optional<uint32_t>
ProvenanceResolver::sourceIndex(DictionaryAttr owner) const {
  auto found = sourcesByOwner.find(owner);
  if (!owner || found == sourcesByOwner.end())
    return std::nullopt;
  return found->second;
}

FailureOr<std::optional<uint32_t>> ProvenanceResolver::ownerOf(
    Operation *operation, ProvenanceOwnerPolicy policy,
    detail::EmitError emitError) const {
  DictionaryAttr owner;
  if (policy == ProvenanceOwnerPolicy::SourceACIR) {
    if (operation->getName().getStringRef() == "ac.source.module") {
      Attribute raw = operation->getAttr("source_owner");
      owner = dyn_cast_or_null<DictionaryAttr>(raw);
      if (raw && !owner)
        return emitError() << "source owner attribute must be a dictionary";
    }
  } else {
    StringRef name = operation->getName().getStringRef();
    bool eligible = policy == ProvenanceOwnerPolicy::GFIR || name == "ac.module" ||
                    name == "ac.struct" || name == "ac.enum";
    if (eligible) {
      DictionaryAttr plain, dotted;
      if (failed(detail::resolveSourceOwnerAttributes(operation, plain, dotted,
                                                      emitError)))
        return failure();
      if (policy == ProvenanceOwnerPolicy::GFIR)
        owner = plain ? plain : dotted;
      else
        owner = name == "ac.module" ? plain : dotted;
    }
  }
  if (!owner)
    return std::optional<uint32_t>{};
  if (failed(detail::verifySourceOwner(owner, emitError)))
    return failure();
  auto index = sourceIndex(owner);
  if (!index)
    return emitError() << "source owner is absent from ac.source_units";
  return index;
}

FailureOr<const ProvenanceSite *> ProvenanceResolver::referencedSite(
    Operation *operation, StringRef attribute, StringRef expectedOperation,
    detail::EmitError emitError) const {
  Attribute raw = operation->getAttr(attribute);
  if (!raw)
    return static_cast<const ProvenanceSite *>(nullptr);
  auto reference = dyn_cast<DenseI32ArrayAttr>(raw);
  if (!reference || reference.size() != 3)
    return emitError() << "authored source reference must be a three-element dense i32 array";
  auto found = sitesByReference.find(
      {reference[0], reference[1], reference[2]});
  if (found == sitesByReference.end())
    return emitError() << "authored source reference is absent from ac.source_sites";
  const ProvenanceSite *site = &sites[found->second];
  if (!expectedOperation.empty() &&
      site->authored.operation.getValue() != expectedOperation)
    return emitError() << "authored source reference has the wrong operation kind";
  return site;
}

FailureOr<const ProvenanceSite *> ProvenanceResolver::sourceSite(
    Operation *operation, StringRef expectedOperation,
    detail::EmitError emitError) const {
  StringRef attribute = operation->hasAttr(detail::authoredSiteReferenceAttr)
                            ? detail::authoredSiteReferenceAttr
                            : detail::gfirAuthoredSiteReferenceAttr;
  return referencedSite(operation, attribute, expectedOperation, emitError);
}

FailureOr<const ProvenanceSite *>
ProvenanceResolver::controlSite(Operation *operation,
                                detail::EmitError emitError) const {
  return referencedSite(operation, detail::controlSiteReferenceAttr,
                        "ac.control", emitError);
}

const ProvenanceSite *
ProvenanceResolver::findAnchored(FlatSymbolRefAttr definition,
                                 StringRef operation,
                                 StringAttr anchor) const {
  if (!definition || !anchor)
    return nullptr;
  auto found = sitesByAnchor.find(
      {symbolName(definition), operation.str(), anchor.getValue().str()});
  return found == sitesByAnchor.end() ? nullptr : &sites[found->second];
}

FlatSymbolRefAttr
ProvenanceResolver::authoredDefinition(StringAttr finalDefinition) const {
  if (!finalDefinition)
    return {};
  auto found = definitionAliases.find(finalDefinition);
  if (found != definitionAliases.end())
    return found->second;
  return FlatSymbolRefAttr::get(finalDefinition);
}

ProvenancePosition
ProvenanceResolver::position(Operation *operation,
                             ProvenancePositionPolicy policy) const {
  ProvenancePosition result;
  StringRef name = operation->getName().getStringRef();
  StringRef expected;
  if (name == "ac.expect" || name == "ac.source.expect")
    expected = "ac.expect";
  else if (name == "ac.observe" || name == "ac.source.observe")
    expected = "ac.observe";
  else if (name == "gfir.effect") {
    auto kind = operation->getAttrOfType<StringAttr>("kind");
    expected = kind && kind.getValue() == "assert" ? "ac.expect"
                                                    : "ac.observe";
  }
  auto lookup = [&](StringRef attribute,
                    StringRef expectedOperation) -> const ProvenanceSite * {
    auto reference = operation->getAttrOfType<DenseI32ArrayAttr>(attribute);
    if (!reference || reference.size() != 3)
      return nullptr;
    auto found = sitesByReference.find(
        {reference[0], reference[1], reference[2]});
    if (found == sitesByReference.end())
      return nullptr;
    const ProvenanceSite *site = &sites[found->second];
    return expectedOperation.empty() ||
                   site->authored.operation.getValue() == expectedOperation
               ? site
               : nullptr;
  };
  StringRef sourceAttribute =
      operation->hasAttr(detail::authoredSiteReferenceAttr)
          ? detail::authoredSiteReferenceAttr
          : detail::gfirAuthoredSiteReferenceAttr;
  const ProvenanceSite *sourceSite = lookup(sourceAttribute, expected);
  const ProvenanceSite *controlSite =
      lookup(detail::controlSiteReferenceAttr, "ac.control");
  if (const ProvenanceSite *site = sourceSite ? sourceSite : controlSite) {
    result.location = site->authored.location;
    result.span = site->span;
    result.source = site->source;
    result.site = site;
    result.evidence = ProvenancePositionEvidence::AuthoredReference;
    return result;
  }

  if (policy == ProvenancePositionPolicy::RuntimeFault)
    if (auto anchor = operation->getAttrOfType<StringAttr>("instance_name"))
      for (Operation *module = operation->getParentOp(); module;
           module = module->getParentOp()) {
        if (module->getName().getStringRef() != "ac.module")
          continue;
        auto symbol = module->getAttrOfType<StringAttr>(
            SymbolTable::getSymbolAttrName());
        if (const ProvenanceSite *site =
                findAnchored(authoredDefinition(symbol),
                             "ac.instance", anchor)) {
          result.location = site->authored.location;
          result.span = site->span;
          result.source = site->source;
          result.site = site;
          result.evidence = ProvenancePositionEvidence::AuthoredAnchor;
          return result;
        }
        break;
      }

  Attribute rawSpan = operation->getAttr("ac.location");
  if (!rawSpan)
    rawSpan = operation->getAttr("location");
  if (rawSpan) {
    auto span = dyn_cast<DictionaryAttr>(rawSpan);
    if (span) {
      if (auto location = locationFromSpanForDisplay(span))
        result.location = *location;
      if (result.location) {
        result.span = span;
        result.evidence = ProvenancePositionEvidence::LocationDictionary;
        return result;
      }
    }
  }

  Location reported = detail::reportableSourceLocation(operation->getLoc(),
                                                        package->getLoc());
  if (!isa<UnknownLoc>(reported)) {
    result.location = reported;
    result.evidence = ProvenancePositionEvidence::MLIRLocation;
    return result;
  }

  auto origins = operation->getAttrOfType<ArrayAttr>("ac.debug_origins");
  if (!origins)
    return result;
  if (policy != ProvenancePositionPolicy::Diagnostic)
    return result;
  std::optional<std::pair<uint32_t, uint32_t>> primary;
  for (Attribute rawOrigin : origins) {
    auto origin = dyn_cast<DictionaryAttr>(rawOrigin);
    auto owner = origin ? origin.getAs<DictionaryAttr>("owner")
                        : DictionaryAttr();
    auto operationID = origin ? origin.getAs<IntegerAttr>("operation_id")
                              : IntegerAttr();
    auto source = sourceIndex(owner);
    if (!source || !operationID || isa<BoolAttr>(operationID) ||
        operationID.getValue().isNegative() ||
        operationID.getValue().getActiveBits() > 32)
      continue;
    auto found = positionsByOrigin.find(
        {*source, static_cast<uint32_t>(operationID.getValue().getZExtValue())});
    if (found == positionsByOrigin.end())
      continue;
    std::pair<uint32_t, uint32_t> identity{
        *source, static_cast<uint32_t>(operationID.getValue().getZExtValue())};
    if (!primary || identity < *primary)
      primary = identity;
  }
  if (!primary)
    return result;
  result.location = positionsByOrigin.at(*primary);
  result.span = detail::authoredSiteSpan(result.location);
  result.source = primary->first;
  result.evidence = ProvenancePositionEvidence::ACIRIdentity;
  return result;
}

} // namespace acir::ac
