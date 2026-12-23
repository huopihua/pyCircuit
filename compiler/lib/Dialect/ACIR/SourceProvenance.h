#ifndef PYCIRCUIT_LIB_DIALECT_ACIR_SOURCEPROVENANCE_H
#define PYCIRCUIT_LIB_DIALECT_ACIR_SOURCEPROVENANCE_H

#include "Dialect/ACIR/ACIRSourceContracts.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"

#include <array>
#include <optional>
#include <limits>
#include <map>
#include <utility>

namespace acir::ac::detail {

inline constexpr llvm::StringLiteral sourceSitesAttr = "ac.source_sites";

struct AuthoredSite {
  mlir::StringAttr operation;
  mlir::DictionaryAttr occurrence;
  mlir::LocationAttr location;
  mlir::StringAttr anchor;
};

inline mlir::LocationAttr decodeAuthoredLocation(mlir::StringAttr path,
                                                 mlir::Attribute raw) {
  auto coordinates = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(raw);
  if (!coordinates)
    return mlir::dyn_cast<mlir::LocationAttr>(raw);
  auto values = coordinates.asArrayRef();
  if ((values.size() != 2 && values.size() != 4) ||
      llvm::any_of(values, [](int64_t number) {
        return number < 1 || number > std::numeric_limits<unsigned>::max();
      }))
    return {};
  if (values.size() == 2 || (values[0] == values[2] && values[1] == values[3]))
    return mlir::FileLineColLoc::get(path, values[0], values[1]);
  if (std::pair(values[2], values[3]) < std::pair(values[0], values[1]))
    return {};
  if (values[0] == values[2])
    return mlir::FileLineColRange::get(path, values[0], values[1], values[3]);
  return mlir::FileLineColRange::get(path, values[0], values[1], values[2], values[3]);
}

// A parsed artifact gives every operation the input file's location, so an
// operation without an explicit `loc` reports the artifact path and the line it
// occupies there. That fallback is neither authored nor stable across input
// modes, so callers must treat it as "no authored location".
inline bool isArtifactSourceLocation(mlir::Location location,
                                     mlir::Location artifact) {
  auto filename = [](mlir::Location value) -> mlir::StringAttr {
    if (auto range = mlir::dyn_cast<mlir::FileLineColRange>(value))
      return range.getFilename();
    if (auto point = mlir::dyn_cast<mlir::FileLineColLoc>(value))
      return point.getFilename();
    return {};
  };
  auto left = filename(location), right = filename(artifact);
  return left && right && left == right;
}

// The single place that decides what position a consumer may report.
//
// Every published provenance artifact — the debug sidecar, the source map, a
// backend diagnostic, a generated `#line`, the physical-fault metadata — has to
// answer the same question: is this operation's location an authored position,
// or only the coordinates of the IR text it was parsed from? Answering it at each
// producer is how a temporary `.acir`, a `final.ac` or `<stdin>` leaks into a
// published file, so the conversion lives here and producers only project it.
//
// Returns `UnknownLoc` when the location is unusable, which every consumer
// already maps to its own "no position" spelling (absent field, `null`, or an
// unspecified diagnostic location).
inline mlir::Location reportableSourceLocation(mlir::Location location,
                                               mlir::Location artifact) {
  if (isArtifactSourceLocation(location, artifact))
    return mlir::UnknownLoc::get(location.getContext());
  return location;
}

// The authored-site reference names the same `[owner, definition-group, row]`
// tuple at every stage. GFIR spells it without the dialect prefix, so a reader
// must not hardcode which spelling belongs to which stage: the writer picks the
// constant below and this accessor accepts either.
inline constexpr mlir::StringLiteral authoredSiteReferenceAttr = "ac.source_site";
inline constexpr mlir::StringLiteral gfirAuthoredSiteReferenceAttr = "source_site";
// A control carrier's reference is a *different* site kind, not another spelling
// of the source-site reference: it always resolves to an `ac.control` row.
inline constexpr mlir::StringLiteral controlSiteReferenceAttr = "ac.control_site";

inline mlir::DenseI32ArrayAttr
authoredSiteReference(mlir::Operation *operation) {
  if (auto reference = operation->getAttrOfType<mlir::DenseI32ArrayAttr>(
          authoredSiteReferenceAttr))
    return reference;
  return operation->getAttrOfType<mlir::DenseI32ArrayAttr>(
      gfirAuthoredSiteReferenceAttr);
}

// A SourceOwner is spelled `source_owner` on an `ac::ModuleOp` (and on the GFIR
// operations lowered from one) and `ac.source_owner` on struct/enum
// declarations. Both name the same owner and one operation must never carry two
// different ones, so the pair is resolved here instead of at every reader.
inline mlir::LogicalResult
resolveSourceOwnerAttributes(mlir::Operation *operation,
                             mlir::DictionaryAttr &plain,
                             mlir::DictionaryAttr &dotted,
                             EmitError emitError) {
  mlir::Attribute rawPlain = operation->getAttr("source_owner");
  mlir::Attribute rawDotted = operation->getAttr("ac.source_owner");
  plain = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(rawPlain);
  dotted = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(rawDotted);
  if ((rawPlain && !plain) || (rawDotted && !dotted))
    return emitError() << "source owner attribute must be a dictionary";
  if (plain && dotted && plain != dotted)
    return emitError() << "source owner attributes conflict";
  return mlir::success();
}

// The AST occurrence is spelled `ac.origin` on imported nodes and `occurrence`
// on values a lowering synthesized. Both name the same grammar.
inline mlir::LogicalResult
resolveOccurrenceAttributes(mlir::Operation *operation,
                            mlir::DictionaryAttr &imported,
                            mlir::DictionaryAttr &synthesized,
                            EmitError emitError) {
  mlir::Attribute rawImported = operation->getAttr("ac.origin");
  mlir::Attribute rawSynthesized = operation->getAttr("occurrence");
  imported = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(rawImported);
  synthesized = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(rawSynthesized);
  if ((rawImported && !imported) || (rawSynthesized && !synthesized))
    return emitError() << "debug occurrence must be a dictionary";
  if (imported && synthesized && imported != synthesized)
    return emitError() << "debug occurrence attributes conflict";
  return mlir::success();
}

struct AuthoredSiteReference {
  mlir::LocationAttr location;
  mlir::FlatSymbolRefAttr definition;
  mlir::StringAttr anchor;
};

inline AuthoredSiteReference lookupAuthoredSite(
    mlir::ArrayAttr records, mlir::DenseI32ArrayAttr reference,
    mlir::StringRef expectedOperation) {
  if (!records || !reference || reference.size() != 3)
    return {};
  auto at = [](mlir::ArrayAttr rows, int32_t offset) -> mlir::ArrayAttr {
    if (!rows || offset < 0 || size_t(offset) >= rows.size())
      return {};
    return mlir::dyn_cast<mlir::ArrayAttr>(rows[offset]);
  };
  auto record = at(records, reference[0]);
  if (!record || record.size() != 3)
    return {};
  auto owner = mlir::dyn_cast<mlir::DictionaryAttr>(record[0]);
  auto group = at(mlir::dyn_cast<mlir::ArrayAttr>(record[1]), reference[1]);
  if (!owner || !group || group.size() != 3)
    return {};
  auto path = owner.getAs<mlir::StringAttr>("path");
  auto row = at(mlir::dyn_cast<mlir::ArrayAttr>(group[2]), reference[2]);
  if (!path || !row || row.size() < 3)
    return {};
  auto operation = mlir::dyn_cast<mlir::StringAttr>(row[0]);
  if (!operation || operation.getValue() != expectedOperation)
    return {};
  auto definition = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(group[0]);
  if (!definition)
    return {};
  return {decodeAuthoredLocation(path, row[2]), definition,
          row.size() > 3 ? mlir::dyn_cast<mlir::StringAttr>(row[3]) : mlir::StringAttr()};
}

inline mlir::LocationAttr lookupAuthoredSiteLocation(
    mlir::ArrayAttr records, mlir::DenseI32ArrayAttr reference,
    mlir::StringRef expectedOperation) {
  return lookupAuthoredSite(records, reference, expectedOperation).location;
}

inline mlir::DictionaryAttr authoredSiteSpan(mlir::LocationAttr source) {
  auto range = mlir::dyn_cast_if_present<mlir::FileLineColRange>(source);
  if (!range)
    return {};
  mlir::Builder b(range.getContext());
  uint64_t line = range.getStartLine(), column = range.getStartColumn();
  uint64_t endLine = range.getEndLine(), endColumn = range.getEndColumn();
  if (std::pair(endLine, endColumn) <= std::pair(line, column)) {
    endLine = line;
    endColumn = column + 1;
  }
  return b.getDictionaryAttr({
      b.getNamedAttr("path", range.getFilename()),
      b.getNamedAttr("line", b.getI64IntegerAttr(line)),
      b.getNamedAttr("column", b.getI64IntegerAttr(column)),
      b.getNamedAttr("end_line", b.getI64IntegerAttr(endLine)),
      b.getNamedAttr("end_column", b.getI64IntegerAttr(endColumn))});
}

// A file owns one table. Each definition stores its common AST path prefix;
// each row stores the remainder and the line/column relative to that file.
inline mlir::ArrayAttr encodeAuthoredSites(mlir::DictionaryAttr owner,
                                          llvm::ArrayRef<AuthoredSite> sites) {
  mlir::Builder b(owner.getContext());
  llvm::MapVector<mlir::Attribute, llvm::SmallVector<const AuthoredSite *>>
      byDefinition;
  auto getSite = [](const AuthoredSite &site) {
    return site.occurrence.getAs<mlir::DictionaryAttr>("site");
  };
  auto getPath = [&](const AuthoredSite &site) {
    return getSite(site).getAs<mlir::ArrayAttr>("ast_path").getValue();
  };
  auto compactPath = [&](llvm::ArrayRef<mlir::Attribute> path) {
    llvm::SmallVector<mlir::Attribute> components;
    for (auto raw : path) {
      auto component = mlir::cast<mlir::DictionaryAttr>(raw);
      auto kind = component.getAs<mlir::StringAttr>("kind").getValue();
      components.push_back(component.get(kind == "field" ? "name" : "value"));
    }
    return b.getArrayAttr(components);
  };
  for (const AuthoredSite &site : sites)
    byDefinition[getSite(site).get("definition")].push_back(&site);

  llvm::SmallVector<mlir::Attribute> definitions;
  auto file = owner.getAs<mlir::StringAttr>("path");
  for (auto &[definition, entries] : byDefinition) {
    auto prefix = getPath(*entries.front());
    for (const auto *entry : entries) {
      auto path = getPath(*entry);
      size_t length = 0;
      while (length < std::min(prefix.size(), path.size()) &&
             prefix[length] == path[length])
        ++length;
      prefix = prefix.take_front(length);
    }
    llvm::SmallVector<mlir::Attribute> rows;
    for (const auto *entry : entries) {
      mlir::Attribute where = entry->location;
      if (auto range = mlir::dyn_cast<mlir::FileLineColRange>(where);
          range && range.getFilename() == file) {
        auto start = std::pair(range.getStartLine(), range.getStartColumn());
        auto end = std::pair(range.getEndLine(), range.getEndColumn());
        if (start < end)
          where = b.getDenseI64ArrayAttr({start.first, start.second,
                                          end.first, end.second});
        else
          where = b.getDenseI64ArrayAttr({start.first, start.second});
      }
      llvm::SmallVector<mlir::Attribute> row = {
          entry->operation, compactPath(getPath(*entry).drop_front(prefix.size())),
          where};
      if (entry->anchor)
        row.push_back(entry->anchor);
      if (auto expansion = entry->occurrence.getAs<mlir::ArrayAttr>("expansion");
          expansion && !expansion.empty())
        row.push_back(expansion);
      rows.push_back(b.getArrayAttr(row));
    }
    definitions.push_back(
        b.getArrayAttr({definition, compactPath(prefix), b.getArrayAttr(rows)}));
  }
  return b.getArrayAttr(definitions);
}

inline mlir::LogicalResult readAuthoredSites(
    mlir::DictionaryAttr owner, mlir::ArrayAttr groups,
    llvm::function_ref<mlir::LogicalResult(AuthoredSite)> visit,
    EmitError emitError) {
  mlir::Builder b(owner.getContext());
  auto path = owner.getAs<mlir::StringAttr>("path");
  if (!path)
    return emitError() << "source provenance requires a SourceOwner path";
  auto appendPath = [&](mlir::ArrayAttr components,
                        llvm::SmallVectorImpl<mlir::Attribute> &into) {
    for (auto raw : components) {
      mlir::StringRef kind = mlir::isa<mlir::StringAttr>(raw) ? "field" : "index";
      into.push_back(b.getDictionaryAttr({
          b.getNamedAttr("kind", b.getStringAttr(kind)),
          b.getNamedAttr(kind == "field" ? "name" : "value", raw)}));
    }
  };
  for (auto raw : groups) {
    auto group = mlir::dyn_cast<mlir::ArrayAttr>(raw);
    if (!group || group.size() != 3 ||
        !mlir::isa<mlir::FlatSymbolRefAttr>(group[0]) ||
        !mlir::isa<mlir::ArrayAttr>(group[1]) ||
        !mlir::isa<mlir::ArrayAttr>(group[2]))
      return emitError() << "invalid source provenance definition";
    llvm::SmallVector<mlir::Attribute> prefix;
    appendPath(mlir::cast<mlir::ArrayAttr>(group[1]), prefix);
    for (auto rawRow : mlir::cast<mlir::ArrayAttr>(group[2])) {
      auto row = mlir::dyn_cast<mlir::ArrayAttr>(rawRow);
      if (!row || row.size() < 3 || row.size() > 5 ||
          !mlir::isa<mlir::StringAttr>(row[0]) ||
          !mlir::isa<mlir::ArrayAttr>(row[1]))
        return emitError() << "invalid source provenance row";
      auto operation = mlir::cast<mlir::StringAttr>(row[0]);
      auto where = decodeAuthoredLocation(path, row[2]);
      if (!where)
        return emitError() << "invalid source provenance location";
      llvm::SmallVector<mlir::Attribute> components(prefix);
      appendPath(mlir::cast<mlir::ArrayAttr>(row[1]), components);
      auto placement = operation.getValue() == "ac.instance";
      auto control = operation.getValue() == "ac.control";
      unsigned next = 3;
      mlir::StringAttr anchor;
      if ((placement || control || operation.getValue() == "ac.rule") &&
          next < row.size())
        if ((anchor = mlir::dyn_cast<mlir::StringAttr>(row[next])))
          ++next;
      if (placement && !anchor)
        return emitError() << "source provenance placement has no identity";
      if (control && !anchor)
        return emitError() << "source control provenance has no Rule anchor";
      auto expansion = b.getArrayAttr({});
      if (next < row.size())
        expansion = mlir::dyn_cast<mlir::ArrayAttr>(row[next++]);
      if (!expansion || next != row.size())
        return emitError() << "invalid source provenance expansion";
      auto occurrence = b.getDictionaryAttr({
          b.getNamedAttr("expansion", expansion),
          b.getNamedAttr("site", b.getDictionaryAttr({
              b.getNamedAttr("definition", group[0]),
              b.getNamedAttr("ast_path", b.getArrayAttr(components))}))});
      if (mlir::failed(verifyOccurrence(occurrence, emitError)) ||
          mlir::failed(visit({operation, occurrence, where, anchor})))
        return mlir::failure();
    }
  }
  return mlir::success();
}

// One decoded authored site plus the reference that names it. The reference is
// the `[owner-record, definition-group, row]` triple an operation stores in its
// authored-site attribute, so a consumer can map a stored reference back to the
// site it denotes without re-walking the encoding.
struct AuthoredSiteRecord {
  std::array<int32_t, 3> reference;
  mlir::DictionaryAttr owner;
  AuthoredSite site;
};

// Decodes one owner's `ac.source_sites` rows exactly once. The debug sidecar, the
// source map, backend diagnostics and the physical-fault metadata all read the
// same table; before this type existed each of them walked the encoding with its
// own loop, so a schema change had to be applied in every copy.
//
// References are numbered `{0, definition-group, row}`, which is the form an
// operation stores when the table belongs to a single unit.
class AuthoredSiteTable {
public:
  static mlir::LogicalResult read(mlir::DictionaryAttr owner,
                                  mlir::ArrayAttr groups,
                                  AuthoredSiteTable &table,
                                  EmitError emitError) {
    table.rows.clear();
    table.byReference.clear();
    if (!groups)
      return mlir::success();
    for (auto [groupIndex, group] : llvm::enumerate(groups)) {
      int32_t row = 0;
      if (mlir::failed(readAuthoredSites(
              owner, mlir::ArrayAttr::get(owner.getContext(), {group}),
              [&](AuthoredSite site) -> mlir::LogicalResult {
                std::array<int32_t, 3> reference{
                    0, static_cast<int32_t>(groupIndex), row++};
                table.byReference.try_emplace(reference, table.rows.size());
                table.rows.push_back({reference, owner, site});
                return mlir::success();
              },
              emitError)))
        return mlir::failure();
    }
    return mlir::success();
  }

  llvm::ArrayRef<AuthoredSiteRecord> records() const { return rows; }

  // The site a stored reference denotes, or null when the reference is dangling.
  const AuthoredSiteRecord *lookup(mlir::DenseI32ArrayAttr reference) const {
    if (!reference || reference.size() != 3)
      return nullptr;
    auto found = byReference.find({reference[0], reference[1], reference[2]});
    return found == byReference.end() ? nullptr : &rows[found->second];
  }

  // The anchored site of `operation` for one definition, which is how the
  // source map and the fault metadata recover an instance placement or a Rule
  // without trusting an `ac.origin` the lowering synthesized.
  const AuthoredSiteRecord *findAnchored(mlir::FlatSymbolRefAttr definition,
                                         mlir::StringRef operation,
                                         mlir::StringAttr anchor) const {
    if (!definition || !anchor)
      return nullptr;
    for (const AuthoredSiteRecord &row : rows) {
      if (row.site.operation.getValue() != operation || row.site.anchor != anchor)
        continue;
      auto site = row.site.occurrence.getAs<mlir::DictionaryAttr>("site");
      if (site && site.getAs<mlir::FlatSymbolRefAttr>("definition") == definition)
        return &row;
    }
    return nullptr;
  }

private:
  llvm::SmallVector<AuthoredSiteRecord> rows;
  std::map<std::array<int32_t, 3>, size_t> byReference;
};

// The verified authored span an operation carries, as a location. `ac.location`
// is the authored form; `location` is the form a registered check keeps. The
// span is validated first, so a malformed span falls through instead of becoming
// a diagnostic location the exporter would have rejected.
inline std::optional<mlir::Location>
authoredSpanLocation(mlir::Operation *operation) {
  auto span = operation->getAttrOfType<mlir::DictionaryAttr>("ac.location");
  if (!span)
    span = operation->getAttrOfType<mlir::DictionaryAttr>("location");
  if (!span)
    return std::nullopt;
  if (mlir::failed(
          verifySourceSpan(span, [&] { return operation->emitOpError(); })))
    return std::nullopt;
  auto path = span.getAs<mlir::StringAttr>("path");
  auto get = [&](mlir::StringRef name) -> std::optional<uint64_t> {
    if (auto value = span.getAs<mlir::IntegerAttr>(name))
      return value.getValue().getZExtValue();
    return std::nullopt;
  };
  auto line = get("line"), column = get("column");
  auto endLine = get("end_line"), endColumn = get("end_column");
  if (!path || !line || !column || !endLine || !endColumn)
    return std::nullopt;
  return mlir::FileLineColRange::get(path, *line, *column, *endLine, *endColumn);
}

// How far the position chain may descend. The consumers differ only in this
// bundle, so the mechanism below is shared and a change cannot silently apply to
// one producer and not the others.
struct PositionPolicy {
  // The authored operation a source-site reference must resolve to, computed by
  // the caller that knows the carrier types.
  mlir::StringRef expectedOperation = "";
  // Consult the operation's explicit authored-site reference.
  bool consultSourceSite = true;
  // Consult a control carrier's reference, which resolves to an `ac.control` row.
  bool consultControlSite = true;
  // Descend to the verified `ac.location` span.
  bool useAuthoredSpan = true;
  // Descend to the operation's own location. The parsed artifact's coordinates
  // are never a source position, so they yield no location.
  bool useOperationLocation = true;
};

// The position one consumer may report, resolving in the order every producer
// agrees on: explicit reference, an optional caller step, authored span, then
// the operation's own reportable location. `between` lets a consumer insert its
// own lookup (the fault metadata recovers an instance placement there) without
// forking the chain.
inline mlir::Location positionOf(
    mlir::Operation *operation, mlir::ArrayAttr sites, mlir::Location artifact,
    const PositionPolicy &policy,
    llvm::function_ref<std::optional<mlir::Location>()> between = {}) {
  auto *context = operation->getContext();
  if (policy.consultSourceSite && !policy.expectedOperation.empty())
    if (auto reference = authoredSiteReference(operation))
      if (auto location = lookupAuthoredSiteLocation(
              sites, reference, policy.expectedOperation))
        return location;
  if (policy.consultControlSite)
    if (auto reference =
            operation->getAttrOfType<mlir::DenseI32ArrayAttr>(controlSiteReferenceAttr))
      if (auto location = lookupAuthoredSiteLocation(sites, reference, "ac.control"))
        return location;
  if (between)
    if (auto location = between())
      return *location;
  if (policy.useAuthoredSpan)
    if (auto location = authoredSpanLocation(operation))
      return *location;
  if (policy.useOperationLocation)
    return reportableSourceLocation(operation->getLoc(), artifact);
  return mlir::UnknownLoc::get(context);
}

} // namespace acir::ac::detail

#endif
