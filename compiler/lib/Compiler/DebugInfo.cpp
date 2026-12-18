#include "DebugInfo.h"
#include "DebugInfoDetail.h"
#include "ArtifactDigest.h"

#include "Dialect/ACIR/SourceProvenance.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "pycircuit/Dialect/ACIR/ACIROps.h"
#include "pycircuit/Dialect/ACIR/ACIRTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/JSON.h"

#include <algorithm>
#include <charconv>
#include <functional>
#include <limits>
#include <map>
#include <set>

using namespace mlir;

namespace acir::compiler {
namespace {

struct SourceRow {
  std::string package, path;
};
struct ACIRIdentity {
  uint32_t source, operation;
};
struct OperationRow {
  uint32_t id;
  std::optional<uint32_t> source;
  std::string operation;
  enum class LocationKind { Missing, Text, Null } locationKind;
  std::string location;
  std::optional<std::string> occurrence;
  std::optional<uint32_t> authoredSiteRef;
  SmallVector<ACIRIdentity> acirOrigins;
};
struct TargetSegment {
  std::string kind;
  std::optional<std::string> name;
  std::optional<uint32_t> index;
};
struct StaticRow {
  uint32_t operation;
  uint32_t source;
  std::string target, origin, location;
  SmallVector<TargetSegment> targetPath;
};
struct AuthoredRow {
  uint32_t id = 0, source = 0;
  std::string operation, origin, location;
  std::optional<std::string> anchor;
  std::array<int32_t, 3> reference{};
};
struct Document {
  std::string stage;
  SmallVector<SourceRow> sources;
  SmallVector<OperationRow> operations;
  SmallVector<StaticRow> statics;
  SmallVector<AuthoredRow> authored;
  std::map<std::array<int32_t, 3>, uint32_t> authoredReferences;
};

bool byteLess(StringRef lhs, StringRef rhs) {
  return std::lexicographical_compare(
      lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), [](char a, char b) {
        return static_cast<unsigned char>(a) < static_cast<unsigned char>(b);
      });
}

unsigned targetKindRank(StringRef kind) {
  return llvm::StringSwitch<unsigned>(kind)
      .Case("attribute", 0)
      .Case("property", 1)
      .Case("field", 2)
      .Case("operand", 3)
      .Case("result", 4)
      .Case("region", 5)
      .Case("block", 6)
      .Case("argument", 7)
      .Case("element", 8)
      .Default(9);
}

bool targetLess(ArrayRef<TargetSegment> left, ArrayRef<TargetSegment> right) {
  for (size_t index = 0, end = std::min(left.size(), right.size()); index < end;
       ++index) {
    const auto &lhs = left[index];
    const auto &rhs = right[index];
    unsigned lhsKind = targetKindRank(lhs.kind);
    unsigned rhsKind = targetKindRank(rhs.kind);
    if (lhsKind != rhsKind)
      return lhsKind < rhsKind;
    if (lhs.name != rhs.name) {
      if (!lhs.name || !rhs.name)
        return !lhs.name;
      return byteLess(*lhs.name, *rhs.name);
    }
    if (lhs.index != rhs.index)
      return lhs.index.value_or(0) < rhs.index.value_or(0);
  }
  return left.size() < right.size();
}

void stringJSON(raw_ostream &out, StringRef value) {
  static constexpr char hex[] = "0123456789ABCDEF";
  out << '"';
  for (unsigned char c : value.bytes()) {
    switch (c) {
    case '"':
      out << "\\\"";
      break;
    case '\\':
      out << "\\\\";
      break;
    case '\b':
      out << "\\b";
      break;
    case '\t':
      out << "\\t";
      break;
    case '\n':
      out << "\\n";
      break;
    case '\f':
      out << "\\f";
      break;
    case '\r':
      out << "\\r";
      break;
    default:
      if (c < 0x20)
        out << "\\u00" << hex[c >> 4] << hex[c & 15];
      else
        out << static_cast<char>(c);
    }
  }
  out << '"';
}

FailureOr<uint64_t> unsignedValue(IntegerAttr value, StringRef what,
                                  ac::detail::EmitError error) {
  if (!value || isa<BoolAttr>(value) || value.getValue().isNegative() ||
      value.getValue().getActiveBits() > 64)
    return error() << what << " must be a u64";
  return value.getValue().getZExtValue();
}

FailureOr<std::string> siteJSON(DictionaryAttr site,
                                ac::detail::EmitError error) {
  auto definition =
      site ? site.getAs<FlatSymbolRefAttr>("definition") : FlatSymbolRefAttr();
  auto path = site ? site.getAs<ArrayAttr>("ast_path") : ArrayAttr();
  if (!site || site.size() != 2 || !definition || !path)
    return error() << "debug occurrence has an invalid site";
  std::string text;
  llvm::raw_string_ostream out(text);
  out << "{\"ast_path\":[";
  for (auto [index, raw] : llvm::enumerate(path)) {
    if (index)
      out << ',';
    auto part = dyn_cast<DictionaryAttr>(raw);
    auto kind = part ? part.getAs<StringAttr>("kind") : StringAttr();
    if (!part || !kind)
      return error() << "debug occurrence has an invalid ast_path";
    if (kind.getValue() == "field" && part.size() == 2) {
      auto name = part.getAs<StringAttr>("name");
      if (!name || name.getValue().empty())
        return error() << "debug field path requires a name";
      out << "{\"kind\":\"field\",\"name\":";
      stringJSON(out, name.getValue());
      out << '}';
    } else if (kind.getValue() == "index" && part.size() == 2) {
      auto value = unsignedValue(part.getAs<IntegerAttr>("value"),
                                 "debug path index", error);
      if (failed(value))
        return failure();
      out << "{\"kind\":\"index\",\"value\":" << *value << '}';
    } else
      return error() << "debug occurrence has an invalid path component";
  }
  out << "],\"definition\":";
  stringJSON(out, (Twine("@") + definition.getValue()).str());
  out << '}';
  out.flush();
  return text;
}

FailureOr<std::string> occurrenceJSON(DictionaryAttr occurrence,
                                      ac::detail::EmitError error) {
  auto site =
      occurrence ? occurrence.getAs<DictionaryAttr>("site") : DictionaryAttr();
  auto expansion =
      occurrence ? occurrence.getAs<ArrayAttr>("expansion") : ArrayAttr();
  if (!occurrence || occurrence.size() != 2 || !site || !expansion)
    return error() << "debug occurrence must contain site and expansion";
  auto root = siteJSON(site, error);
  if (failed(root))
    return failure();
  std::string text;
  llvm::raw_string_ostream out(text);
  out << "{\"expansion\":[";
  for (auto [index, raw] : llvm::enumerate(expansion)) {
    if (index)
      out << ',';
    auto frame = dyn_cast<DictionaryAttr>(raw);
    auto kind = frame ? frame.getAs<StringAttr>("kind") : StringAttr();
    auto nested = frame ? siteJSON(frame.getAs<DictionaryAttr>("site"), error)
                        : FailureOr<std::string>(failure());
    if (!frame || !kind || failed(nested))
      return error() << "invalid debug expansion frame";
    if (kind.getValue() == "call") {
      auto callee = frame.getAs<FlatSymbolRefAttr>("callee");
      if (!callee || frame.size() != 3)
        return error() << "invalid debug call frame";
      out << "{\"callee\":";
      stringJSON(out, (Twine("@") + callee.getValue()).str());
      out << ",\"kind\":\"call\",\"site\":" << *nested << '}';
    } else if (kind.getValue() == "iteration") {
      auto ordinal = unsignedValue(frame.getAs<IntegerAttr>("ordinal"),
                                   "debug iteration ordinal", error);
      if (failed(ordinal) || (frame.size() != 3 && frame.size() != 4))
        return error() << "invalid debug iteration frame";
      out << "{\"kind\":\"iteration\",\"ordinal\":\"" << *ordinal
          << "\",\"site\":" << *nested << '}';
    } else
      return error() << "unknown debug expansion kind";
  }
  out << "],\"site\":" << *root << '}';
  out.flush();
  return text;
}

FailureOr<std::string> spanJSON(DictionaryAttr span,
                                ac::detail::EmitError error) {
  if (failed(ac::detail::verifySourceSpan(span, error)))
    return failure();
  auto path = span.getAs<StringAttr>("path");
  auto get = [&](StringRef name) -> FailureOr<uint64_t> {
    return unsignedValue(span.getAs<IntegerAttr>(name), name, error);
  };
  auto column = get("column"), endColumn = get("end_column"),
       endLine = get("end_line"), line = get("line");
  if (failed(column) || failed(endColumn) || failed(endLine) || failed(line))
    return failure();
  std::string text;
  llvm::raw_string_ostream out(text);
  out << "{\"column\":" << *column << ",\"end_column\":" << *endColumn
      << ",\"end_line\":" << *endLine << ",\"line\":" << *line << ",\"path\":";
  stringJSON(out, path.getValue());
  out << '}';
  out.flush();
  return text;
}

FailureOr<OperationRow::LocationKind>
locationJSON(Location location, std::string &text,
             ac::detail::EmitError error) {
  if (isa<UnknownLoc>(location))
    return OperationRow::LocationKind::Missing;
  if (!isa<FileLineColLoc, FileLineColRange>(location))
    return OperationRow::LocationKind::Null;
  llvm::raw_string_ostream out(text);
  location.print(out);
  out.flush();
  auto parsed = dyn_cast_or_null<LocationAttr>(
      parseAttribute(text, location.getContext()));
  if (!parsed || Location(parsed) != location) {
    error() << "debug location is not canonical";
    return failure();
  }
  return OperationRow::LocationKind::Text;
}

FailureOr<SmallVector<SourceRow>> sources(ModuleOp module,
                                          std::optional<DictionaryAttr> one,
                                          ac::detail::EmitError error) {
  SmallVector<SourceRow> result;
  auto append = [&](DictionaryAttr owner) -> LogicalResult {
    if (failed(ac::detail::verifySourceOwner(owner, error)))
      return failure();
    result.push_back({owner.getAs<StringAttr>("package").getValue().str(),
                      owner.getAs<StringAttr>("path").getValue().str()});
    return success();
  };
  if (one) {
    if (failed(append(*one)))
      return failure();
  } else {
    auto inventory = module->getAttrOfType<ArrayAttr>("ac.source_units");
    if (!inventory || inventory.empty())
      return error() << "debug requires ac.source_units";
    for (Attribute raw : inventory)
      if (failed(append(dyn_cast<DictionaryAttr>(raw))))
        return failure();
  }
  for (size_t i = 1; i < result.size(); ++i)
    if (!byteLess(result[i - 1].package, result[i].package) &&
        (result[i - 1].package != result[i].package ||
         !byteLess(result[i - 1].path, result[i].path)))
      return error() << "debug sources must be sorted and unique";
  return result;
}

std::optional<uint32_t> sourceIndex(DictionaryAttr owner,
                                    ArrayRef<SourceRow> rows) {
  if (!owner)
    return std::nullopt;
  auto package = owner.getAs<StringAttr>("package"),
       path = owner.getAs<StringAttr>("path");
  if (!package || !path)
    return std::nullopt;
  for (auto [index, row] : llvm::enumerate(rows))
    if (row.package == package.getValue() && row.path == path.getValue())
      return index;
  return std::nullopt;
}

FailureOr<SmallVector<AuthoredRow>>
authoredRows(ModuleOp module, ArrayRef<SourceRow> sourceRows,
             std::optional<DictionaryAttr> singleOwner,
             std::map<std::array<int32_t, 3>, uint32_t> &references,
             ac::detail::EmitError error) {
  SmallVector<AuthoredRow> rows;
  auto records = module->getAttrOfType<ArrayAttr>(ac::detail::sourceSitesAttr);
  if (!records)
    return rows;
  if (singleOwner) {
    for (auto [groupIndex, group] : llvm::enumerate(records)) {
      uint32_t rowIndex = 0;
      if (failed(ac::detail::readAuthoredSites(
              *singleOwner, ArrayAttr::get(module.getContext(), {group}),
              [&](ac::detail::AuthoredSite site) -> LogicalResult {
                auto origin = occurrenceJSON(site.occurrence, error);
                auto span = spanJSON(
                    ac::detail::authoredSiteSpan(site.location), error);
                if (failed(origin) || failed(span))
                  return failure();
                rows.push_back({0,
                                0,
                                site.operation.getValue().str(),
                                *origin,
                                *span,
                                site.anchor ? std::optional<std::string>(
                                                  site.anchor.getValue().str())
                                            : std::nullopt,
                                {0, static_cast<int32_t>(groupIndex),
                                 static_cast<int32_t>(rowIndex++)}});
                return success();
              },
              error)))
        return failure();
    }
  } else {
    for (auto [fileIndex, raw] : llvm::enumerate(records)) {
      auto record = dyn_cast<ArrayAttr>(raw);
      auto owner = record && record.size() == 3
                       ? dyn_cast<DictionaryAttr>(record[0])
                       : DictionaryAttr();
      auto groups = record && record.size() == 3
                        ? dyn_cast<ArrayAttr>(record[1])
                        : ArrayAttr();
      auto source = sourceIndex(owner, sourceRows);
      if (!owner || !groups || !source)
        return error() << "debug authored site has an unknown owner";
      for (auto [groupIndex, group] : llvm::enumerate(groups)) {
        uint32_t rowIndex = 0;
        if (failed(ac::detail::readAuthoredSites(
                owner, ArrayAttr::get(module.getContext(), {group}),
                [&](ac::detail::AuthoredSite site) -> LogicalResult {
                  auto origin = occurrenceJSON(site.occurrence, error);
                  auto span = spanJSON(
                      ac::detail::authoredSiteSpan(site.location), error);
                  if (failed(origin) || failed(span))
                    return failure();
                  rows.push_back({0,
                                  *source,
                                  site.operation.getValue().str(),
                                  *origin,
                                  *span,
                                  site.anchor
                                      ? std::optional<std::string>(
                                            site.anchor.getValue().str())
                                      : std::nullopt,
                                  {static_cast<int32_t>(fileIndex),
                                   static_cast<int32_t>(groupIndex),
                                   static_cast<int32_t>(rowIndex++)}});
                  return success();
                },
                error)))
          return failure();
      }
    }
  }
  auto compare = [](const AuthoredRow &a, const AuthoredRow &b) {
    if (a.source != b.source)
      return a.source < b.source ? -1 : 1;
    if (a.operation != b.operation)
      return byteLess(a.operation, b.operation) ? -1 : 1;
    if (bool(a.anchor) != bool(b.anchor))
      return a.anchor ? 1 : -1;
    if (a.anchor != b.anchor)
      return byteLess(a.anchor.value_or(""), b.anchor.value_or("")) ? -1 : 1;
    if (a.location != b.location)
      return byteLess(a.location, b.location) ? -1 : 1;
    if (a.origin != b.origin)
      return byteLess(a.origin, b.origin) ? -1 : 1;
    return 0;
  };
  llvm::sort(rows,
             [&](const auto &a, const auto &b) { return compare(a, b) < 0; });
  SmallVector<AuthoredRow> unique;
  for (AuthoredRow &row : rows) {
    if (unique.empty() || compare(unique.back(), row) != 0) {
      row.id = unique.size();
      unique.push_back(row);
    }
    references.try_emplace(row.reference, unique.back().id);
  }
  return unique;
}

std::string targetJSON(ArrayRef<TargetSegment> target) {
  std::string text;
  llvm::raw_string_ostream out(text);
  out << '[';
  for (auto [ordinal, segment] : llvm::enumerate(target)) {
    if (ordinal)
      out << ',';
    out << '{';
    if (segment.name) {
      out << "\"kind\":";
      stringJSON(out, segment.kind);
      out << ",\"name\":";
      stringJSON(out, *segment.name);
    } else {
      out << "\"index\":" << *segment.index << ",\"kind\":";
      stringJSON(out, segment.kind);
    }
    out << '}';
  }
  out << ']';
  out.flush();
  return text;
}

LogicalResult collectStaticExpressions(Operation *operation,
                                       uint32_t operationID, uint32_t source,
                                       SmallVectorImpl<StaticRow> &rows,
                                       ac::detail::EmitError error) {
  SmallVector<TargetSegment> target;
  std::function<LogicalResult(Attribute)> attribute;
  std::function<LogicalResult(Type)> type;
  auto append = [&](TargetSegment segment, auto &&visit, auto value) {
    target.push_back(std::move(segment));
    LogicalResult result = visit(value);
    target.pop_back();
    return result;
  };
  attribute = [&](Attribute value) -> LogicalResult {
    if (!value)
      return success();
    if (auto expression = dyn_cast<ac::StaticExprAttr>(value)) {
      auto tree = expression.getTree();
      auto origin = tree.getAs<DictionaryAttr>("origin");
      auto location = tree.getAs<DictionaryAttr>("location");
      if (origin || location) {
        if (!origin || !location)
          return error() << "StaticExpr source metadata is incomplete";
        auto originText = occurrenceJSON(origin, error);
        auto locationText = spanJSON(location, error);
        if (failed(originText) || failed(locationText))
          return failure();
        rows.push_back({operationID, source, targetJSON(target), *originText,
                        *locationText, target});
      }
      for (NamedAttribute field : tree)
        if (field.getName() != "origin" && field.getName() != "location" &&
            failed(append({"field", field.getName().str(), std::nullopt},
                          attribute, field.getValue())))
          return failure();
      return success();
    }
    if (auto dictionary = dyn_cast<DictionaryAttr>(value)) {
      for (NamedAttribute field : dictionary)
        if (failed(append({"field", field.getName().str(), std::nullopt},
                          attribute, field.getValue())))
          return failure();
      return success();
    }
    if (auto array = dyn_cast<ArrayAttr>(value)) {
      for (auto [index, element] : llvm::enumerate(array))
        if (failed(append({"element", std::nullopt, uint32_t(index)}, attribute,
                          element)))
          return failure();
      return success();
    }
    if (auto typed = dyn_cast<TypeAttr>(value))
      return type(typed.getValue());
    uint32_t index = 0;
    LogicalResult result = success();
    value.walkImmediateSubElements(
        [&](Attribute child) {
          if (succeeded(result))
            result =
                append({"element", std::nullopt, index++}, attribute, child);
        },
        [&](Type child) {
          if (succeeded(result))
            result = append({"element", std::nullopt, index++}, type, child);
        });
    return result;
  };
  type = [&](Type value) -> LogicalResult {
    if (!value)
      return success();
    if (auto bits = dyn_cast<ac::BitsType>(value))
      return append({"field", "width", std::nullopt}, attribute,
                    bits.getWidthSpec());
    uint32_t index = 0;
    LogicalResult result = success();
    value.walkImmediateSubElements(
        [&](Attribute child) {
          if (succeeded(result))
            result =
                append({"element", std::nullopt, index++}, attribute, child);
        },
        [&](Type child) {
          if (succeeded(result))
            result = append({"element", std::nullopt, index++}, type, child);
        });
    return result;
  };
  for (NamedAttribute named : operation->getDiscardableAttrDictionary())
    if (failed(append({"attribute", named.getName().str(), std::nullopt},
                      attribute, named.getValue())))
      return failure();
  if (Attribute properties = operation->getPropertiesAsAttribute()) {
    auto dictionary = dyn_cast<DictionaryAttr>(properties);
    if (dictionary)
      for (NamedAttribute named : dictionary)
        if (failed(append({"property", named.getName().str(), std::nullopt},
                          attribute, named.getValue())))
          return failure();
  }
  for (auto [index, value] : llvm::enumerate(operation->getOperandTypes()))
    if (failed(append({"operand", std::nullopt, uint32_t(index)}, type, value)))
      return failure();
  for (auto [index, value] : llvm::enumerate(operation->getResultTypes()))
    if (failed(append({"result", std::nullopt, uint32_t(index)}, type, value)))
      return failure();
  for (auto [regionIndex, region] : llvm::enumerate(operation->getRegions())) {
    target.push_back({"region", std::nullopt, uint32_t(regionIndex)});
    for (auto [blockIndex, block] : llvm::enumerate(region)) {
      target.push_back({"block", std::nullopt, uint32_t(blockIndex)});
      for (auto [argumentIndex, value] :
           llvm::enumerate(block.getArgumentTypes()))
        if (failed(append({"argument", std::nullopt, uint32_t(argumentIndex)},
                          type, value)))
          return failure();
      target.pop_back();
    }
    target.pop_back();
  }
  return success();
}

std::string serialize(const Document &doc) {
  std::string text;
  llvm::raw_string_ostream out(text);
  out << "{\"kind\":\"pycircuit-debug-info\",\"records\":[";
  bool first = true;
  auto comma = [&] {
    if (!first)
      out << ',';
    first = false;
  };
  for (const auto &r : doc.operations) {
    comma();
    out << '{';
    bool field = false;
    auto separator = [&] {
      if (field)
        out << ',';
      field = true;
    };
    if (doc.stage == "gfir") {
      separator();
      out << "\"acir_origins\":[";
      for (auto [index, origin] : llvm::enumerate(r.acirOrigins)) {
        if (index)
          out << ',';
        out << "{\"operation_id\":" << origin.operation
            << ",\"source\":" << origin.source << '}';
      }
      out << ']';
    }
    if (r.authoredSiteRef) {
      separator();
      out << "\"authored_site_ref\":" << *r.authoredSiteRef;
    }
    if (r.locationKind == OperationRow::LocationKind::Text) {
      separator();
      out << "\"mlir_location\":";
      stringJSON(out, r.location);
    } else if (r.locationKind == OperationRow::LocationKind::Null) {
      separator();
      out << "\"mlir_location\":null";
    }
    if (r.occurrence) {
      separator();
      out << "\"occurrence\":" << *r.occurrence;
    }
    separator();
    out << "\"operation\":";
    stringJSON(out, r.operation);
    out << ",\"operation_id\":" << r.id
        << ",\"record_kind\":\"operation\",\"source\":";
    if (r.source)
      out << *r.source;
    else
      out << "null";
    out << '}';
  }
  for (const auto &r : doc.statics) {
    comma();
    out << "{\"location_dict\":" << r.location
        << ",\"operation_id\":" << r.operation << ",\"origin\":" << r.origin
        << ",\"record_kind\":\"static_expr\",\"source\":" << r.source
        << ",\"target\":" << r.target << '}';
  }
  for (const auto &r : doc.authored) {
    comma();
    out << '{';
    if (r.anchor) {
      out << "\"anchor\":";
      stringJSON(out, *r.anchor);
      out << ',';
    }
    out << "\"authored_site_id\":" << r.id
        << ",\"location_dict\":" << r.location << ",\"operation\":";
    stringJSON(out, r.operation);
    out << ",\"origin\":" << r.origin
        << ",\"record_kind\":\"authored_site\",\"source\":" << r.source << '}';
  }
  out << "],\"sources\":[";
  for (auto [index, source] : llvm::enumerate(doc.sources)) {
    if (index)
      out << ',';
    out << "{\"package\":";
    stringJSON(out, source.package);
    out << ",\"path\":";
    stringJSON(out, source.path);
    out << '}';
  }
  out << "],\"stage\":";
  stringJSON(out, doc.stage);
  out << "}\n";
  out.flush();
  return text;
}

FailureOr<Document> collect(
    ModuleOp module, StringRef stage, std::optional<DictionaryAttr> owner,
    ArrayRef<SourceACIRDebugIdentityRange> acirIdentities,
    llvm::function_ref<bool(Operation *, StringRef)> gfirSiteMatches,
    ac::detail::EmitError error) {
  Document doc;
  doc.stage = stage.str();
  auto sourceRows = sources(module, owner, error);
  if (failed(sourceRows))
    return failure();
  doc.sources = std::move(*sourceRows);
  auto authored =
      authoredRows(module, doc.sources, owner, doc.authoredReferences, error);
  if (failed(authored))
    return failure();
  doc.authored = std::move(*authored);
  SmallVector<std::optional<uint64_t>> acirOperationCounts(doc.sources.size());
  if (stage == "gfir") {
    for (const auto &identity : acirIdentities) {
      if (failed(ac::detail::verifySourceOwner(identity.owner, error)))
        return failure();
      auto source = sourceIndex(identity.owner, doc.sources);
      if (!source || acirOperationCounts[*source])
        return error()
               << "GFIR debug ACIR identity inventory does not match sources";
      acirOperationCounts[*source] = identity.operationCount;
    }
    if (llvm::any_of(acirOperationCounts,
                     [](const auto &count) { return !count; }))
      return error() << "GFIR debug requires an ACIR identity inventory for "
                        "every source";
  }
  uint64_t next = 0;
  auto walked =
      module.walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
        if (next > std::numeric_limits<uint32_t>::max())
          return WalkResult::interrupt();
        if (stage == "acir") {
          auto identity = op->getAttrOfType<IntegerAttr>("ac.debug_operation_id");
          auto value = unsignedValue(identity, "ACIR debug operation ID", error);
          if (!identity || failed(value) || *value != next)
            return WalkResult::interrupt();
        }
        DictionaryAttr opOwner;
        if (stage == "acir") {
          if (op->getName().getStringRef() == "ac.source.module")
            opOwner = op->getAttrOfType<DictionaryAttr>("source_owner");
        } else if (stage == "gfir") {
          auto a = op->getAttrOfType<DictionaryAttr>("source_owner"),
               b = op->getAttrOfType<DictionaryAttr>("ac.source_owner");
          if (a && b && a != b)
            return WalkResult::interrupt();
          opOwner = a ? a : b;
        } else {
          auto a = op->getAttrOfType<DictionaryAttr>("source_owner");
          auto b = op->getAttrOfType<DictionaryAttr>("ac.source_owner");
          if (a && b && a != b)
            return WalkResult::interrupt();
          if (isa<ac::ModuleOp>(op))
            opOwner = a;
          else if (isa<ac::StructOp, ac::EnumOp>(op))
            opOwner = b;
        }
        if (opOwner && failed(ac::detail::verifySourceOwner(opOwner, error)))
          return WalkResult::interrupt();
        auto source = sourceIndex(opOwner, doc.sources);
        if (opOwner && !source && stage != "acir")
          return WalkResult::interrupt();
        OperationRow row{static_cast<uint32_t>(next++), source,
                         op->getName().getStringRef().str()};
        auto locationKind = locationJSON(op->getLoc(), row.location, error);
        if (failed(locationKind))
          return WalkResult::interrupt();
        row.locationKind = *locationKind;
        if (stage == "gfir") {
          Attribute rawOrigins = op->getAttr("ac.debug_origins");
          auto origins = dyn_cast_or_null<ArrayAttr>(rawOrigins);
          if (rawOrigins && !origins) {
            error() << "ac.debug_origins must be an array";
            return WalkResult::interrupt();
          }
          if (origins)
            for (Attribute raw : origins) {
              auto origin = dyn_cast<DictionaryAttr>(raw);
              auto originOwner = origin ? origin.getAs<DictionaryAttr>("owner")
                                        : DictionaryAttr();
              auto originID = origin ? origin.getAs<IntegerAttr>("operation_id")
                                     : IntegerAttr();
              auto originSource = sourceIndex(originOwner, doc.sources);
              auto id =
                  unsignedValue(originID, "ACIR debug operation ID", error);
              if (!origin || origin.size() != 2 || !originSource ||
                  failed(id) || *id > UINT32_MAX ||
                  *id >= *acirOperationCounts[*originSource])
                return WalkResult::interrupt();
              row.acirOrigins.push_back(
                  {*originSource, static_cast<uint32_t>(*id)});
            }
          llvm::sort(row.acirOrigins, [](const auto &a, const auto &b) {
            return std::tie(a.source, a.operation) <
                   std::tie(b.source, b.operation);
          });
          if (std::adjacent_find(
                  row.acirOrigins.begin(), row.acirOrigins.end(),
                  [](const auto &a, const auto &b) {
                    return a.source == b.source && a.operation == b.operation;
                  }) != row.acirOrigins.end()) {
            error() << "GFIR debug operation repeats an ACIR origin";
            return WalkResult::interrupt();
          }
        }
        if (stage == "hwir") {
          auto a = op->getAttrOfType<DictionaryAttr>("ac.origin"),
               b = op->getAttrOfType<DictionaryAttr>("occurrence");
          if (a && b && a != b)
            return WalkResult::interrupt();
          if (auto occurrence = a ? a : b) {
            auto json = occurrenceJSON(occurrence, error);
            if (failed(json))
              return WalkResult::interrupt();
            row.occurrence = *json;
          }
        }
        if (stage == "gfir" || stage == "hwir") {
          auto sourceSite = op->getAttrOfType<DenseI32ArrayAttr>(
              stage == "gfir" ? "source_site" : "ac.source_site");
          auto controlSite =
              op->getAttrOfType<DenseI32ArrayAttr>("ac.control_site");
          if (sourceSite && controlSite)
            return WalkResult::interrupt();
          auto ref = sourceSite ? sourceSite : controlSite;
          if (ref && ref.size() == 3) {
            std::array<int32_t, 3> key{ref[0], ref[1], ref[2]};
            auto found = doc.authoredReferences.find(key);
            if (found == doc.authoredReferences.end())
              return WalkResult::interrupt();
            const AuthoredRow &authored = doc.authored[found->second];
            if (sourceSite) {
              bool matches =
                  (isa<ac::SourceExpectOp>(op) &&
                   authored.operation == "ac.expect") ||
                  (isa<ac::SourceObserveOp>(op) &&
                   authored.operation == "ac.observe");
              if (stage == "gfir")
                matches = gfirSiteMatches(op, authored.operation);
              if (!matches)
                return WalkResult::interrupt();
            }
            if (controlSite && authored.operation != "ac.control")
              return WalkResult::interrupt();
            row.authoredSiteRef = found->second;
          } else if (ref)
            return WalkResult::interrupt();
        }
        if (stage == "acir" &&
            failed(collectStaticExpressions(op, row.id, source.value_or(0),
                                            doc.statics, error)))
          return WalkResult::interrupt();
        doc.operations.push_back(std::move(row));
        return WalkResult::advance();
      });
  if (walked.wasInterrupted())
    return error() << "debug operation collection failed";
  llvm::sort(doc.statics, [](const StaticRow &left, const StaticRow &right) {
    if (left.operation != right.operation)
      return left.operation < right.operation;
    return targetLess(left.targetPath, right.targetPath);
  });
  for (size_t index = 1; index < doc.statics.size(); ++index)
    if (doc.statics[index - 1].operation == doc.statics[index].operation &&
        doc.statics[index - 1].target == doc.statics[index].target)
      return error() << "debug StaticExpr target is not unique";
  return doc;
}

bool exactFields(const llvm::json::Object &object,
                 std::initializer_list<StringRef> required,
                 std::initializer_list<StringRef> optional = {}) {
  size_t count = required.size();
  for (StringRef name : required)
    if (!object.get(name))
      return false;
  for (StringRef name : optional)
    if (object.get(name))
      ++count;
  return object.size() == count;
}

FailureOr<uint64_t> jsonU64(const llvm::json::Value *value, StringRef what,
                            ac::detail::EmitError error) {
  auto integer = value ? value->getAsInteger() : std::nullopt;
  if (!integer || *integer < 0)
    return error() << what << " must be a non-negative JSON integer";
  return static_cast<uint64_t>(*integer);
}

LogicalResult validateSymbol(StringRef spelling, MLIRContext &context,
                             ac::detail::EmitError error) {
  auto symbol =
      dyn_cast_or_null<FlatSymbolRefAttr>(parseAttribute(spelling, &context));
  if (!symbol)
    return error() << "debug symbol reference is invalid";
  std::string canonical;
  llvm::raw_string_ostream output(canonical);
  symbol.print(output);
  output.flush();
  if (canonical != spelling)
    return error() << "debug symbol reference is not canonical";
  return success();
}

LogicalResult validateSite(const llvm::json::Object *site, MLIRContext &context,
                           ac::detail::EmitError error) {
  auto definition = site ? site->getString("definition") : std::nullopt;
  auto path = site ? site->getArray("ast_path") : nullptr;
  if (!site || !exactFields(*site, {"ast_path", "definition"}) || !definition ||
      failed(validateSymbol(*definition, context, error)) || !path)
    return error() << "debug Site has invalid fields";
  for (const auto &raw : *path) {
    auto part = raw.getAsObject();
    auto kind = part ? part->getString("kind") : std::nullopt;
    if (!part || !kind)
      return error() << "debug ast_path component is invalid";
    if (*kind == "field") {
      auto name = part->getString("name");
      if (!exactFields(*part, {"kind", "name"}) || !name || name->empty())
        return error() << "debug field path component is invalid";
    } else if (*kind == "index") {
      if (!exactFields(*part, {"kind", "value"}) ||
          failed(jsonU64(part->get("value"), "debug path index", error)))
        return failure();
    } else
      return error() << "debug ast_path kind is invalid";
  }
  return success();
}

LogicalResult validateOccurrenceValue(const llvm::json::Object *occurrence,
                                      MLIRContext &context,
                                      ac::detail::EmitError error) {
  auto site = occurrence ? occurrence->getObject("site") : nullptr;
  auto expansion = occurrence ? occurrence->getArray("expansion") : nullptr;
  if (!occurrence || !exactFields(*occurrence, {"expansion", "site"}) ||
      failed(validateSite(site, context, error)) || !expansion)
    return failure();
  for (const auto &raw : *expansion) {
    auto frame = raw.getAsObject();
    auto kind = frame ? frame->getString("kind") : std::nullopt;
    if (!frame || !kind ||
        failed(validateSite(frame->getObject("site"), context, error)))
      return error() << "debug expansion frame is invalid";
    if (*kind == "call") {
      auto callee = frame->getString("callee");
      if (!exactFields(*frame, {"callee", "kind", "site"}) || !callee ||
          failed(validateSymbol(*callee, context, error)))
        return error() << "debug call frame is invalid";
    } else if (*kind == "iteration") {
      auto ordinal = frame->getString("ordinal");
      if (!exactFields(*frame, {"kind", "ordinal", "site"}) || !ordinal ||
          ordinal->empty() || (*ordinal != "0" && ordinal->starts_with('0')) ||
          !llvm::all_of(*ordinal, [](char c) { return c >= '0' && c <= '9'; }))
        return error() << "debug iteration frame is invalid";
      uint64_t value = 0;
      auto converted = std::from_chars(ordinal->begin(), ordinal->end(), value);
      if (converted.ec != std::errc() || converted.ptr != ordinal->end())
        return error() << "debug iteration ordinal exceeds u64";
    } else
      return error() << "debug expansion kind is invalid";
  }
  return success();
}

LogicalResult validateSpanValue(const llvm::json::Object *span,
                                ac::detail::EmitError error) {
  auto path = span ? span->getString("path") : std::nullopt;
  if (!span ||
      !exactFields(*span,
                   {"column", "end_column", "end_line", "line", "path"}) ||
      !path || path->empty())
    return error() << "debug location_dict is invalid";
  auto line = jsonU64(span->get("line"), "line", error);
  auto column = jsonU64(span->get("column"), "column", error);
  auto endLine = jsonU64(span->get("end_line"), "end_line", error);
  auto endColumn = jsonU64(span->get("end_column"), "end_column", error);
  if (failed(line) || failed(column) || failed(endLine) || failed(endColumn) ||
      !*line || !*column || !*endLine || !*endColumn || *line > UINT32_MAX ||
      *column > UINT32_MAX || *endLine > UINT32_MAX ||
      *endColumn > UINT32_MAX ||
      std::pair(*endLine, *endColumn) < std::pair(*line, *column))
    return error() << "debug location_dict coordinates are invalid";
  return success();
}

LogicalResult
validateTargetValue(const llvm::json::Array *target,
                    ac::detail::EmitError error,
                    SmallVectorImpl<TargetSegment> *parsed = nullptr) {
  if (!target || target->empty())
    return error() << "debug target must be nonempty";
  for (const auto &raw : *target) {
    auto segment = raw.getAsObject();
    auto kind = segment ? segment->getString("kind") : std::nullopt;
    if (!segment || !kind)
      return error() << "debug target segment is invalid";
    bool named =
        *kind == "attribute" || *kind == "property" || *kind == "field";
    bool indexed = *kind == "operand" || *kind == "result" ||
                   *kind == "region" || *kind == "block" ||
                   *kind == "argument" || *kind == "element";
    if (named) {
      auto name = segment->getString("name");
      if (!exactFields(*segment, {"kind", "name"}) || !name || name->empty())
        return error() << "debug named target segment is invalid";
      if (parsed)
        parsed->push_back({kind->str(), name->str(), std::nullopt});
    } else if (indexed) {
      auto index = jsonU64(segment->get("index"), "target index", error);
      if (!exactFields(*segment, {"index", "kind"}) || failed(index) ||
          *index > UINT32_MAX)
        return error() << "debug indexed target segment is invalid";
      if (parsed)
        parsed->push_back(
            {kind->str(), std::nullopt, static_cast<uint32_t>(*index)});
    } else
      return error() << "debug target kind is invalid";
  }
  return success();
}

LogicalResult canonicalValue(raw_ostream &out, const llvm::json::Value &value,
                             ac::detail::EmitError error) {
  if (auto object = value.getAsObject()) {
    SmallVector<std::pair<std::string, const llvm::json::Value *>> fields;
    for (const auto &field : *object)
      fields.emplace_back(field.first.str(), &field.second);
    llvm::sort(fields, [](const auto &a, const auto &b) {
      return byteLess(a.first, b.first);
    });
    out << '{';
    for (auto [index, field] : llvm::enumerate(fields)) {
      if (index)
        out << ',';
      stringJSON(out, field.first);
      out << ':';
      if (failed(canonicalValue(out, *field.second, error)))
        return failure();
    }
    out << '}';
    return success();
  }
  if (auto array = value.getAsArray()) {
    out << '[';
    for (auto [index, item] : llvm::enumerate(*array)) {
      if (index)
        out << ',';
      if (failed(canonicalValue(out, item, error)))
        return failure();
    }
    out << ']';
    return success();
  }
  if (auto text = value.getAsString()) {
    stringJSON(out, *text);
    return success();
  }
  if (auto integer = value.getAsInteger()) {
    out << *integer;
    return success();
  }
  if (auto boolean = value.getAsBoolean()) {
    out << (*boolean ? "true" : "false");
    return success();
  }
  if (value.kind() == llvm::json::Value::Null) {
    out << "null";
    return success();
  }
  return error() << "debug JSON numbers must be integers";
}

} // namespace

FailureOr<std::string> collectSourceACIRDebug(ModuleOp unit,
                                              DictionaryAttr owner,
                                              ac::detail::EmitError error) {
  uint64_t operationID = 0;
  unit.walk<WalkOrder::PreOrder>([&](Operation *operation) {
    operation->setAttr(
        "ac.debug_operation_id",
        IntegerAttr::get(IntegerType::get(unit.getContext(), 64),
                         operationID++));
  });
  auto doc = collect(unit, "acir", owner, {}, {}, error);
  if (failed(doc)) {
    unit.walk([](Operation *operation) {
      operation->removeAttr("ac.debug_operation_id");
    });
    return failure();
  }
  std::string text = serialize(*doc);
  unit->setAttr("ac.debug_sha256",
                StringAttr::get(unit.getContext(), artifactSha256(text)));
  return text;
}
FailureOr<std::string> detail::collectGFIRDebugWithMatcher(
    ModuleOp package, ArrayRef<SourceACIRDebugIdentityRange> acirIdentities,
    llvm::function_ref<bool(Operation *, StringRef)> siteMatches,
    ac::detail::EmitError error) {
  auto doc = collect(package, "gfir", std::nullopt, acirIdentities,
                     siteMatches, error);
  if (failed(doc))
    return failure();
  return serialize(*doc);
}
FailureOr<std::string> collectHWIRDebug(ModuleOp package,
                                        ac::detail::EmitError error) {
  auto doc = collect(package, "hwir", std::nullopt, {}, {}, error);
  if (failed(doc))
    return failure();
  return serialize(*doc);
}

LogicalResult validateDebugInfoText(StringRef text, MLIRContext &context,
                                    ac::detail::EmitError error,
                                    StringRef expectedStage) {
  auto parsed = llvm::json::parse(text);
  std::string canonical;
  if (parsed) {
    llvm::raw_string_ostream output(canonical);
    if (failed(canonicalValue(output, *parsed, error)))
      return failure();
    output << '\n';
    output.flush();
  }
  auto object = parsed ? parsed->getAsObject() : nullptr;
  auto kind = object ? object->getString("kind") : std::nullopt;
  auto stage = object ? object->getString("stage") : std::nullopt;
  auto sourcesValue = object ? object->getArray("sources") : nullptr;
  auto records = object ? object->getArray("records") : nullptr;
  if (!object || object->size() != 4 || kind != "pycircuit-debug-info" ||
      !stage || (*stage != "acir" && *stage != "gfir" && *stage != "hwir") ||
      (!expectedStage.empty() && *stage != expectedStage) || !sourcesValue ||
      sourcesValue->empty() || !records)
    return error() << "debug info has an invalid top-level schema";
  std::optional<SourceRow> previousSource;
  Builder builder(&context);
  for (const auto &raw : *sourcesValue) {
    auto source = raw.getAsObject();
    auto package = source ? source->getString("package") : std::nullopt;
    auto path = source ? source->getString("path") : std::nullopt;
    if (!source || !exactFields(*source, {"package", "path"}) || !package ||
        !path ||
        failed(ac::detail::verifySourceOwner(
            builder.getDictionaryAttr(
                {builder.getNamedAttr("package",
                                      builder.getStringAttr(*package)),
                 builder.getNamedAttr("path", builder.getStringAttr(*path))}),
            error)))
      return error() << "debug source is invalid";
    SourceRow current{package->str(), path->str()};
    auto sourceLess = [](const SourceRow &left, const SourceRow &right) {
      if (left.package != right.package)
        return byteLess(left.package, right.package);
      return byteLess(left.path, right.path);
    };
    if (previousSource && !sourceLess(*previousSource, current))
      return error() << "debug sources are not sorted and unique";
    previousSource = std::move(current);
  }
  uint64_t nextOperation = 0, nextAuthored = 0;
  int group = 0;
  std::set<std::pair<uint64_t, std::string>> staticKeys;
  std::set<uint64_t> authoredIDs;
  SmallVector<std::pair<uint64_t, std::optional<uint64_t>>> references;
  std::optional<std::pair<uint64_t, SmallVector<TargetSegment>>> previousStatic;
  struct AuthoredTarget {
    uint64_t source;
    std::string operation;
  };
  std::map<uint64_t, AuthoredTarget> authoredTargets;
  std::optional<std::tuple<uint64_t, std::string, bool, std::string,
                           std::string, std::string>>
      previousAuthored;
  for (const auto &raw : *records) {
    auto record = raw.getAsObject();
    auto recordKind = record ? record->getString("record_kind") : std::nullopt;
    if (!record || !recordKind)
      return error() << "debug record is invalid";
    auto sourceValue = record->get("source");
    std::optional<uint64_t> recordSource;
    if (!sourceValue)
      return error() << "debug record source is invalid";
    if (!sourceValue->getAsNull()) {
      auto parsedSource = jsonU64(sourceValue, "record source", error);
      if (failed(parsedSource) || *parsedSource >= sourcesValue->size())
        return error() << "debug record source is invalid";
      recordSource = *parsedSource;
    }
    if (*recordKind == "operation") {
      if (group > 0 ||
          !exactFields(*record,
                       {"operation", "operation_id", "record_kind", "source"},
                       {"acir_origins", "authored_site_ref", "mlir_location",
                        "occurrence"}))
        return error() << "debug operation fields or ordering are invalid";
      auto id = jsonU64(record->get("operation_id"), "operation_id", error);
      auto operation = record->getString("operation");
      if (failed(id) || *id != nextOperation++ || !operation ||
          operation->empty())
        return error() << "debug operation identity is invalid";
      if ((*stage != "hwir" && record->get("occurrence")) ||
          (*stage == "acir" && record->get("authored_site_ref")) ||
          (*stage != "gfir" && record->get("acir_origins")) ||
          (*stage == "gfir" && !record->get("acir_origins")))
        return error() << "debug operation has fields forbidden in this stage";
      if (auto origins = record->getArray("acir_origins")) {
        std::optional<std::pair<uint64_t, uint64_t>> previous;
        for (const auto &rawOrigin : *origins) {
          auto origin = rawOrigin.getAsObject();
          if (!origin ||
              !exactFields(*origin, {"operation_id", "source"}))
            return error() << "debug ACIR origin is invalid";
          auto originSource =
              jsonU64(origin->get("source"), "ACIR origin source", error);
          auto originOperation = jsonU64(origin->get("operation_id"),
                                         "ACIR origin operation_id", error);
          if (failed(originSource) || failed(originOperation) ||
              *originSource >= sourcesValue->size() ||
              *originSource > UINT32_MAX || *originOperation > UINT32_MAX)
            return error() << "debug ACIR origin is invalid";
          std::pair<uint64_t, uint64_t> current{*originSource,
                                                *originOperation};
          if (previous && *previous >= current)
            return error() << "debug ACIR origins are not sorted and unique";
          previous = current;
        }
      } else if (record->get("acir_origins")) {
        return error() << "debug ACIR origins must be an array";
      }
      if (auto occurrence = record->getObject("occurrence");
          record->get("occurrence") &&
          (!occurrence ||
           failed(validateOccurrenceValue(occurrence, context, error))))
        return failure();
      if (auto ref = record->get("authored_site_ref")) {
        auto idRef = jsonU64(ref, "authored_site_ref", error);
        if (failed(idRef) || *idRef > UINT32_MAX)
          return failure();
        references.emplace_back(*idRef, recordSource);
      }
      if (auto location = record->get("mlir_location")) {
        if (!location->getAsNull()) {
          auto spelling = location->getAsString();
          auto parsedLocation = spelling
                                    ? dyn_cast_or_null<LocationAttr>(
                                          parseAttribute(*spelling, &context))
                                    : LocationAttr();
          if (!parsedLocation ||
              !isa<FileLineColLoc, FileLineColRange>(parsedLocation))
            return error() << "debug mlir_location is invalid";
          std::string canonical;
          llvm::raw_string_ostream output(canonical);
          parsedLocation.print(output);
          output.flush();
          if (canonical != *spelling)
            return error() << "debug mlir_location is not canonical";
        }
      }
    } else if (*recordKind == "static_expr") {
      if (group > 1)
        return error() << "debug record kinds are out of order";
      group = 1;
      if (*stage != "acir" ||
          !exactFields(*record, {"location_dict", "operation_id", "origin",
                                 "record_kind", "source", "target"}) ||
          sourceValue->getAsNull() ||
          failed(
              validateSpanValue(record->getObject("location_dict"), error)) ||
          failed(validateOccurrenceValue(record->getObject("origin"), context,
                                         error)))
        return error() << "debug static_expr is invalid";
      SmallVector<TargetSegment> targetPath;
      if (failed(validateTargetValue(record->getArray("target"), error,
                                     &targetPath)))
        return error() << "debug static_expr is invalid";
      auto id = jsonU64(record->get("operation_id"), "static_expr operation_id",
                        error);
      if (failed(id) || *id >= nextOperation)
        return failure();
      std::string target;
      llvm::raw_string_ostream targetOut(target);
      if (failed(canonicalValue(targetOut, *record->get("target"), error)))
        return failure();
      targetOut.flush();
      if (!staticKeys.insert({*id, target}).second)
        return error() << "debug repeats a StaticExpr target";
      std::pair<uint64_t, SmallVector<TargetSegment>> current{*id, targetPath};
      if (previousStatic &&
          !(previousStatic->first < current.first ||
            (previousStatic->first == current.first &&
             targetLess(previousStatic->second, current.second))))
        return error() << "debug StaticExpr records are not sorted";
      previousStatic = std::move(current);
    } else if (*recordKind == "authored_site") {
      group = 2;
      if (!exactFields(*record,
                       {"authored_site_id", "location_dict", "operation",
                        "origin", "record_kind", "source"},
                       {"anchor"}) ||
          sourceValue->getAsNull() ||
          failed(
              validateSpanValue(record->getObject("location_dict"), error)) ||
          failed(validateOccurrenceValue(record->getObject("origin"), context,
                                         error)) ||
          !record->getString("operation") ||
          record->getString("operation")->empty() ||
          (record->get("anchor") && !record->getString("anchor")))
        return error() << "debug authored_site is invalid";
      auto id =
          jsonU64(record->get("authored_site_id"), "authored_site_id", error);
      if (failed(id) || *id != nextAuthored++)
        return error() << "debug authored_site IDs are not continuous";
      authoredIDs.insert(*id);
      auto source = jsonU64(sourceValue, "authored source", error);
      auto operation = record->getString("operation");
      authoredTargets.emplace(*id,
                              AuthoredTarget{*source, operation->str()});
      auto anchor = record->getString("anchor");
      std::string location, origin;
      llvm::raw_string_ostream locationOut(location), originOut(origin);
      if (failed(canonicalValue(locationOut, *record->get("location_dict"),
                                error)) ||
          failed(canonicalValue(originOut, *record->get("origin"), error)))
        return failure();
      locationOut.flush();
      originOut.flush();
      auto current = std::tuple(*source, operation->str(), bool(anchor),
                                anchor ? anchor->str() : std::string(),
                                std::move(location), std::move(origin));
      auto lessAuthored = [](const auto &left, const auto &right) {
        if (std::get<0>(left) != std::get<0>(right))
          return std::get<0>(left) < std::get<0>(right);
        for (size_t field : {size_t(1), size_t(3), size_t(4), size_t(5)}) {
          if (field == 3 && std::get<2>(left) != std::get<2>(right))
            return !std::get<2>(left);
          const std::string *lhs = field == 1   ? &std::get<1>(left)
                                   : field == 3 ? &std::get<3>(left)
                                   : field == 4 ? &std::get<4>(left)
                                                : &std::get<5>(left);
          const std::string *rhs = field == 1   ? &std::get<1>(right)
                                   : field == 3 ? &std::get<3>(right)
                                   : field == 4 ? &std::get<4>(right)
                                                : &std::get<5>(right);
          if (*lhs != *rhs)
            return byteLess(*lhs, *rhs);
        }
        return false;
      };
      if (previousAuthored && !lessAuthored(*previousAuthored, current))
        return error()
               << "debug authored_site records are not sorted or unique";
      previousAuthored = std::move(current);
    } else
      return error() << "debug record_kind is invalid";
  }
  for (auto [reference, operationSource] : references)
    if (!authoredIDs.contains(reference))
      return error() << "debug authored_site_ref is dangling";
    else if (const auto &target = authoredTargets.at(reference);
             operationSource && *operationSource != target.source)
      return error()
             << "debug authored_site_ref crosses source ownership";
    else if (StringRef operation = target.operation;
             operation != "ac.expect" && operation != "ac.observe" &&
             operation != "ac.control")
      return error()
             << "debug authored_site_ref has an invalid target operation";
  if (canonical != text)
    return error() << "debug info is not canonical JSON";
  return success();
}

FailureOr<uint64_t>
validateSourceACIRDebugAgainstUnit(StringRef text, ModuleOp unit,
                                   DictionaryAttr sourceOwner,
                                   ac::detail::EmitError error) {
  if (failed(validateDebugInfoText(text, *unit.getContext(), error, "acir")))
    return failure();
  auto expectedHash = unit->getAttrOfType<StringAttr>("ac.debug_sha256");
  if (!expectedHash || expectedHash.getValue() != artifactSha256(text))
    return error() << "ACIR debug digest does not match its body";
  auto parsed = llvm::json::parse(text);
  auto object = parsed ? parsed->getAsObject() : nullptr;
  auto sourcesValue = object ? object->getArray("sources") : nullptr;
  auto records = object ? object->getArray("records") : nullptr;
  if (!sourcesValue || sourcesValue->size() != 1 || !records)
    return error() << "ACIR debug does not describe exactly one source unit";
  auto source = (*sourcesValue)[0].getAsObject();
  auto package = source ? source->getString("package") : std::nullopt;
  auto path = source ? source->getString("path") : std::nullopt;
  if (!package || !path ||
      package->str() !=
          sourceOwner.getAs<StringAttr>("package").getValue().str() ||
      path->str() != sourceOwner.getAs<StringAttr>("path").getValue().str())
    return error() << "ACIR debug source owner does not match its body";
  SmallVector<const llvm::json::Object *> operations;
  for (const auto &raw : *records) {
    auto record = raw.getAsObject();
    if (record && record->getString("record_kind") == "operation")
      operations.push_back(record);
  }
  DenseSet<uint64_t> seen;
  std::optional<uint64_t> previous;
  WalkResult walked = unit.walk<WalkOrder::PreOrder>([&](Operation *operation) {
    auto id = operation->getAttrOfType<IntegerAttr>("ac.debug_operation_id");
    if (!id)
      return WalkResult::interrupt();
    auto value = unsignedValue(id, "ACIR debug operation ID", error);
    if (failed(value) || *value >= operations.size() ||
        !seen.insert(*value).second || (previous && *value <= *previous))
      return WalkResult::interrupt();
    const auto *record = operations[*value];
    auto operationName = record->getString("operation");
    if (!operationName || *operationName != operation->getName().getStringRef())
      return WalkResult::interrupt();
    previous = *value;
    return WalkResult::advance();
  });
  if (walked.wasInterrupted())
    return error() << "ACIR debug operations do not match their body";
  return operations.size();
}

} // namespace acir::compiler
