#include "StructuredValueUpdates.h"

#include "DebugInfo.h"
#include "Dialect/ACIR/ACIRSourceContracts.h"
#include "pycircuit/Dialect/ACIR/ACIROps.h"
#include "pycircuit/Dialect/ACIR/HardwareAnalysis.h"
#include "pycircuit/Dialect/GFIR/GFIROps.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

using namespace mlir;

namespace acir::compiler {
namespace {

void attachDebugOrigins(OperationState &state, Operation &site) {
  if (Attribute origins = site.getAttr("ac.debug_origins"))
    state.addAttribute("ac.debug_origins", origins);
}

LogicalResult mergeDebugOrigins(Operation &target, Operation &source) {
  Attribute rawTarget = target.getAttr("ac.debug_origins");
  Attribute rawSource = source.getAttr("ac.debug_origins");
  auto targetOrigins = dyn_cast_or_null<ArrayAttr>(rawTarget);
  auto sourceOrigins = dyn_cast_or_null<ArrayAttr>(rawSource);
  if ((rawTarget && !targetOrigins) || (rawSource && !sourceOrigins))
    return source.emitOpError("ac.debug_origins must be an array");
  SmallVector<Attribute> origins;
  auto append = [&](ArrayAttr values) {
    if (values)
      for (Attribute value : values)
        if (!llvm::is_contained(origins, value))
          origins.push_back(value);
  };
  append(targetOrigins);
  append(sourceOrigins);
  llvm::sort(origins, gfirDebugOriginLess);
  if (!origins.empty())
    target.setAttr("ac.debug_origins",
                   ArrayAttr::get(target.getContext(), origins));
  return success();
}

Operation *make(OpBuilder &builder, Operation &site, StringRef name,
                ValueRange operands, TypeRange results,
                ArrayRef<NamedAttribute> attrs = {}) {
  OperationState state(site.getLoc(), name);
  state.addOperands(operands);
  state.addTypes(results);
  state.addAttributes(attrs);
  attachDebugOrigins(state, site);
  return builder.create(state);
}

ac::BitsType bits(MLIRContext *context, uint64_t width) {
  return ac::BitsType::get(
      context, ac::MathIntAttr::get(context, llvm::APSInt::getUnsigned(width)));
}

FailureOr<Value> replaceField(ac::HardwareAnalysis &hardware, Operation *site,
                              OpBuilder &builder, Value record, Value value,
                              ArrayRef<Attribute> path, Value condition = {}) {
  if (path.empty()) {
    if (!ac::areEquivalentHardwareTypes(record.getType(), value.getType()))
      return site->emitOpError("structured field replacement type mismatch");
    if (condition)
      return selectStructuredValue(hardware, *site, builder, condition, value,
                                   record, record.getType());
    return value;
  }
  auto type = dyn_cast<ac::StructType>(record.getType());
  auto declaration = type ? hardware.lookupStruct(type) : ac::StructOp();
  if (!declaration)
    return site->emitOpError("missing declaration for structured field update");

  auto constructed = record.getDefiningOp<ac::StructCreateOp>();
  SmallVector<Value> fields;
  bool found = false;
  for (auto [ordinal, raw] : llvm::enumerate(declaration.getFields())) {
    auto field = cast<DictionaryAttr>(raw);
    auto name = field.getAs<StringAttr>("name");
    Type fieldType = field.getAs<TypeAttr>("type").getValue();
    if (name == path.front() && path.size() == 1 && !condition) {
      if (!ac::areEquivalentHardwareTypes(fieldType, value.getType()))
        return site->emitOpError("structured field replacement type mismatch");
      fields.push_back(value);
      found = true;
      continue;
    }
    Value previous = constructed ? constructed->getOperand(ordinal) : Value();
    if (!previous || previous.getType() != fieldType)
      previous = make(builder, *site, ac::StructGetOp::getOperationName(),
                      {record}, {fieldType},
                      {builder.getNamedAttr("field", name)})->getResult(0);
    if (name == path.front()) {
      auto nested = replaceField(hardware, site, builder, previous, value,
                                 path.drop_front(), condition);
      if (failed(nested))
        return failure();
      previous = *nested;
      found = true;
    }
    fields.push_back(previous);
  }
  if (!found)
    return site->emitOpError("unknown field in structured update path");
  return make(builder, *site, ac::StructCreateOp::getOperationName(),
              fields, {type})->getResult(0);
}

FailureOr<Value> replaceTableRow(ac::HardwareAnalysis &hardware,
                                ac::SourceTableSetOp update,
                                OpBuilder &builder) {
  auto table = update.getTable();
  auto type = cast<ac::TableType>(update.getResult().getType());
  auto shape = hardware.getTableShape(type, {}, update);
  if (failed(shape))
    return failure();
  if (shape->size() != 1 || update.getIndices().size() != 1)
    return update.emitOpError("expected a rank-one structured table update");
  Type element = type.getElementType();
  Value replacement = update.getValue();
  auto rowFields = update.getRowFieldsAttr();
  bool updatesWholeRow = !rowFields || rowFields.empty();
  if (updatesWholeRow &&
      !ac::areEquivalentHardwareTypes(element, replacement.getType()))
    return update.emitOpError("structured table replacement requires matching row types");
  if (!ac::areEquivalentHardwareTypes(type, table.getType()))
    return update.emitOpError("structured table result type differs from its input");

  Value index = update.getIndices().front();
  auto indexWidth = hardware.getPackedWidth(index.getType(), {}, update);
  if (failed(indexWidth))
    return failure();
  unsigned ordinalWidth = std::max(1u, llvm::Log2_64_Ceil(shape->front()));
  auto loc = update.getLoc();
  auto *context = builder.getContext();
  Type ordinalType = *indexWidth == ordinalWidth
                         ? index.getType()
                         : bits(context, ordinalWidth);

  // Capture the index and replacement once. The row ordinal expands to the
  // index width for comparisons, so out-of-range indices do not wrap.
  OperationState state(loc, ac::TableMapOp::getOperationName());
  state.addOperands({table, index, replacement});
  state.addTypes(type);
  state.addAttribute("shape", type.getShape());
  state.addAttribute("operandSegmentSizes", builder.getDenseI32ArrayAttr({1, 2}));
  attachDebugOrigins(state, *update);
  auto *body = new Block();
  state.addRegion()->push_back(body);
  Value ordinal = body->addArgument(ordinalType, loc);
  Value previous = body->addArgument(element, loc);
  Value selected = body->addArgument(index.getType(), loc);
  Value next = body->addArgument(replacement.getType(), loc);

  OpBuilder row(context);
  row.setInsertionPointToEnd(body);
  auto widen = [&](Value value, Type wider) {
    return make(row, *update, ac::BitsResizeOp::getOperationName(), {value}, {wider},
                {row.getNamedAttr("mode", row.getStringAttr("zext"))})
        ->getResult(0);
  };
  if (*indexWidth > ordinalWidth)
    ordinal = widen(ordinal, selected.getType());
  else if (*indexWidth < ordinalWidth)
    selected = widen(selected, ordinal.getType());
  auto equal = make(row, *update, ac::BitsCompareOp::getOperationName(),
                    {ordinal, selected}, {bits(context, 1)},
                    {row.getNamedAttr("predicate", row.getStringAttr("eq"))})
                   ->getResult(0);
  // A partial assignment reads the untouched fields from this physical row.
  // With an unknown index, only the assigned subtree merges its old and new
  // values. An authored whole-row replacement still selects the whole row.
  auto value = updatesWholeRow
                   ? selectStructuredValue(hardware, *update, row, equal, next,
                                           previous, element)
                   : replaceField(hardware, update, row, previous, next,
                                  rowFields.getValue(), equal);
  if (failed(value))
    return failure();
  make(row, *update, ac::YieldOp::getOperationName(), {*value}, {});
  return builder.create(state)->getResult(0);
}

} // namespace

FailureOr<Value> selectStructuredValue(ac::HardwareAnalysis &hardware,
                                       Operation &site, OpBuilder &builder,
                                       Value condition, Value yes, Value no,
                                       Type type,
                                       llvm::function_ref<LogicalResult()> charge) {
  if (charge && failed(charge()))
    return failure();
  if (!ac::areEquivalentHardwareTypes(yes.getType(), type) ||
      !ac::areEquivalentHardwareTypes(no.getType(), type))
    return site.emitOpError("conditional value result type mismatch");
  if (yes == no)
    return yes;
  if (isa<ac::BitsType>(type))
    return make(builder, site, ac::BitsSelectOp::getOperationName(),
                {condition, yes, no}, {type})->getResult(0);
  if (auto enumeration = dyn_cast<ac::EnumType>(type)) {
    auto definition = hardware.resolveEnum(enumeration, &site);
    if (failed(definition))
      return failure();
    auto *context = builder.getContext();
    auto carrier = bits(context, definition->width);
    auto toBits = [&](Value value) {
      return make(builder, site, ac::EnumToBitsOp::getOperationName(), {value},
                  {carrier})->getResult(0);
    };
    Value trueBits = toBits(yes);
    Value falseBits = toBits(no);
    Value selected =
        make(builder, site, ac::BitsSelectOp::getOperationName(),
             {condition, trueBits, falseBits}, {carrier})->getResult(0);
    // Recover the nominal value without imposing membership on its carrier.
    return make(builder, site, ac::EnumFromBitsOp::getOperationName(), {selected},
                {type, bits(context, 1)})->getResult(0);
  }
  if (auto structure = dyn_cast<ac::StructType>(type)) {
    auto declaration = hardware.lookupStruct(structure);
    if (!declaration)
      return site.emitOpError("missing helper result Struct declaration");
    SmallVector<Value> fields;
    for (auto [ordinal, raw] : llvm::enumerate(declaration.getFields())) {
      auto field = cast<DictionaryAttr>(raw);
      auto name = field.getAs<StringAttr>("name");
      Type fieldType = field.getAs<TypeAttr>("type").getValue();
      auto getField = [&](Value record) -> Value {
        if (auto constructed = record.getDefiningOp<ac::StructCreateOp>())
          return constructed->getOperand(ordinal);
        return make(builder, site, ac::StructGetOp::getOperationName(),
                    {record}, {fieldType},
                    {builder.getNamedAttr("field", name)})->getResult(0);
      };
      Value onTrue = getField(yes);
      Value onFalse = getField(no);
      auto selected = selectStructuredValue(hardware, site, builder, condition,
                                            onTrue, onFalse, fieldType, charge);
      if (failed(selected))
        return failure();
      fields.push_back(*selected);
    }
    return make(builder, site, ac::StructCreateOp::getOperationName(), fields,
                {type})->getResult(0);
  }
  if (auto table = dyn_cast<ac::TableType>(type)) {
    Type element = table.getElementType();
    auto shape = hardware.getTableShape(table, {}, &site);
    if (failed(shape))
      return failure();
    if (shape->size() != 1 || !shape->front())
      return site.emitOpError("conditional value requires rank-one Table results");
    unsigned ordinalWidth = std::max(1u, llvm::Log2_64_Ceil(shape->front()));
    auto *ctx = builder.getContext();
    auto ordinalType = ac::BitsType::get(
        ctx, ac::MathIntAttr::get(ctx, llvm::APSInt::getUnsigned(ordinalWidth)));
    OperationState state(site.getLoc(), ac::TableMapOp::getOperationName());
    state.addOperands({yes, no, condition});
    state.addTypes(type);
    state.addAttribute("shape", table.getShape());
    state.addAttribute("operandSegmentSizes",
                       builder.getDenseI32ArrayAttr({2, 1}));
    attachDebugOrigins(state, site);
    auto *block = &state.addRegion()->emplaceBlock();
    block->addArgument(ordinalType, site.getLoc());
    Value onTrue = block->addArgument(element, site.getLoc());
    Value onFalse = block->addArgument(element, site.getLoc());
    Value predicate = block->addArgument(condition.getType(), site.getLoc());
    OpBuilder row(ctx);
    row.setInsertionPointToEnd(block);
    auto selected = selectStructuredValue(hardware, site, row, predicate,
                                          onTrue, onFalse, element, charge);
    if (failed(selected))
      return failure();
    make(row, site, ac::YieldOp::getOperationName(), {*selected}, {});
    return builder.create(state)->getResult(0);
  }
  return site.emitOpError("unsupported conditional value result type ") << type;
}

LogicalResult lowerStructuredValueUpdates(ModuleOp package) {
  ac::HardwareAnalysis hardware(package);
  SmallVector<Operation *> updates;
  package.walk([&](Operation *op) {
    if (isa<ac::SourceStructSetOp, ac::SourceTableSetOp>(op))
      updates.push_back(op);
  });
  for (Operation *op : updates) {
    OpBuilder builder(op);
    FailureOr<Value> replacement = failure();
    if (auto update = dyn_cast<ac::SourceStructSetOp>(op))
      replacement = replaceField(hardware, op, builder, update.getRecord(),
                                 update.getValue(), update.getFields().getValue());
    else
      replacement = replaceTableRow(hardware, cast<ac::SourceTableSetOp>(op), builder);
    if (failed(replacement))
      return failure();
    op->getResult(0).replaceAllUsesWith(*replacement);
    op->erase();
  }
  return success();
}

namespace {

LogicalResult foldStructuredGraphProjections(Block &graph,
                                             ac::HardwareAnalysis &hardware) {
  llvm::SmallSetVector<Operation *, 8> work;
  for (auto projection : graph.getOps<ac::StructGetOp>())
    work.insert(projection);
  while (!work.empty()) {
    auto get = cast<ac::StructGetOp>(work.pop_back_val());
    auto create = get.getValue().getDefiningOp<ac::StructCreateOp>();
    if (!create)
      continue;
    auto declaration = hardware.lookupStruct(create.getResult().getType());
    if (!declaration || declaration.getFields().size() != create.getValues().size())
      continue;
    for (auto [ordinal, raw] : llvm::enumerate(declaration.getFields())) {
      auto field = cast<DictionaryAttr>(raw).getAs<StringAttr>("name");
      if (field != get.getFieldAttr())
        continue;
      Value replacement = create.getValues()[ordinal];
      if (replacement == get.getResult() ||
          replacement.getType() != get.getResult().getType())
        break;
      SmallVector<Operation *> users(get.getResult().getUsers().begin(),
                                     get.getResult().getUsers().end());
      for (Operation *user : users) {
        if (user->getBlock() == &graph && isa<ac::StructGetOp>(user))
          work.insert(user);
        if (failed(mergeDebugOrigins(*user, *get)))
          return failure();
      }
      get.getResult().replaceAllUsesWith(replacement);
      get.erase();
      break;
    }
  }
  return success();
}

void eraseUnusedStructuredGraphValues(Block &graph) {
  llvm::SmallSetVector<Operation *, 8> work;
  auto add = [&](Operation *op) {
    if (op && op->getBlock() == &graph && op->use_empty() &&
        isa<ac::StructCreateOp, ac::StructGetOp, gfir::ResultOp>(op))
      work.insert(op);
  };
  for (Operation &op : graph)
    add(&op);
  while (!work.empty()) {
    Operation *op = work.pop_back_val();
    SmallVector<Value> operands(op->getOperands().begin(), op->getOperands().end());
    op->erase();
    for (Value operand : operands)
      add(operand.getDefiningOp());
  }
}

LogicalResult pruneRuleCaptures(Block &graph, Builder &builder) {
  DenseMap<std::pair<Value, StringAttr>, Value> graphProjections;
  for (auto projection : graph.getOps<ac::StructGetOp>())
    graphProjections.try_emplace({projection.getValue(), projection.getFieldAttr()},
                                 projection.getResult());
  for (auto rule : graph.getOps<gfir::RuleOp>()) {
    if (!rule.getBody().hasOneBlock()) {
      return rule.emitOpError("expected a single Rule body when pruning captures");
    }
    Block &body = rule.getBody().front();
    SmallVector<Value> captures(rule.getCaptures());
    if (captures.size() != body.getNumArguments()) {
      return rule.emitOpError("Rule capture count differs from its body arguments");
    }
    llvm::SmallDenseMap<Value, unsigned> arguments;
    for (auto [index, captured] : llvm::enumerate(captures))
      arguments.try_emplace(captured, index);
    OpBuilder at(rule);
    // Field-only captures can use the same logical endpoints as other graph
    // consumers. Moving the projections preserves conditional demand in the
    // body and lets each used field carry its own availability into HWIR.
    for (unsigned index = 0; index < captures.size(); ++index) {
      auto argument = body.getArgument(index);
      if (!isa<ac::StructType>(argument.getType()) || argument.use_empty() ||
          !llvm::all_of(argument.getUsers(), [](Operation *op) {
            return isa<ac::StructGetOp>(op);
          }))
        continue;
      while (!argument.use_empty()) {
        auto get = cast<ac::StructGetOp>(*argument.getUsers().begin());
        auto key = std::make_pair(captures[index], get.getFieldAttr());
        auto [projection, inserted] = graphProjections.try_emplace(key, Value{});
        if (inserted)
          projection->second = make(at, *get, ac::StructGetOp::getOperationName(),
              {key.first}, {get.getResult().getType()},
              {at.getNamedAttr("field", key.second)})->getResult(0);
        else if (failed(
                     mergeDebugOrigins(*projection->second.getDefiningOp(), *get)))
          return failure();
        Value captured = projection->second;
        auto [binding, added] = arguments.try_emplace(captured, captures.size());
        if (added) {
          captures.push_back(captured);
          body.addArgument(captured.getType(), get.getLoc());
        }
        get.getResult().replaceAllUsesWith(body.getArgument(binding->second));
        get.erase();
      }
    }
    llvm::BitVector unused(captures.size());
    for (auto [ordinal, argument] : llvm::enumerate(body.getArguments()))
      if (argument.use_empty())
        unused.set(ordinal);
    if (unused.none())
      continue;
    // Capture operands are graph values. Only an actual body use makes one
    // part of the Rule's dependency and availability requirements.
    SmallVector<Value> kept;
    for (auto [ordinal, capture] : llvm::enumerate(captures))
      if (!unused.test(ordinal))
        kept.push_back(capture);
    auto signature = builder.getFunctionType(ValueRange(kept).getTypes(),
                                             rule.getFunctionType().getResults());
    body.eraseArguments(unused);
    rule->setOperands(kept);
    rule->setAttr("function_type", TypeAttr::get(signature));
  }
  return success();
}

LogicalResult pruneRuleResults(Block &graph, Builder &builder) {
  llvm::StringMap<SmallVector<gfir::ResultOp>> uses;
  for (auto result : graph.getOps<gfir::ResultOp>())
    uses[result.getRuleAttr().getValue()].push_back(result);
  for (auto rule : graph.getOps<gfir::RuleOp>()) {
    auto signature = rule.getFunctionType();
    auto yield = dyn_cast<gfir::YieldOp>(rule.getBody().front().getTerminator());
    if (!yield || yield.getValues().size() != signature.getNumResults())
      return rule.emitOpError("Rule yield differs from its result signature");
    auto found = uses.find(rule.getSymName());
    ArrayRef<gfir::ResultOp> readers;
    if (found != uses.end())
      readers = found->second;
    llvm::BitVector kept(signature.getNumResults());
    for (auto result : readers) {
      uint64_t ordinal = result.getOrdinalAttr().getValue().getZExtValue();
      if (ordinal >= kept.size())
        return result.emitOpError("Rule result ordinal is out of range");
      kept.set(ordinal);
    }
    if (kept.all())
      continue;
    SmallVector<Value> values;
    SmallVector<Type> types;
    SmallVector<unsigned> ordinals(kept.size());
    for (unsigned ordinal : kept.set_bits()) {
      ordinals[ordinal] = values.size();
      values.push_back(yield.getValues()[ordinal]);
      types.push_back(signature.getResult(ordinal));
    }
    for (auto result : readers) {
      auto ordinal = result.getOrdinalAttr().getValue().getZExtValue();
      result->setAttr("ordinal", builder.getI64IntegerAttr(ordinals[ordinal]));
    }
    // Retain the Rule and all its checks, guards and effects. Its internal
    // candidate computation still executes even when no result is published.
    yield->setOperands(values);
    rule->setAttr("function_type", TypeAttr::get(
        builder.getFunctionType(signature.getInputs(), types)));
  }
  return success();
}

} // namespace

LogicalResult pruneUnusedStructuredRuleValues(ModuleOp package) {
  Builder builder(package.getContext());
  ac::HardwareAnalysis hardware(package);
  for (auto module : package.getOps<gfir::ModuleOp>()) {
    Block &graph = module.getBody().front();
    if (failed(pruneRuleCaptures(graph, builder)))
      return failure();
    if (failed(foldStructuredGraphProjections(graph, hardware)))
      return failure();
    eraseUnusedStructuredGraphValues(graph);
    if (failed(pruneRuleResults(graph, builder)))
      return failure();
  }
  return success();
}

} // namespace acir::compiler
