#ifndef PYCIRCUIT_LIB_DIALECT_ACIR_PROVENANCERESOLVER_H
#define PYCIRCUIT_LIB_DIALECT_ACIR_PROVENANCERESOLVER_H

#include "Dialect/ACIR/SourceProvenance.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"

#include <map>
#include <optional>
#include <tuple>

namespace acir::ac {

enum class ProvenanceStage { SourceACIR, GFIR, HWIR };
enum class ProvenanceOwnerPolicy { SourceACIR, GFIR, HWIR };
enum class ProvenancePositionPolicy {
  Display,
  Diagnostic,
  RuntimeFault,
};

struct ProvenanceBuildOptions {
  ProvenanceStage stage = ProvenanceStage::HWIR;
  mlir::DictionaryAttr sourceACIROwner;
};

struct ProvenanceSource {
  uint32_t index = 0;
  mlir::DictionaryAttr owner;
};

struct ProvenanceSite {
  uint32_t index = 0;
  uint32_t source = 0;
  std::array<int32_t, 3> reference{};
  detail::AuthoredSite authored;
  mlir::FlatSymbolRefAttr definition;
  mlir::DictionaryAttr span;
};

enum class ProvenancePositionEvidence {
  AuthoredReference,
  AuthoredAnchor,
  LocationDictionary,
  MLIRLocation,
  ACIRIdentity,
  None,
};

struct ProvenancePosition {
  mlir::LocationAttr location;
  mlir::DictionaryAttr span;
  std::optional<uint32_t> source;
  const ProvenanceSite *site = nullptr;
  ProvenancePositionEvidence evidence = ProvenancePositionEvidence::None;
};

// Immutable provenance indexes for one stable IR snapshot. Building validates
// and decodes the source tables once; views project this model without parsing
// `ac.source_sites` again. Any IR mutation invalidates the resolver.
class ProvenanceResolver {
public:
  static mlir::FailureOr<ProvenanceResolver>
  build(mlir::ModuleOp package, ProvenanceBuildOptions options,
        detail::EmitError emitError);

  llvm::ArrayRef<ProvenanceSource> getSources() const { return sources; }
  llvm::ArrayRef<ProvenanceSite> getSites() const { return sites; }
  mlir::ModuleOp getPackage() const { return package; }
  ProvenanceStage getStage() const { return stage; }

  std::optional<uint32_t> sourceIndex(mlir::DictionaryAttr owner) const;
  mlir::FailureOr<std::optional<uint32_t>>
  ownerOf(mlir::Operation *operation, ProvenanceOwnerPolicy policy,
          detail::EmitError emitError) const;

  mlir::FailureOr<const ProvenanceSite *>
  sourceSite(mlir::Operation *operation, llvm::StringRef expectedOperation,
             detail::EmitError emitError) const;
  mlir::FailureOr<const ProvenanceSite *>
  controlSite(mlir::Operation *operation,
              detail::EmitError emitError) const;
  const ProvenanceSite *findAnchored(mlir::FlatSymbolRefAttr definition,
                                     llvm::StringRef operation,
                                     mlir::StringAttr anchor) const;
  mlir::FlatSymbolRefAttr
  authoredDefinition(mlir::StringAttr finalDefinition) const;

  ProvenancePosition position(mlir::Operation *operation,
                              ProvenancePositionPolicy policy) const;

private:
  using AnchorKey = std::tuple<std::string, std::string, std::string>;

  mlir::FailureOr<const ProvenanceSite *>
  referencedSite(mlir::Operation *operation, mlir::StringRef attribute,
                 llvm::StringRef expectedOperation,
                 detail::EmitError emitError) const;

  mlir::ModuleOp package;
  ProvenanceStage stage = ProvenanceStage::HWIR;
  llvm::SmallVector<ProvenanceSource> sources;
  llvm::SmallVector<ProvenanceSite> sites;
  llvm::DenseMap<mlir::Attribute, uint32_t> sourcesByOwner;
  std::map<std::array<int32_t, 3>, uint32_t> sitesByReference;
  std::map<AnchorKey, uint32_t> sitesByAnchor;
  std::map<std::pair<uint32_t, uint32_t>, mlir::LocationAttr>
      positionsByOrigin;
  llvm::DenseMap<mlir::Attribute, mlir::FlatSymbolRefAttr> definitionAliases;
};

} // namespace acir::ac

#endif
