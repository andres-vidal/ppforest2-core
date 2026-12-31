#include "models/TreeLeaf.hpp"
#include "models/TreeBranch.hpp"

#include <memory>
#include <utility>

using namespace ppforest2::types;

namespace ppforest2 {
  TreeLeaf::TreeLeaf(Outcome value, GroupCounts group_counts)
      : value(value)
      , group_counts(std::move(group_counts)) {}

  void TreeLeaf::accept(TreeNode::Visitor& visitor) const {
    visitor.visit(*this);
  }

  TreeLeaf const& TreeLeaf::find_leaf(FeatureVector const& /*x*/) const {
    return *this;
  }

  std::map<GroupId, Feature> TreeLeaf::proportions() const {
    if (group_counts.empty()) {
      return {{static_cast<GroupId>(value), Feature(1)}};
    }

    int total = 0;
    for (auto const& [group, count] : group_counts) {
      total += count;
    }

    std::map<GroupId, Feature> result;
    for (auto const& [group, count] : group_counts) {
      result[group] = static_cast<Feature>(count) / static_cast<Feature>(total);
    }

    return result;
  }

  bool TreeLeaf::equals(TreeNode const& other) const {
    struct EqualsVisitor : TreeNode::Visitor {
      TreeLeaf const& self;
      bool result = false;

      explicit EqualsVisitor(TreeLeaf const& self)
          : self(self) {}

      void visit(TreeLeaf const& leaf) override {
        result = self.value == leaf.value && self.group_counts == leaf.group_counts;
      }
    };

    EqualsVisitor visitor(*this);
    other.accept(visitor);
    return visitor.result;
  }

  TreeLeaf::Ptr TreeLeaf::make(Outcome value, GroupCounts group_counts) {
    return std::make_unique<TreeLeaf>(value, std::move(group_counts));
  }
}
