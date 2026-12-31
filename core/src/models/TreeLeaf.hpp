#pragma once

#include "models/TreeNode.hpp"

#include <map>

namespace ppforest2 {
  /**
   * @brief Leaf node in a projection pursuit tree.
   *
   * Holds the prediction for every observation that reaches it: a group
   * label for classification, a continuous value for regression. A
   * classification leaf also holds how many training observations of each
   * group it was built from.
   */
  class TreeLeaf : public TreeNode {
  public:
    using Ptr = std::unique_ptr<TreeLeaf>;

    /** @brief Number of training observations of each group. */
    using GroupCounts = std::map<types::GroupId, int>;

    /** @brief The prediction: a group label, or a mean response for regression. */
    types::Outcome value;

    /** @brief Training observations of each group in the leaf. Empty for regression. */
    GroupCounts group_counts;

    explicit TreeLeaf(types::Outcome value, GroupCounts group_counts = {});

    void accept(TreeNode::Visitor& visitor) const override;

    /** @brief This leaf, whatever the observation. */
    TreeLeaf const& find_leaf(types::FeatureVector const& x) const override;

    /**
     * @brief Share of each group among the leaf's training observations.
     *
     * A leaf without counts gives its whole weight to `value`.
     */
    std::map<types::GroupId, types::Feature> proportions() const;

    bool equals(TreeNode const& other) const override;

    /** @brief Factory method that returns a unique_ptr to a new TreeLeaf. */
    static Ptr make(types::Outcome value, GroupCounts group_counts = {});
  };
}
