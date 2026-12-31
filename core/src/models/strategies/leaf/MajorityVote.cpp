#include "models/strategies/leaf/MajorityVote.hpp"
#include "models/strategies/NodeContext.hpp"

#include "utils/JsonReader.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <utility>

using namespace ppforest2::types;
using namespace ppforest2::stats;

namespace ppforest2::leaf {
  TreeLeaf::GroupCounts count_groups(GroupPartition const& y) {
    TreeLeaf::GroupCounts counts;

    for (auto const& group : y.groups) {
      counts[group] = y.group_size(group);
    }

    return counts;
  }

  nlohmann::json MajorityVote::to_json() const {
    return {{"name", "majority_vote"}};
  }

  TreeNode::Ptr MajorityVote::compute(NodeContext const& ctx, RNG& /*rng*/) const {
    TreeLeaf::GroupCounts group_counts = count_groups(ctx.y);

    // The first of the largest: on ties, the smallest label.
    auto const majority = std::max_element(group_counts.begin(), group_counts.end(), [](auto const& a, auto const& b) {
      return a.second < b.second;
    });
    auto const value    = static_cast<Outcome>(majority->first);

    return TreeLeaf::make(value, std::move(group_counts));
  }

  LeafStrategy::Ptr majority_vote() {
    return std::make_shared<MajorityVote>();
  }

  LeafStrategy::Ptr MajorityVote::from_json(nlohmann::json const& j) {
    JsonReader{j, "majority_vote"}.only_keys({"name"});
    return majority_vote();
  }
}
