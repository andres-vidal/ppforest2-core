#include "models/strategies/grouping/ByCutpoint.hpp"

#include "models/strategies/NodeContext.hpp"
#include "models/strategies/grouping/Sides.hpp"
#include "utils/Invariant.hpp"
#include "utils/JsonReader.hpp"

#include <nlohmann/json.hpp>

using namespace ppforest2::types;
using namespace ppforest2::stats;

namespace ppforest2::grouping {
  nlohmann::json ByCutpoint::to_json() const {
    return {{"name", "by_cutpoint"}};
  }

  GroupPartition ByCutpoint::compute_init(OutcomeVector const& y) const {
    return range_partition(0, static_cast<int>(y.size()) - 1);
  }

  void ByCutpoint::compute(NodeContext& ctx, stats::RNG& /*rng*/) const {
    invariant(ctx.projector.has_value(), "ByCutpoint requires projector on NodeContext");
    invariant(ctx.cutpoint.has_value(), "ByCutpoint requires cutpoint on NodeContext");

    // The node owns a contiguous range of rows.
    FeatureVector const projected =
        ctx.x.middleRows(ctx.y.group_start(ctx.y.first_group()), ctx.y.total_size()) * ctx.projector.value();

    Sides sides;
    sides.reserve(static_cast<std::size_t>(projected.size()));

    for (Feature const value : projected) {
      sides.push_back(value < ctx.cutpoint.value() ? LOWER : UPPER);
    }

    split_range(ctx, sides);
  }

  Grouping::Ptr by_cutpoint() {
    return std::make_shared<ByCutpoint>();
  }

  Grouping::Ptr ByCutpoint::from_json(nlohmann::json const& j) {
    JsonReader{j, "by_cutpoint"}.only_keys({"name"});
    return by_cutpoint();
  }
}
