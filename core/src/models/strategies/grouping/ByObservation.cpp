#include "models/strategies/grouping/ByObservation.hpp"

#include "models/strategies/NodeContext.hpp"
#include "models/strategies/grouping/Sides.hpp"
#include "utils/Invariant.hpp"
#include "utils/JsonReader.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iterator>
#include <vector>

using namespace ppforest2::types;
using namespace ppforest2::stats;

namespace ppforest2::grouping {
  nlohmann::json ByObservation::to_json() const {
    return {{"name", "by_observation"}};
  }

  GroupPartition ByObservation::compute_init(OutcomeVector const& y) const {
    return GroupPartition(y);
  }

  void ByObservation::compute(NodeContext& ctx, RNG& /*rng*/) const {
    invariant(ctx.projector.has_value(), "ByObservation requires projector on NodeContext");
    invariant(ctx.cutpoint.has_value(), "ByObservation requires cutpoint on NodeContext");

    Sides sides;
    sides.reserve(static_cast<std::size_t>(ctx.y.total_size()));

    for (auto const& g : ctx.y.groups) {
      FeatureVector const projected =
          ctx.x.middleRows(ctx.y.group_start(g), ctx.y.group_size(g)) * ctx.projector.value();

      for (Feature const value : projected) {
        sides.push_back(value < ctx.cutpoint.value() ? LOWER : UPPER);
      }
    }

    split_groups(ctx, sides);
  }

  Grouping::Ptr by_observation() {
    return std::make_shared<ByObservation>();
  }

  Grouping::Ptr ByObservation::from_json(nlohmann::json const& j) {
    JsonReader{j, "by_observation"}.only_keys({"name"});
    return by_observation();
  }
}
