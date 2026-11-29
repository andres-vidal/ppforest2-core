#include "models/strategies/cutpoint/BetweenCenters.hpp"

#include "models/strategies/NodeContext.hpp"
#include "stats/Stats.hpp"
#include "utils/Invariant.hpp"
#include "utils/JsonReader.hpp"
#include "utils/NameTable.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <iterator>

using namespace ppforest2::types;
using namespace ppforest2::stats;

namespace ppforest2::cutpoint {
  namespace {
    constexpr auto center_names = utils::name_table<Center>({
        {Center::Mean, "mean"},
        {Center::Median, "median"},
    });

    constexpr auto weight_names = utils::name_table<Weight>({
        {Weight::None, "none"},
        {Weight::Size, "size"},
        {Weight::Spread, "spread"},
        {Weight::StandardError, "standard_error"},
    });

    // What the cutpoint needs to know about one projected group.
    struct GroupStatistics {
      Feature center = 0;
      Feature spread = 0;
      Feature size   = 0;
    };

    GroupStatistics statistics_of(FeatureVector const& projected, Center center) {
      GroupStatistics statistics;
      statistics.size = static_cast<Feature>(projected.size());

      // A constant group is centered on its value with no spread. Its float
      // mean can differ from that value by rounding, which would give it a
      // small spread and keep the rule without spread from applying.
      if (projected.minCoeff() == projected.maxCoeff()) {
        statistics.center = projected(0);
        return statistics;
      }

      // The median and the interquartile range use `stats::quantile`, the
      // definition PPforest gets from R's `quantile()`.
      statistics.center = stats::center(projected, center);
      statistics.spread = stats::spread(projected, center);

      return statistics;
    }

    Feature weight_of(GroupStatistics const& group, Weight weight) {
      switch (weight) {
        case Weight::None: return 1;
        case Weight::Size: return group.size;
        case Weight::Spread: return group.spread;
        case Weight::StandardError: return group.spread / std::sqrt(group.size);
      }

      return 1;
    }

    // A group without spread has weight 0, which would put the cutpoint on
    // the other group's center; the rule without the spread is used instead.
    Weight without_spread(Weight weight) {
      return weight == Weight::StandardError ? Weight::Size : Weight::None;
    }

    bool uses_spread(Weight weight) {
      return weight == Weight::Spread || weight == Weight::StandardError;
    }
  }

  BetweenCenters::BetweenCenters(Center center, Weight weight)
      : center(center)
      , weight(weight) {}

  nlohmann::json BetweenCenters::to_json() const {
    return {
        {"name", "between_centers"}, {"center", center_names.name_of(center)}, {"weight", weight_names.name_of(weight)}
    };
  }

  std::string BetweenCenters::display_name() const {
    std::string const center_name = center_names.name_of(center);
    std::string const weight_name = weight_names.name_of(weight);

    return "Between " + center_name + "s (weight: " + weight_name + ")";
  }

  void BetweenCenters::compute(NodeContext& ctx, RNG& /*rng*/) const {
    invariant(ctx.projector.has_value(), "BetweenCenters requires projector on NodeContext");
    auto const& y_part    = ctx.active_partition();
    auto const& projector = ctx.projector.value();
    auto const g1         = *y_part.groups.begin();
    auto const g2         = *std::next(y_part.groups.begin());

    FeatureVector const projected_1 = ctx.x(y_part.group_indices(g1), Eigen::indexing::all) * projector;
    FeatureVector const projected_2 = ctx.x(y_part.group_indices(g2), Eigen::indexing::all) * projector;

    GroupStatistics const group_1 = statistics_of(projected_1, center);
    GroupStatistics const group_2 = statistics_of(projected_2, center);

    bool const no_spread = uses_spread(weight) && (group_1.spread == 0 || group_2.spread == 0);
    Weight const applied = no_spread ? without_spread(weight) : weight;

    Feature const w1 = weight_of(group_1, applied);
    Feature const w2 = weight_of(group_2, applied);

    ctx.cutpoint = (group_1.center * w2 + group_2.center * w1) / (w1 + w2);
  }

  Cutpoint::Ptr between_centers(Center center, Weight weight) {
    return std::make_shared<BetweenCenters>(center, weight);
  }

  Cutpoint::Ptr BetweenCenters::from_json(nlohmann::json const& j) {
    JsonReader const r{j, "between_centers"};
    r.only_keys({"name", "center", "weight"});

    // Both are optional: the midpoint of the means is the cutpoint by default.
    auto const center = r.contains("center") ? r.require_enum("center", center_names) : Center::Mean;
    auto const weight = r.contains("weight") ? r.require_enum("weight", weight_names) : Weight::None;

    return between_centers(center, weight);
  }
}
