#include "models/strategies/grouping/Sides.hpp"

#include "models/strategies/NodeContext.hpp"
#include "utils/Invariant.hpp"
#include "utils/RangeVector.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

using namespace ppforest2::stats;

namespace ppforest2::grouping {
  namespace {
    /**
     * @brief Move the lower rows of the block starting at @p start to its front.
     *
     * @param side  Side of the block's first row; the rest follow.
     * @return      Number of lower rows.
     */
    int lower_rows_first(NodeContext& ctx, int start, int n, Sides::const_iterator side) {
      std::vector<int> order = utils::range_vector(n);
      auto const first_upper =
          std::stable_partition(order.begin(), order.end(), [&](int i) { return *(side + i) == LOWER; });

      ctx.x.middleRows(start, n)  = ctx.x.middleRows(start, n)(order, Eigen::indexing::all).eval();
      ctx.y_vec.segment(start, n) = ctx.y_vec.segment(start, n)(order).eval();

      return static_cast<int>(std::distance(order.begin(), first_upper));
    }
  }

  GroupPartition range_partition(int start, int end) {
    int const n = end - start + 1;

    if (n < 2) {
      return GroupPartition(start, end);
    }

    return GroupPartition(start, end).bisect(start + n / 2);
  }

  void split_groups(NodeContext& ctx, Sides const& sides) {
    int const n = ctx.y.total_size();
    invariant(static_cast<int>(sides.size()) == n, "split_groups: expected one side per observation");

    GroupPartition::SplitSizes lower_sizes;
    int n_lower = 0;
    auto side   = sides.begin();

    for (auto const& g : ctx.y.groups) {
      int const size = ctx.y.group_size(g);
      lower_sizes[g] = lower_rows_first(ctx, ctx.y.group_start(g), size, side);
      n_lower += lower_sizes[g];
      side += size;
    }

    if (n_lower == 0 || n_lower == n) {
      ctx.lower_y_part.emplace(ctx.y);
      ctx.upper_y_part.emplace(ctx.y);
      return;
    }

    auto children = ctx.y.split(lower_sizes);
    ctx.lower_y_part.emplace(std::move(children.first));
    ctx.upper_y_part.emplace(std::move(children.second));
  }

  void split_range(NodeContext& ctx, Sides const& sides) {
    int const n = ctx.y.total_size();
    invariant(static_cast<int>(sides.size()) == n, "split_range: expected one side per observation");

    int const start   = ctx.y.group_start(ctx.y.first_group());
    int const end     = start + n - 1;
    int const n_lower = lower_rows_first(ctx, start, n, sides.begin());

    if (n_lower == 0 || n_lower == n) {
      GroupPartition const whole = range_partition(start, end);
      ctx.lower_y_part.emplace(whole);
      ctx.upper_y_part.emplace(whole);
      return;
    }

    ctx.lower_y_part.emplace(range_partition(start, start + n_lower - 1));
    ctx.upper_y_part.emplace(range_partition(start + n_lower, end));
  }
}
