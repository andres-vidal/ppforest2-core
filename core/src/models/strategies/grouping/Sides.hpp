#pragma once

#include "stats/GroupPartition.hpp"

#include <vector>

namespace ppforest2 {
  struct NodeContext;
}

namespace ppforest2::grouping {
  /** @brief Child an observation goes to. */
  enum Side : int { LOWER = 0, UPPER = 1 };

  /** @brief Side of each observation of a node, in the order of its partition's blocks. */
  using Sides = std::vector<int>;

  /**
   * @brief Partition rows [start, end] for the next projection pursuit step.
   *
   * With at least 2 rows, splits them at the median into 2 groups: group 0
   * gets the first half, group 1 the second half. Assumes the rows are
   * already sorted by the continuous response within the range. With fewer
   * than 2 rows, returns a single group, which the stop rule turns into a leaf.
   */
  stats::GroupPartition range_partition(int start, int end);

  /**
   * @brief Split a node whose groups are labels.
   *
   * Reorders the rows of `x` and `y_vec` in place inside each group's block,
   * lower rows first, and gives each child the groups that reached it. If
   * every observation is on one side, both children get the whole node, which
   * `Grouping::split` detects as no progress.
   */
  void split_groups(NodeContext& ctx, Sides const& sides);

  /**
   * @brief Split a node that owns a contiguous range of rows sorted by a
   *        continuous response.
   *
   * Reorders the rows of `x` and `y_vec` in place, lower rows first, and
   * partitions each child's range with `range_partition`. The order within
   * each side is kept, so each child's range is still sorted. If every
   * observation is on one side, both children get the whole range.
   */
  void split_range(NodeContext& ctx, Sides const& sides);
}
