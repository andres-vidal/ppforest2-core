#include "models/strategies/custom/Custom.hpp"

#include "models/TreeLeaf.hpp"
#include "models/strategies/NodeContext.hpp"
#include "models/strategies/grouping/Sides.hpp"
#include "models/strategies/leaf/MajorityVote.hpp"
#include "utils/JsonReader.hpp"
#include "utils/RangeVector.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <set>

using namespace ppforest2::types;
using namespace ppforest2::stats;

namespace ppforest2::custom {
  namespace {
    static_assert(LOWER == grouping::LOWER && UPPER == grouping::UPPER);

    Node make_node(NodeContext const& ctx, RNG& rng) {
      GroupPartition const& groups = ctx.active_partition();
      int const n                  = ctx.y.total_size();
      int const p                  = static_cast<int>(ctx.x.cols());

      Node node;
      node.variables = ctx.var_selection ? ctx.var_selection->selected_cols : utils::range_vector(p);
      node.x         = ctx.y.data(ctx.x(Eigen::indexing::all, node.variables));
      node.response  = ctx.y.data(ctx.y_vec);
      node.depth     = ctx.depth;
      node.n_total   = static_cast<int>(ctx.x.rows());
      node.n_groups  = static_cast<int>(groups.groups.size());
      node.uniform   = [&rng]() {
        return std::ldexp(static_cast<double>(rng()), -32);
      };

      std::map<GroupId, int> codes;
      for (auto const& group : groups.groups) {
        int const code = static_cast<int>(std::distance(groups.groups.begin(), groups.groups.find(group)));

        for (auto const& label : groups.subgroups.at(group)) {
          codes[label] = code;
        }

        if (ctx.lower_group == group) {
          node.lower_group = code;
        }
      }

      node.group.resize(n);
      int row = 0;
      for (auto const& label : ctx.y.groups) {
        int const size = ctx.y.group_size(label);
        node.group.segment(row, size).setConstant(codes.at(label));
        row += size;
      }

      if (ctx.projector) {
        node.projected = ctx.y.data(ctx.x) * ctx.projector.value();
      }

      if (ctx.cutpoint) {
        node.cutpoint = ctx.cutpoint.value();
      }

      return node;
    }

    std::string id_from_json(nlohmann::json const& j) {
      return JsonReader{j, "custom"}.require<std::string>("id");
    }

    Mode mode_of(nlohmann::json const& j) {
      return mode_from_string(JsonReader{j, "custom"}.optional<std::string>("mode", "classification"));
    }

    bool two_groups_of(nlohmann::json const& j) {
      return JsonReader{j, "custom"}.optional<bool>("two_groups", true);
    }
  }

  Params params_from_json(nlohmann::json const& j) {
    Params params;

    if (j.contains("params")) {
      JsonReader const reader = JsonReader{j, "custom"}.at("params");
      reader.require_object();

      for (auto const& item : reader.json().items()) {
        params[item.key()] = reader.require_number(item.key());
      }
    }

    return params;
  }

  // -- Variable selection ----------------------------------------------------

  vars::VariableSelection::Ptr CustomVariableSelection::from_json(nlohmann::json const& j) {
    JsonReader{j, "custom"}.only_keys({"name", "id", "params"});
    return std::make_shared<CustomVariableSelection>(id_from_json(j), params_from_json(j));
  }

  void CustomVariableSelection::compute(NodeContext& ctx, RNG& rng) const {
    Node node       = make_node(ctx, rng);
    auto const cols = call(node);
    int const p     = static_cast<int>(ctx.x.cols());
    std::set<int> const distinct(cols.begin(), cols.end());

    check(!cols.empty(), "selected no variables.");
    check(distinct.size() == cols.size(), "selected a variable more than once.");
    check(
        *distinct.begin() >= 0 && *distinct.rbegin() < p,
        "selected a variable out of range; expected 0 to " + std::to_string(p - 1) + "."
    );

    ctx.var_selection = vars::VariableSelection::Result(cols, static_cast<std::size_t>(p));
  }

  // -- Projection pursuit ----------------------------------------------------

  pp::ProjectionPursuit::Ptr CustomProjectionPursuit::from_json(nlohmann::json const& j) {
    JsonReader{j, "custom"}.only_keys({"name", "id", "params"});
    return std::make_shared<CustomProjectionPursuit>(id_from_json(j), params_from_json(j));
  }

  void CustomProjectionPursuit::compute(NodeContext& ctx, RNG& rng) const {
    Node node               = make_node(ctx, rng);
    auto const projection   = call(node);
    auto const& coefficient = projection.coefficients;

    check_count(
        static_cast<std::size_t>(coefficient.size()), static_cast<int>(node.x.cols()), "coefficients", "variable"
    );

    if (!coefficient.allFinite() || coefficient.isZero(0) || !std::isfinite(projection.index)) {
      ctx.aborted = true;
      return;
    }

    ctx.projector      = ctx.var_selection.value().expand(pp::normalize(coefficient));
    ctx.pp_index_value = projection.index;
  }

  // -- Binarization ----------------------------------------------------------

  binarize::Binarization::Ptr CustomBinarization::from_json(nlohmann::json const& j) {
    JsonReader{j, "custom"}.only_keys({"name", "id", "params"});
    return std::make_shared<CustomBinarization>(id_from_json(j), params_from_json(j));
  }

  void CustomBinarization::compute(NodeContext& ctx, RNG& rng) const {
    Node node        = make_node(ctx, rng);
    auto const sides = call(node);
    check_sides(sides, node.n_groups, "group");

    std::map<GroupId, GroupId> mapping;
    auto side = sides.begin();
    for (auto const& group : ctx.y.groups) {
      mapping[group] = *side++;
    }

    ctx.y_bin.emplace(ctx.y.remap(mapping));
  }

  // -- Cutpoint --------------------------------------------------------------

  cutpoint::Cutpoint::Ptr CustomCutpoint::from_json(nlohmann::json const& j) {
    JsonReader{j, "custom"}.only_keys({"name", "id", "params", "two_groups"});
    return std::make_shared<CustomCutpoint>(id_from_json(j), params_from_json(j), two_groups_of(j));
  }

  nlohmann::json CustomCutpoint::to_json() const {
    auto j          = CustomStrategy::to_json();
    j["two_groups"] = two_groups;
    return j;
  }

  void CustomCutpoint::compute(NodeContext& ctx, RNG& rng) const {
    Node node            = make_node(ctx, rng);
    float const cutpoint = call(node);
    check(std::isfinite(cutpoint), "returned a cutpoint that is not finite.");
    ctx.cutpoint = cutpoint;
  }

  // -- Grouping --------------------------------------------------------------

  grouping::Grouping::Ptr CustomGrouping::from_json(nlohmann::json const& j) {
    JsonReader{j, "custom"}.only_keys({"name", "id", "params", "mode", "two_groups"});
    return std::make_shared<CustomGrouping>(id_from_json(j), params_from_json(j), mode_of(j), two_groups_of(j));
  }

  nlohmann::json CustomGrouping::to_json() const {
    auto j          = CustomStrategy::to_json();
    j["mode"]       = types::to_string(mode);
    j["two_groups"] = two_groups;
    return j;
  }

  GroupPartition CustomGrouping::compute_init(OutcomeVector const& y) const {
    return mode == Mode::Regression ? grouping::range_partition(0, static_cast<int>(y.size()) - 1) : GroupPartition(y);
  }

  void CustomGrouping::compute(NodeContext& ctx, RNG& rng) const {
    Node node        = make_node(ctx, rng);
    auto const sides = call(node);
    check_sides(sides, ctx.y.total_size(), "observation");

    if (mode == Mode::Regression) {
      grouping::split_range(ctx, sides);
    } else {
      grouping::split_groups(ctx, sides);
    }
  }

  // -- Stop rule -------------------------------------------------------------

  stop::StopRule::Ptr CustomStopRule::from_json(nlohmann::json const& j) {
    JsonReader{j, "custom"}.only_keys({"name", "id", "params"});
    return std::make_shared<CustomStopRule>(id_from_json(j), params_from_json(j));
  }

  bool CustomStopRule::compute(NodeContext const& ctx, RNG& rng) const {
    Node node = make_node(ctx, rng);
    return call(node);
  }

  // -- Leaf ------------------------------------------------------------------

  leaf::LeafStrategy::Ptr CustomLeaf::from_json(nlohmann::json const& j) {
    JsonReader{j, "custom"}.only_keys({"name", "id", "params", "mode"});
    return std::make_shared<CustomLeaf>(id_from_json(j), params_from_json(j), mode_of(j));
  }

  nlohmann::json CustomLeaf::to_json() const {
    auto j    = CustomStrategy::to_json();
    j["mode"] = types::to_string(mode);
    return j;
  }

  TreeNode::Ptr CustomLeaf::compute(NodeContext const& ctx, RNG& rng) const {
    // A node that could not be split comes here with the results of the steps
    // that did run. The leaf is about the node itself, so it sees none.
    Node node         = make_node(NodeContext(ctx.x, ctx.y, ctx.y_vec, ctx.depth), rng);
    float const value = call(node);

    if (mode == Mode::Regression) {
      check(std::isfinite(value), "returned a prediction that is not finite.");
      return TreeLeaf::make(value);
    }

    bool const is_group = value >= 0 && value < static_cast<float>(node.n_groups) && std::floor(value) == value;
    check(
        is_group, "returned a group that is not in the leaf; expected 0 to " + std::to_string(node.n_groups - 1) + "."
    );

    GroupId const group = *std::next(ctx.y.groups.begin(), static_cast<int>(value));
    return TreeLeaf::make(static_cast<Outcome>(group), leaf::count_groups(ctx.y));
  }
}
