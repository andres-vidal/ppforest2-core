#pragma once

#include "models/strategies/binarize/Binarization.hpp"
#include "models/strategies/custom/Node.hpp"
#include "models/strategies/cutpoint/Cutpoint.hpp"
#include "models/strategies/grouping/Grouping.hpp"
#include "models/strategies/leaf/LeafStrategy.hpp"
#include "models/strategies/pp/ProjectionPursuit.hpp"
#include "models/strategies/stop/StopRule.hpp"
#include "models/strategies/vars/VariableSelection.hpp"
#include "utils/UserError.hpp"

#include <functional>
#include <map>
#include <set>
#include <string>
#include <type_traits>
#include <utility>

#include <nlohmann/json.hpp>

namespace ppforest2::custom {
  using Params = std::map<std::string, double>;

  /** @brief Numeric parameters of a custom strategy: its `params` object, or none. */
  Params params_from_json(nlohmann::json const& j);

  /**
   * @brief A strategy that calls a function defined by the user under an id.
   *
   * The function is looked up when the strategy is created. A strategy whose
   * id is not defined can be created, so that a saved model loads and
   * predicts without the functions it was trained with; training with it is
   * an error.
   *
   * The function runs in the threads that train the forest.
   *
   * @tparam Base      Strategy family.
   * @tparam Pointer   Type of a pointer to the function.
   */
  template<typename Base, typename Pointer> class CustomStrategy : public Base {
  public:
    /** @brief The function, or an object called like it that keeps state. */
    using Function = std::function<std::remove_pointer_t<Pointer>>;

    std::string const id;
    Params const params;

    /** @brief Define the function of @p id, replacing any previous one. */
    static void define(std::string const& id, Function function) { functions()[id] = std::move(function); }

    nlohmann::json to_json() const override {
      nlohmann::json j = {{"name", "custom"}, {"id", id}};
      if (!params.empty()) {
        j["params"] = params;
      }
      return j;
    }

    std::string display_name() const override { return "Custom (" + id + ")"; }

    std::set<types::Mode> supported_modes() const override {
      return {types::Mode::Classification, types::Mode::Regression};
    }

  protected:
    CustomStrategy(std::string id, Params params)
        : id(std::move(id))
        , params(std::move(params))
        , function(find(this->id)) {}

    /** @brief Call the function; its errors name the strategy. */
    auto call(Node& node) const {
      check(function != nullptr, "is not defined. Define its function before training with it.");
      node.params = params;

      try {
        return function(node);
      } catch (std::exception const& e) {
        throw UserError(describe(std::string("failed: ") + e.what()));
      }
    }

    void check(bool condition, std::string const& problem) const {
      if (!condition) {
        throw UserError(describe(problem));
      }
    }

    /** @brief Check that there is one valid side per element. */
    void check_sides(std::vector<int> const& sides, int expected, std::string const& element) const {
      check_count(sides.size(), expected, "sides", element);
      for (int const side : sides) {
        check(side == LOWER || side == UPPER, "returned side " + std::to_string(side) + ", expected 0 or 1.");
      }
    }

    void check_count(std::size_t count, int expected, std::string const& what, std::string const& element) const {
      check(
          count == static_cast<std::size_t>(expected),
          "returned " + std::to_string(count) + " " + what + ", expected " + std::to_string(expected) + ", one per " +
              element + "."
      );
    }

  private:
    Function const function;

    std::string describe(std::string const& problem) const { return "Custom strategy '" + id + "' " + problem; }

    static std::map<std::string, Function>& functions() {
      static std::map<std::string, Function> defined;
      return defined;
    }

    static Function find(std::string const& id) {
      auto const it = functions().find(id);
      return it != functions().end() ? it->second : nullptr;
    }
  };

  class CustomVariableSelection : public CustomStrategy<vars::VariableSelection, VariablesFunction> {
  public:
    CustomVariableSelection(std::string id, Params params)
        : CustomStrategy(std::move(id), std::move(params)) {}

    static vars::VariableSelection::Ptr from_json(nlohmann::json const& j);
    PPFOREST2_REGISTER_STRATEGY(VariableSelection, "custom")

  protected:
    void compute(NodeContext& ctx, stats::RNG& rng) const override;
  };

  /** @brief A projection that is zero or not finite makes the node a degenerate leaf. */
  class CustomProjectionPursuit : public CustomStrategy<pp::ProjectionPursuit, ProjectionFunction> {
  public:
    CustomProjectionPursuit(std::string id, Params params)
        : CustomStrategy(std::move(id), std::move(params)) {}

    static pp::ProjectionPursuit::Ptr from_json(nlohmann::json const& j);
    PPFOREST2_REGISTER_STRATEGY(ProjectionPursuit, "custom")

  protected:
    void compute(NodeContext& ctx, stats::RNG& rng) const override;
  };

  class CustomBinarization : public CustomStrategy<binarize::Binarization, BinarizationFunction> {
  public:
    CustomBinarization(std::string id, Params params)
        : CustomStrategy(std::move(id), std::move(params)) {}

    static binarize::Binarization::Ptr from_json(nlohmann::json const& j);
    PPFOREST2_REGISTER_STRATEGY(Binarization, "custom")

  protected:
    void compute(NodeContext& ctx, stats::RNG& rng) const override;
  };

  /** @brief With `two_groups` false, the function accepts nodes with any number of groups. */
  class CustomCutpoint : public CustomStrategy<cutpoint::Cutpoint, CutpointFunction> {
  public:
    bool const two_groups;

    CustomCutpoint(std::string id, Params params, bool two_groups = true)
        : CustomStrategy(std::move(id), std::move(params))
        , two_groups(two_groups) {}

    static cutpoint::Cutpoint::Ptr from_json(nlohmann::json const& j);
    nlohmann::json to_json() const override;
    bool requires_two_groups() const override { return two_groups; }
    PPFOREST2_REGISTER_STRATEGY(Cutpoint, "custom")

  protected:
    void compute(NodeContext& ctx, stats::RNG& rng) const override;
  };

  /**
   * @brief The function gives the side of each observation; the partitions of
   *        the children follow from them.
   *
   * The mode is part of the strategy because it decides what the groups of a
   * node are: labels for classification, halves of the response for
   * regression.
   */
  class CustomGrouping : public CustomStrategy<grouping::Grouping, GroupingFunction> {
  public:
    types::Mode const mode;
    bool const two_groups;

    CustomGrouping(
        std::string id, Params params, types::Mode mode = types::Mode::Classification, bool two_groups = true
    )
        : CustomStrategy(std::move(id), std::move(params))
        , mode(mode)
        , two_groups(two_groups) {}

    static grouping::Grouping::Ptr from_json(nlohmann::json const& j);
    nlohmann::json to_json() const override;
    std::set<types::Mode> supported_modes() const override { return {mode}; }
    bool requires_two_groups() const override { return two_groups; }
    PPFOREST2_REGISTER_STRATEGY(Grouping, "custom")

  protected:
    stats::GroupPartition compute_init(types::OutcomeVector const& y) const override;
    void compute(NodeContext& ctx, stats::RNG& rng) const override;
  };

  class CustomStopRule : public CustomStrategy<stop::StopRule, StopFunction> {
  public:
    CustomStopRule(std::string id, Params params)
        : CustomStrategy(std::move(id), std::move(params)) {}

    static stop::StopRule::Ptr from_json(nlohmann::json const& j);
    PPFOREST2_REGISTER_STRATEGY(StopRule, "custom")

  protected:
    bool compute(NodeContext const& ctx, stats::RNG& rng) const override;
  };

  /** @brief The mode decides whether the function returns a group or a value. */
  class CustomLeaf : public CustomStrategy<leaf::LeafStrategy, LeafFunction> {
  public:
    types::Mode const mode;

    CustomLeaf(std::string id, Params params, types::Mode mode = types::Mode::Classification)
        : CustomStrategy(std::move(id), std::move(params))
        , mode(mode) {}

    static leaf::LeafStrategy::Ptr from_json(nlohmann::json const& j);
    nlohmann::json to_json() const override;
    std::set<types::Mode> supported_modes() const override { return {mode}; }
    PPFOREST2_REGISTER_STRATEGY(LeafStrategy, "custom")

  protected:
    TreeNode::Ptr compute(NodeContext const& ctx, stats::RNG& rng) const override;
  };
}
