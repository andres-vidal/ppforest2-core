/**
 * @file Custom.test.cpp
 * @brief Strategies whose computation is a function defined outside ppforest2.
 */
#include <gtest/gtest.h>

#include "io/IO.hpp"
#include "models/ClassificationForest.hpp"
#include "models/Forest.hpp"
#include "models/Model.hpp"
#include "models/TrainingSpec.hpp"
#include "models/TreeLeaf.hpp"
#include "models/strategies/custom/Custom.hpp"
#include "serialization/Json.hpp"
#include "stats/Stats.hpp"
#include "test/NodeContextFixture.hpp"
#include "utils/Macros.hpp"
#include "utils/UserError.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

using namespace ppforest2;
using namespace ppforest2::custom;
using namespace ppforest2::stats;
using namespace ppforest2::test;
using namespace ppforest2::types;
using json = nlohmann::json;

#ifndef PPFOREST2_DATA_DIR
#error "PPFOREST2_DATA_DIR must be defined"
#endif

namespace {
  std::string const DATA_DIR = PPFOREST2_DATA_DIR;

  // -- Functions equivalent to built-in strategies ---------------------------

  std::vector<float> group_means(Node const& node) {
    std::vector<float> means;
    for (int g = 0; g < node.n_groups; ++g) {
      float sum = 0;
      int count = 0;
      for (Eigen::Index i = 0; i < node.group.size(); ++i) {
        if (node.group(i) == g) {
          sum += node.projected(i);
          ++count;
        }
      }
      means.push_back(sum / static_cast<float>(count));
    }
    return means;
  }

  std::vector<int> all_variables(Node const& node) {
    std::vector<int> variables(static_cast<std::size_t>(node.x.cols()));
    std::iota(variables.begin(), variables.end(), 0);
    return variables;
  }

  std::vector<int> random_variables(Node const& node) {
    auto variables  = all_variables(node);
    auto const size = variables.size();
    auto const k    = static_cast<std::size_t>(node.params.at("count"));
    for (std::size_t i = 0; i < k; ++i) {
      std::swap(variables[i], variables[i + static_cast<std::size_t>(node.uniform() * static_cast<double>(size - i))]);
    }
    variables.resize(k);
    return variables;
  }

  /** The difference between the means of the first and the last group. */
  Projection mean_difference(Node const& node) {
    Eigen::VectorXf difference = Eigen::VectorXf::Zero(node.x.cols());
    int const last             = node.n_groups - 1;
    auto const n_first         = static_cast<float>((node.group.array() == 0).count());
    auto const n_last          = static_cast<float>((node.group.array() == last).count());
    for (Eigen::Index i = 0; i < node.x.rows(); ++i) {
      if (node.group(i) == 0) {
        difference += node.x.row(i).transpose() / n_first;
      } else if (node.group(i) == last) {
        difference -= node.x.row(i).transpose() / n_last;
      }
    }
    return {difference, difference.norm()};
  }

  std::vector<int> largest_gap(Node const& node) {
    auto const means = group_means(node);
    auto sorted      = means;
    std::stable_sort(sorted.begin(), sorted.end());
    float gap   = -1;
    float upper = sorted.front();
    for (std::size_t i = 1; i < sorted.size(); ++i) {
      if (sorted[i] - sorted[i - 1] > gap) {
        gap   = sorted[i] - sorted[i - 1];
        upper = sorted[i];
      }
    }
    std::vector<int> sides;
    for (float const mean : means) {
      sides.push_back(mean < upper ? LOWER : UPPER);
    }
    return sides;
  }

  float midpoint(Node const& node) {
    auto const means = group_means(node);
    return (means[0] + means[1]) / 2;
  }

  float overall_mean(Node const& node) {
    return node.projected.mean();
  }

  std::vector<int> by_label(Node const& node) {
    std::vector<int> sides;
    for (int const group : node.group) {
      sides.push_back(group == node.lower_group ? LOWER : UPPER);
    }
    return sides;
  }

  std::vector<int> by_observation(Node const& node) {
    std::vector<int> sides;
    for (float const value : node.projected) {
      sides.push_back(value < node.cutpoint ? LOWER : UPPER);
    }
    return sides;
  }

  bool pure_node(Node const& node) {
    return node.n_groups < 2;
  }

  bool min_size(Node const& node) {
    return static_cast<double>(node.x.rows()) < node.params.at("size");
  }

  float majority(Node const& node) {
    std::vector<int> counts(static_cast<std::size_t>(node.n_groups));
    for (int const group : node.group) {
      ++counts[static_cast<std::size_t>(group)];
    }
    return static_cast<float>(std::distance(counts.begin(), std::max_element(counts.begin(), counts.end())));
  }

  float mean_response(Node const& node) {
    return static_cast<float>(node.response.cast<double>().mean());
  }

  // -- Functions that fail ---------------------------------------------------

  Projection throws(Node const& /*node*/) {
    throw std::runtime_error("no luck");
  }

  template<int N> Projection n_coefficients(Node const& /*node*/) {
    return {Eigen::VectorXf::Ones(N), 1};
  }

  Projection zeros(Node const& node) {
    return {Eigen::VectorXf::Zero(node.x.cols()), 0};
  }

  Projection not_finite(Node const& node) {
    return {Eigen::VectorXf::Constant(node.x.cols(), std::numeric_limits<float>::quiet_NaN()), 0};
  }

  template<int... V> std::vector<int> values(Node const& /*node*/) {
    return {V...};
  }

  template<int V> float value(Node const& /*node*/) {
    return static_cast<float>(V);
  }

  float half(Node const& /*node*/) {
    return 0.5F;
  }

  float not_a_number(Node const& /*node*/) {
    return std::numeric_limits<float>::quiet_NaN();
  }

  void define_all() {
    CustomVariableSelection::define("all", all_variables);
    CustomVariableSelection::define("random", random_variables);
    CustomProjectionPursuit::define("mean_difference", mean_difference);
    CustomBinarization::define("largest_gap", largest_gap);
    CustomCutpoint::define("midpoint", midpoint);
    CustomCutpoint::define("overall_mean", overall_mean);
    CustomGrouping::define("by_label", by_label);
    CustomGrouping::define("by_observation", by_observation);
    CustomStopRule::define("pure_node", pure_node);
    CustomStopRule::define("min_size", min_size);
    CustomLeaf::define("majority", majority);
    CustomLeaf::define("mean_response", mean_response);
    CustomProjectionPursuit::define("throws", throws);
  }

  json spec_of(std::string const& id, json const& extra = json::object()) {
    json j = {{"name", "custom"}, {"id", id}};
    j.update(extra);
    return j;
  }

  Model::Ptr train(json config, std::string const& dataset) {
    auto const mode   = mode_from_string(config.value("mode", "classification"));
    auto const folder = mode == Mode::Regression ? "/regression/" : "/classification/";
    auto data         = io::csv::read_sorted(DATA_DIR + folder + dataset + ".csv", mode);
    config["size"]    = config.value("size", 10);
    return Model::train(*TrainingSpec::from_json(config), data.x, data.y);
  }

  json trees(Model const& model) {
    return serialization::to_json(model)["model"];
  }

  /** Error message of @p action, or an empty string if there is none. */
  template<typename F> std::string error_of(F const& action) {
    try {
      action();
    } catch (UserError const& e) {
      return e.what();
    }
    return "";
  }

  struct CustomStrategies : testing::Test {
    // Four observations of group 0 and two of group 3.
    NodeContextFixture f{MAT(Feature, rows(6), 1, 9, 2, 9, 3, 8, 4, 8, 7, 1, 8, 2), VEC(GroupId, 0, 0, 0, 0, 3, 3)};

    static void SetUpTestSuite() { define_all(); }

    void project() {
      vars::all()->select(f.ctx, f.rng);
      f.ctx.projector      = FeatureVector(VEC(Feature, 1, 0));
      f.ctx.pp_index_value = 1;
    }

    void cut() {
      project();
      cutpoint::between_centers()->locate(f.ctx, f.rng);
    }
  };

  struct Equivalence {
    std::string name;
    std::string dataset;
    json builtin;
    json custom_strategy;
  };

  void PrintTo(Equivalence const& equivalence, std::ostream* os) {
    *os << equivalence.name;
  }

  struct CustomEquivalence : testing::TestWithParam<Equivalence> {
    static void SetUpTestSuite() { define_all(); }
  };
}

// ---------------------------------------------------------------------------
// Same trees as the built-in strategies
// ---------------------------------------------------------------------------

TEST_P(CustomEquivalence, SameForest) {
  auto const& [name, dataset, builtin, custom_strategy] = GetParam();
  EXPECT_EQ(trees(*train(builtin, dataset)), trees(*train(custom_strategy, dataset)));
}

namespace {
  json const TWO_VARS       = {{"name", "uniform"}, {"count", 2}};
  json const BY_OBSERVATION = {{"name", "by_observation"}};
  json const MIN_SIZE       = {{"name", "min_size"}, {"min_size", 10}};
  json const PURE_NODE      = {{"name", "pure_node"}};

  json with(json base, json const& strategies) {
    base.update(strategies);
    return base;
  }

  json any(json const& a, json const& b) {
    return {{"name", "any"}, {"rules", json::array({a, b})}};
  }

  json const FOREST     = {{"vars", TWO_VARS}};
  json const REGRESSION = {{"mode", "regression"}, {"vars", TWO_VARS}};
  json const OBSERVED   = with(FOREST, {{"grouping", BY_OBSERVATION}, {"stop", any(PURE_NODE, MIN_SIZE)}});
}

INSTANTIATE_TEST_SUITE_P(
    Families,
    CustomEquivalence,
    testing::Values(
        Equivalence{"Vars", "glass", json::object(), {{"vars", spec_of("all")}}},
        Equivalence{"Binarize", "glass", FOREST, with(FOREST, {{"binarize", spec_of("largest_gap")}})},
        Equivalence{"GroupingByLabel", "glass", FOREST, with(FOREST, {{"grouping", spec_of("by_label")}})},
        Equivalence{
            "GroupingByObservation",
            "glass",
            OBSERVED,
            with(OBSERVED, {{"grouping", spec_of("by_observation", {{"two_groups", false}})}})
        },
        Equivalence{"Stop", "glass", FOREST, with(FOREST, {{"stop", spec_of("pure_node")}})},
        Equivalence{
            "StopInsideAny",
            "glass",
            OBSERVED,
            with(OBSERVED, {{"stop", any(PURE_NODE, spec_of("min_size", {{"params", {{"size", 10}}}}))}})
        },
        Equivalence{"Leaf", "glass", OBSERVED, with(OBSERVED, {{"leaf", spec_of("majority")}})},
        Equivalence{
            "RegressionGrouping",
            "mtcars",
            REGRESSION,
            with(REGRESSION, {{"grouping", spec_of("by_observation", {{"mode", "regression"}})}})
        },
        Equivalence{
            "RegressionLeaf",
            "mtcars",
            REGRESSION,
            with(REGRESSION, {{"leaf", spec_of("mean_response", {{"mode", "regression"}})}})
        }
    ),
    [](auto const& info) { return info.param.name; }
);

// ---------------------------------------------------------------------------
// The seven families together
// ---------------------------------------------------------------------------

namespace {
  json all_custom() {
    return {
        {"pp", spec_of("mean_difference")},
        {"vars", spec_of("random", {{"params", {{"count", 3}}}})},
        {"binarize", spec_of("largest_gap")},
        {"cutpoint", spec_of("midpoint")},
        {"grouping", spec_of("by_label")},
        {"stop", spec_of("pure_node")},
        {"leaf", spec_of("majority")},
    };
  }
}

TEST_F(CustomStrategies, SameForestWithAnyNumberOfThreads) {
  auto const one  = train(with(all_custom(), {{"threads", 1}}), "glass");
  auto const four = train(with(all_custom(), {{"threads", 4}}), "glass");
  EXPECT_EQ(trees(*one), trees(*four));
}

/* Without binarization, the cutpoint and the grouping see every group. */
TEST_F(CustomStrategies, NodeWithManyGroups) {
  json const spec = {
      {"binarize", {{"name", "none"}}},
      {"cutpoint", spec_of("overall_mean", {{"two_groups", false}})},
      {"grouping", spec_of("by_observation", {{"two_groups", false}})},
      {"stop", any(PURE_NODE, MIN_SIZE)},
  };
  auto const data  = io::csv::read_sorted(DATA_DIR + "/classification/iris.csv");
  auto const model = train(spec, "iris");
  EXPECT_LT(error_rate(model->predict(data.x), data.y), 0.1);
}

TEST_F(CustomStrategies, TwoGroupCutpointWithoutBinarizationIsAnError) {
  json const spec = {{"binarize", {{"name", "none"}}}, {"cutpoint", spec_of("midpoint")}, {"grouping", BY_OBSERVATION}};
  EXPECT_THROW(TrainingSpec::from_json(spec), UserError);
}

TEST_F(CustomStrategies, ModeOfTheStrategyMustMatch) {
  EXPECT_THROW(TrainingSpec::from_json({{"mode", "regression"}, {"leaf", spec_of("mean_response")}}), UserError);
  EXPECT_THROW(TrainingSpec::from_json({{"leaf", spec_of("majority", {{"mode", "regression"}})}}), UserError);
}

// ---------------------------------------------------------------------------
// What the function sees
// ---------------------------------------------------------------------------

namespace {
  Node seen;

  bool look(Node const& node) {
    seen = node;
    return false;
  }

  std::vector<int> look_grouping(Node const& node) {
    seen = node;
    return by_label(node);
  }

  float look_leaf(Node const& node) {
    seen = node;
    return 1;
  }
}

TEST_F(CustomStrategies, NodeBeforeTheSplit) {
  CustomStopRule::define("look", look);
  EXPECT_FALSE(CustomStopRule("look", {{"a", 2.5}}).should_stop(f.ctx, f.rng));

  EXPECT_EQ(seen.x, f.x);
  EXPECT_EQ(seen.variables, (std::vector<int>{0, 1}));
  EXPECT_EQ(seen.group, VEC(int, 0, 0, 0, 0, 1, 1));
  EXPECT_EQ(seen.n_groups, 2);
  EXPECT_EQ(seen.response, VEC(float, 0, 0, 0, 0, 3, 3));
  EXPECT_EQ(seen.n_total, 6);
  EXPECT_EQ(seen.projected.size(), 0);
  EXPECT_EQ(seen.lower_group, -1);
  EXPECT_EQ(seen.params.at("a"), 2.5);
}

TEST_F(CustomStrategies, NodeInTheGrouping) {
  CustomGrouping::define("look", look_grouping);
  f.ctx.var_selection  = vars::VariableSelection::Result({1}, 2);
  f.ctx.projector      = FeatureVector(VEC(Feature, 0, 1));
  f.ctx.pp_index_value = 1;
  cutpoint::between_centers()->locate(f.ctx, f.rng);
  CustomGrouping("look", {}).split(f.ctx, f.rng);

  EXPECT_EQ(seen.x, f.x.col(1));
  EXPECT_EQ(seen.variables, std::vector<int>{1});
  EXPECT_EQ(seen.projected, f.x.col(1));
  EXPECT_FLOAT_EQ(seen.cutpoint, 5);
  EXPECT_EQ(seen.lower_group, 1);
  EXPECT_EQ(f.ctx.lower_y_part->groups, std::set<GroupId>{3});
}

/* A node that could not be split is a leaf with its own groups, not the binarized ones. */
TEST_F(CustomStrategies, LeafOfANodeThatCouldNotBeSplit) {
  CustomLeaf::define("look", look_leaf);
  NodeContextFixture three(MAT(Feature, rows(3), 1, 2, 3), VEC(GroupId, 1, 4, 5));
  three.ctx.y_bin.emplace(three.y_part.remap({{1, 0}, {4, 1}, {5, 1}}));

  auto const leaf = CustomLeaf("look", {}).create_leaf(three.ctx, three.rng);

  EXPECT_EQ(seen.n_groups, 3);
  EXPECT_EQ(dynamic_cast<TreeLeaf const&>(*leaf), TreeLeaf(4, {{1, 1}, {4, 1}, {5, 1}}));
}

TEST_F(CustomStrategies, UniformIsReproducible) {
  CustomVariableSelection const one("random", {{"count", 1}});
  RNG a(7);
  RNG b(7);
  for (int i = 0; i < 20; ++i) {
    one.select(f.ctx, a);
    auto const first = f.ctx.var_selection->selected_cols;
    f.ctx.var_selection.reset();
    one.select(f.ctx, b);
    EXPECT_EQ(first, f.ctx.var_selection->selected_cols);
    f.ctx.var_selection.reset();
  }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

TEST_F(CustomStrategies, FunctionCanKeepState) {
  int calls = 0;
  CustomStopRule::define("count", [&calls](Node const&) {
    ++calls;
    return true;
  });
  CustomStopRule const rule("count", {});

  EXPECT_TRUE(rule.should_stop(f.ctx, f.rng));
  EXPECT_TRUE(rule.should_stop(f.ctx, f.rng));
  EXPECT_EQ(calls, 2);
}

TEST_F(CustomStrategies, ErrorOfTheFunctionNamesTheStrategy) {
  json const spec = {{"pp", spec_of("throws")}, {"threads", 4}};
  EXPECT_EQ(error_of([&] { train(spec, "iris"); }), "Custom strategy 'throws' failed: no luck");
}

TEST_F(CustomStrategies, ForestStopsAtTheFirstError) {
  int calls = 0;
  CustomProjectionPursuit::define("count", [&calls](Node const&) -> Projection {
    ++calls;
    throw std::runtime_error("call " + std::to_string(calls));
  });

  json const spec = {{"pp", spec_of("count")}, {"threads", 1}};
  EXPECT_EQ(error_of([&] { train(spec, "iris"); }), "Custom strategy 'count' failed: call 1");
  EXPECT_EQ(calls, 1);
}

TEST_F(CustomStrategies, UndefinedFunctionFailsOnlyWhenTraining) {
  json const spec = {{"pp", spec_of("nobody")}};
  EXPECT_NO_THROW(TrainingSpec::from_json(spec));
  EXPECT_EQ(
      error_of([&] { train(spec, "iris"); }),
      "Custom strategy 'nobody' is not defined. Define its function before training with it."
  );
}

TEST_F(CustomStrategies, SavedModelPredictsWithoutTheFunction) {
  auto const data = io::csv::read_sorted(DATA_DIR + "/classification/iris.csv");
  serialization::Export<Model::Ptr> saved{
      train({{"pp", spec_of("mean_difference")}}, "iris"), data.group_names, nullptr, 150, 4, data.feature_names
  };
  json j                  = saved.to_json();
  j["config"]["pp"]["id"] = "nobody";

  auto const loaded = j.get<serialization::Export<Model::Ptr>>();
  EXPECT_EQ(loaded.model->predict(data.x), saved.model->predict(data.x));
}

TEST_F(CustomStrategies, WrongNumberOfCoefficients) {
  CustomProjectionPursuit::define("one", n_coefficients<1>);
  vars::all()->select(f.ctx, f.rng);
  EXPECT_EQ(
      error_of([&] { CustomProjectionPursuit("one", {}).optimize(f.ctx, f.rng); }),
      "Custom strategy 'one' returned 1 coefficients, expected 2, one per variable."
  );
}

/* No projection is a node that cannot be split, not an error. */
TEST_F(CustomStrategies, ProjectionNotFoundAbortsTheNode) {
  CustomProjectionPursuit::define("zeros", zeros);
  CustomProjectionPursuit::define("not_finite", not_finite);
  vars::all()->select(f.ctx, f.rng);

  for (std::string const id : {"zeros", "not_finite"}) {
    f.ctx.aborted = false;
    CustomProjectionPursuit(id, {}).optimize(f.ctx, f.rng);
    EXPECT_TRUE(f.ctx.aborted) << id;
  }
}

TEST_F(CustomStrategies, InvalidVariables) {
  CustomVariableSelection::define("none", values<>);
  CustomVariableSelection::define("twice", values<1, 1>);
  CustomVariableSelection::define("negative", values<-1>);
  CustomVariableSelection::define("beyond", values<0, 2>);

  for (std::string const id : {"none", "twice", "negative", "beyond"}) {
    EXPECT_THROW(CustomVariableSelection(id, {}).select(f.ctx, f.rng), UserError) << id;
  }
}

TEST_F(CustomStrategies, InvalidSides) {
  CustomBinarization::define("one", values<0>);
  CustomBinarization::define("three", values<0, 2>);
  CustomGrouping::define("two", values<0, 1>);
  CustomGrouping::define("code", values<0, 0, 0, 0, 0, 7>);
  cut();

  for (std::string const id : {"one", "three"}) {
    EXPECT_THROW(CustomBinarization(id, {}).make_binary(f.ctx, f.rng), UserError) << id;
  }
  for (std::string const id : {"two", "code"}) {
    EXPECT_THROW(CustomGrouping(id, {}).split(f.ctx, f.rng), UserError) << id;
  }
}

TEST_F(CustomStrategies, CutpointNotFinite) {
  CustomCutpoint::define("nan", not_a_number);
  project();
  EXPECT_THROW(CustomCutpoint("nan", {}).locate(f.ctx, f.rng), UserError);
}

TEST_F(CustomStrategies, InvalidLeaf) {
  CustomLeaf::define("negative", value<-1>);
  CustomLeaf::define("beyond", value<2>);
  CustomLeaf::define("half", half);
  CustomLeaf::define("nan", not_a_number);

  for (std::string const id : {"negative", "beyond", "half", "nan"}) {
    EXPECT_THROW(CustomLeaf(id, {}).create_leaf(f.ctx, f.rng), UserError) << id;
  }
  EXPECT_THROW(CustomLeaf("nan", {}, Mode::Regression).create_leaf(f.ctx, f.rng), UserError);
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

TEST_F(CustomStrategies, JsonRoundTrip) {
  json const params = {{"params", {{"a", 1.5}}}};
  json const plain  = spec_of("x", params);
  EXPECT_EQ(vars::VariableSelection::from_json(plain)->to_json(), plain);
  EXPECT_EQ(pp::ProjectionPursuit::from_json(plain)->to_json(), plain);
  EXPECT_EQ(binarize::Binarization::from_json(plain)->to_json(), plain);
  EXPECT_EQ(stop::StopRule::from_json(plain)->to_json(), plain);

  EXPECT_EQ(pp::ProjectionPursuit::from_json(spec_of("x"))->to_json(), spec_of("x"));

  json const cutpoint = with(plain, {{"two_groups", false}});
  EXPECT_EQ(cutpoint::Cutpoint::from_json(cutpoint)->to_json(), cutpoint);

  json const grouping = with(cutpoint, {{"mode", "regression"}});
  EXPECT_EQ(grouping::Grouping::from_json(grouping)->to_json(), grouping);

  json const leaf = with(plain, {{"mode", "regression"}});
  EXPECT_EQ(leaf::LeafStrategy::from_json(leaf)->to_json(), leaf);
}

TEST_F(CustomStrategies, InvalidJson) {
  EXPECT_THROW(pp::ProjectionPursuit::from_json({{"name", "custom"}}), std::runtime_error);
  EXPECT_THROW(pp::ProjectionPursuit::from_json(spec_of("x", {{"extra", 1}})), std::runtime_error);
  EXPECT_THROW(pp::ProjectionPursuit::from_json(spec_of("x", {{"params", {{"a", "b"}}}})), std::runtime_error);
}

TEST_F(CustomStrategies, DisplayName) {
  EXPECT_EQ(CustomStopRule("mine", {}).display_name(), "Custom (mine)");
}
