/**
 * @file Reproducibility.test.cpp
 * @brief Tests that compare freshly-trained models against committed golden files.
 *
 * For each case in GoldenCases.hpp, loads its golden JSON file, trains the
 * model, and compares model structure, predictions, error rates, confusion matrix,
 * and (for forests) OOB error and variable importance.
 */
#include <gtest/gtest.h>

#include "golden/GoldenCases.hpp"
#include "utils/Types.hpp"
#include "stats/DataPacket.hpp"
#include "stats/Metrics.hpp"
#include "stats/Stats.hpp"
#include "stats/ConfusionMatrix.hpp"
#include "models/Model.hpp"
#include "models/Forest.hpp"
#include "models/Tree.hpp"
#include "models/Evaluation.hpp"
#include "models/TrainingSpec.hpp"
#include "serialization/Json.hpp"
#include "io/IO.hpp"
#include "utils/Invariant.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <vector>

using namespace ppforest2;
using namespace ppforest2::types;
using namespace ppforest2::stats;
using namespace ppforest2::golden;
using json = nlohmann::json;

#ifndef PPFOREST2_DATA_DIR
#error "PPFOREST2_DATA_DIR must be defined"
#endif

#ifndef PPFOREST2_GOLDEN_DIR
#error "PPFOREST2_GOLDEN_DIR must be defined"
#endif

#ifndef PPFOREST2_PLATFORM
#error "PPFOREST2_PLATFORM must be defined"
#endif

static const std::string DATA_DIR   = PPFOREST2_DATA_DIR;
static std::string const GOLDEN_DIR = PPFOREST2_GOLDEN_DIR;
static std::string const PLATFORM   = PPFOREST2_PLATFORM;

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

namespace {
  json load_golden(std::string const& path) {
    std::ifstream in(path);
    return json::parse(in);
  }

  /**
   * @brief Resolve the path to the golden file for a given dataset and slug.
   *
   * Tries to load the platform-specific golden file first, then falls back to
   * the base golden file.
   *
   * @param dataset The name of the dataset.
   * @param slug The slug of the golden file.
   * @return The path to the golden file.
   */
  std::string resolve_golden_path(std::string const& dataset, std::string const& slug) {
    std::string platform_path = GOLDEN_DIR + "/" + dataset + "/" + slug + "." + PLATFORM + ".json";

    if (std::filesystem::exists(platform_path)) {
      return platform_path;
    }

    return GOLDEN_DIR + "/" + dataset + "/" + slug + ".json";
  }

  void compare_predictions(
      json const& expected_json, OutcomeVector const& actual, std::vector<std::string> const& group_names
  ) {
    auto expected = expected_json.get<std::vector<std::string>>();

    ASSERT_EQ(static_cast<int>(expected.size()), actual.size()) << "Prediction count mismatch";

    for (int i = 0; i < actual.size(); ++i) {
      auto const& actual_label = group_names[static_cast<std::size_t>(actual(i))];
      EXPECT_EQ(expected[static_cast<std::size_t>(i)], actual_label) << "Prediction mismatch at index " << i;
    }
  }

  void compare_confusion_matrix(
      json const& expected_json, ConfusionMatrix const& actual, std::vector<std::string> const& group_names
  ) {
    auto const& expected_matrix = expected_json["matrix"];
    auto expected_labels        = expected_json["labels"].get<std::vector<std::string>>();

    ASSERT_EQ(static_cast<int>(expected_matrix.size()), actual.values.rows());

    for (int i = 0; i < actual.values.rows(); ++i) {
      for (int j = 0; j < actual.values.cols(); ++j) {
        EXPECT_EQ(expected_matrix[i][j].get<int>(), actual.values(i, j))
            << "Confusion matrix mismatch at (" << i << ", " << j << ")";
      }
    }

    // Compare labels
    std::vector<std::string> actual_labels;
    actual_labels.reserve(actual.label_index.size());
    for (auto const& [label, idx] : actual.label_index) {
      actual_labels.push_back(group_names[static_cast<std::size_t>(label)]);
    }

    ASSERT_EQ(expected_labels, actual_labels);
  }

  void compare_vi(json const& expected_json, std::string const& key, FeatureVector const& actual, float tolerance) {
    if (!expected_json.contains(key)) {
      return;
    }

    if (actual.size() == 0) {
      return;
    }

    auto expected = expected_json[key].get<std::vector<Feature>>();

    ASSERT_EQ(static_cast<int>(expected.size()), actual.size()) << "VI '" << key << "' size mismatch";

    for (int i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(expected[i], actual(i), tolerance) << "VI '" << key << "' mismatch at index " << i;
    }
  }

  void compare_strategy(json const& expected, json const& actual, std::string const& label) {
    for (auto const& [key, value] : expected.items()) {
      ASSERT_TRUE(actual.contains(key)) << label << ": missing key '" << key << "'";

      if (value.is_number_float()) {
        EXPECT_NEAR(value.get<Feature>(), actual[key].get<Feature>(), 1e-5F) << label << "." << key;
      } else {
        EXPECT_EQ(value, actual[key]) << label << "." << key;
      }
    }
  }

  void compare_config(json const& golden, TrainingSpec const& spec) {
    auto const& config = golden["config"];

    compare_strategy(config["pp"], spec.pp->to_json(), "pp");
    compare_strategy(config["vars"], spec.vars->to_json(), "vars");
    compare_strategy(config["cutpoint"], spec.cutpoint->to_json(), "cutpoint");
    compare_strategy(config["stop"], spec.stop->to_json(), "stop");
    compare_strategy(config["binarize"], spec.binarization->to_json(), "binarize");
    compare_strategy(config["grouping"], spec.grouping->to_json(), "grouping");

    EXPECT_EQ(config["size"].get<int>(), spec.size);
    EXPECT_EQ(config["seed"].get<int>(), spec.seed);
    EXPECT_EQ(config["max_retries"].get<int>(), spec.max_retries);
  }

  void compare_node(json const& expected, json const& actual, float tolerance, std::string const& path) {
    if (expected.contains("value")) {
      ASSERT_TRUE(actual.contains("value")) << path << ": expected leaf node";
      EXPECT_EQ(expected["value"].get<std::string>(), actual["value"].get<std::string>()) << path << ".value mismatch";
      return;
    }

    ASSERT_TRUE(actual.contains("projector")) << path << ": expected condition node";

    // Compare groups (string labels)
    auto expected_groups = expected["groups"].get<std::vector<std::string>>();
    auto actual_groups   = actual["groups"].get<std::vector<std::string>>();
    EXPECT_EQ(expected_groups, actual_groups) << path << ".groups mismatch";

    // Compare floats with tolerance
    EXPECT_NEAR(expected["pp_index_value"].get<Feature>(), actual["pp_index_value"].get<Feature>(), tolerance)
        << path << ".pp_index_value mismatch";

    EXPECT_NEAR(expected["cutpoint"].get<Feature>(), actual["cutpoint"].get<Feature>(), tolerance)
        << path << ".cutpoint mismatch";

    auto expected_proj = expected["projector"].get<std::vector<Feature>>();
    auto actual_proj   = actual["projector"].get<std::vector<Feature>>();
    ASSERT_EQ(expected_proj.size(), actual_proj.size()) << path << ".projector size mismatch";

    for (size_t i = 0; i < expected_proj.size(); ++i) {
      EXPECT_NEAR(expected_proj[i], actual_proj[i], tolerance) << path << ".projector[" << i << "] mismatch";
    }

    // Recurse into children
    compare_node(expected["lower"], actual["lower"], tolerance, path + ".lower");
    compare_node(expected["upper"], actual["upper"], tolerance, path + ".upper");
  }

  void compare_model_structure(
      json const& expected_json,
      Tree const& actual,
      std::vector<std::string> const& group_names,
      float tolerance = 1e-3F
  ) {
    json actual_json = serialization::to_json(actual, group_names);
    compare_node(expected_json["root"], actual_json["root"], tolerance, "root");
  }

  void compare_model_structure(
      json const& expected_json,
      Forest const& actual,
      std::vector<std::string> const& group_names,
      float tolerance = 1e-3F
  ) {
    json actual_json           = serialization::to_json(actual, group_names);
    auto const& expected_trees = expected_json["trees"];
    auto const& actual_trees   = actual_json["trees"];

    ASSERT_EQ(expected_trees.size(), actual_trees.size()) << "Tree count mismatch";

    for (size_t i = 0; i < expected_trees.size(); ++i) {
      compare_node(
          expected_trees[i]["root"], actual_trees[i]["root"], tolerance, "trees[" + std::to_string(i) + "].root"
      );
    }
  }

  void compare_vote_proportions(json const& expected_json, FeatureMatrix const& actual, float tolerance) {
    ASSERT_EQ(static_cast<int>(expected_json.size()), actual.rows()) << "Vote proportions row count mismatch";

    for (int i = 0; i < actual.rows(); ++i) {
      auto expected_row = expected_json[static_cast<std::size_t>(i)].get<std::vector<Feature>>();
      ASSERT_EQ(static_cast<int>(expected_row.size()), actual.cols())
          << "Vote proportions col count mismatch at row " << i;

      for (int j = 0; j < actual.cols(); ++j) {
        EXPECT_NEAR(expected_row[static_cast<std::size_t>(j)], actual(i, j), tolerance)
            << "Vote proportion mismatch at (" << i << ", " << j << ")";
      }
    }
  }

  /** @brief Standard deviation of each feature, 1 where it is zero. */
  FeatureVector importance_scale(FeatureMatrix const& x) {
    FeatureVector const scale = stats::sd(x);
    return (scale.array() > Feature(0)).select(scale, Feature(1));
  }

  void compare_tree(json const& golden, Tree const& tree, DataPacket const& data) {
    compare_model_structure(golden["model"], tree, data.group_names);

    int const n_vars          = static_cast<int>(data.x.cols());
    FeatureVector const scale = importance_scale(data.x);
    compare_vi(golden["variable_importance"], "projections", vi_projections(tree, n_vars, &scale), 1e-3F);
  }

  void compare_forest(json const& golden, Forest const& forest, DataPacket const& data) {
    compare_model_structure(golden["model"], forest, data.group_names);

    auto const oob_err = oob_error(forest, data.x, data.y);
    ASSERT_TRUE(oob_err.has_value());
    EXPECT_NEAR(*oob_err, golden["oob_metrics"]["error_rate"].get<double>(), 1e-3);

    int const n_vars          = static_cast<int>(data.x.cols());
    int const seed            = forest.training_spec->seed;
    FeatureVector const scale = importance_scale(data.x);
    auto const& vi            = golden["variable_importance"];
    compare_vi(vi, "permuted", vi_permuted(forest, data.x, data.y, seed), 1e-3F);
    compare_vi(vi, "projections", vi_projections(forest, n_vars, &scale), 1e-3F);
    compare_vi(vi, "weighted_projections", vi_weighted_projections(forest, data.x, data.y, &scale), 1e-3F);

    compare_vote_proportions(golden["vote_proportions"], predict_proportions(forest, data.x), 1e-3F);
  }

  std::string test_name(testing::TestParamInfo<GoldenCase> const& info) {
    std::string name = info.param.dataset + "_" + info.param.slug;
    std::replace_if(name.begin(), name.end(), [](unsigned char c) { return std::isalnum(c) == 0; }, '_');
    return name;
  }
} // anonymous namespace

namespace ppforest2::golden {
  static void PrintTo(GoldenCase const& golden_case, std::ostream* os) {
    *os << golden_case.dataset << "/" << golden_case.slug;
  }
}

class Reproducibility : public testing::TestWithParam<GoldenCase> {};

TEST_P(Reproducibility, MatchesGoldenFile) {
  auto const& [dataset, slug, spec] = GetParam();

  auto const path = resolve_golden_path(dataset, slug);
  invariant(std::filesystem::exists(path), "Golden file missing: " + path);

  auto const golden = load_golden(path);
  auto const data   = io::csv::read_sorted(DATA_DIR + "/classification/" + dataset + ".csv");
  auto const model  = Model::train(spec, data.x, data.y);

  ASSERT_EQ(golden["meta"]["groups"].get<std::vector<std::string>>(), data.group_names);
  compare_config(golden, *model->training_spec);

  auto const predictions = model->predict(data.x);
  compare_predictions(golden["predictions"], predictions, data.group_names);

  ConfusionMatrix const cm(predictions.cast<GroupId>(), data.y.cast<GroupId>());
  EXPECT_NEAR(cm.error(), golden["error_rate"].get<Feature>(), 1e-3F);
  compare_confusion_matrix(golden["training_metrics"]["confusion_matrix"], cm, data.group_names);

  if (spec.is_forest()) {
    compare_forest(golden, dynamic_cast<Forest const&>(*model), data);
  } else {
    compare_tree(golden, dynamic_cast<Tree const&>(*model), data);
  }
}

INSTANTIATE_TEST_SUITE_P(Golden, Reproducibility, testing::ValuesIn(golden_cases()), test_name);
