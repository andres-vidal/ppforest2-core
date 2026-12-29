/**
 * @file GoldenGen.cpp
 * @brief Generates golden reference files for reproducibility testing.
 *
 * For each case in GoldenCases.hpp, trains the model, computes predictions,
 * metrics, and variable importance, then writes the results as a JSON golden
 * file.
 */
#include "golden/GoldenCases.hpp"
#include "utils/Types.hpp"
#include "stats/DataPacket.hpp"
#include "stats/ConfusionMatrix.hpp"
#include "models/Model.hpp"
#include "models/TrainingSpec.hpp"
#include "serialization/Json.hpp"
#include "io/Color.hpp"
#include "io/IO.hpp"

#include <nlohmann/json.hpp>
#include <fmt/format.h>

#include <filesystem>
#include <string>

using namespace ppforest2;
using namespace ppforest2::types;
using namespace ppforest2::stats;
using namespace ppforest2::io::style;
using namespace ppforest2::serialization;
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

/**
 * @brief Generate the golden file of a case.
 *
 * Trains the model, computes predictions, metrics, and variable importance,
 * then writes the results as a JSON golden file.
 *
 * @param golden_case The case to generate a golden file for.
 */
namespace {
  void generate_golden(GoldenCase const& golden_case) {
    std::string const dir  = GOLDEN_DIR + "/" + golden_case.dataset;
    std::string const path = dir + "/" + golden_case.slug + ".json";

    std::filesystem::create_directories(dir);

    DataPacket data = io::csv::read_sorted(DATA_DIR + "/classification/" + golden_case.dataset + ".csv");

    auto model = Model::train(golden_case.spec, data.x, data.y);

    // Serialize model + meta + config + metrics
    serialization::Export<Model::Ptr> model_export{
        std::move(model),
        data.group_names,
        nullptr,
        static_cast<int>(data.x.rows()),
        static_cast<int>(data.x.cols()),
        data.feature_names,
    };

    model_export.compute_metrics(data.x, data.y);

    json result                  = model_export.to_json();
    result["config"]["platform"] = PLATFORM;
    result["config"]["dataset"]  = golden_case.dataset;

    OutcomeVector const predictions     = model_export.model->predict(data.x);
    result["predictions"]               = serialization::to_json(predictions, data.group_names);
    GroupIdVector const predictions_int = predictions.cast<GroupId>();
    result["vote_proportions"]          = to_json(predict_proportions(*model_export.model, data.x));

    GroupIdVector const y_int = data.y.cast<GroupId>();
    ConfusionMatrix const cm(predictions_int, y_int);
    result["error_rate"] = cm.error();

    io::json::write_file(result, path);
    fmt::print("  {} -> {}\n", golden_case.slug, path);
  }
}

int main(int argc, char* argv[]) try {
  std::string output_dir = (argc > 1) ? argv[1] : GOLDEN_DIR;

  fmt::print("Generating golden files in: {}\n", output_dir);
  fmt::print("Platform: {}\n\n", PLATFORM);

  auto const cases = golden_cases();

  for (auto const& golden_case : cases) {
    generate_golden(golden_case);
  }

  fmt::print("\n{}\n", success("Done. " + emphasis(std::to_string(cases.size())) + " golden files generated."));
  return 0;
} catch (std::exception const& e) {
  fmt::print(stderr, "Error: {}\n", e.what());
  return 1;
}
