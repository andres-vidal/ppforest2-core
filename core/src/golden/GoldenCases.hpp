#pragma once

#include "models/TrainingSpec.hpp"
#include "utils/Types.hpp"

#include <string>
#include <vector>

namespace ppforest2::golden {
  /** @brief A model pinned by the golden file `golden/<dataset>/<slug>.json`. */
  struct GoldenCase {
    /** @brief Name of a classification dataset, `data/classification/<dataset>.csv`. */
    std::string dataset;
    std::string slug;
    TrainingSpec spec;
  };

  /**
   * @brief The models pinned by golden files.
   *
   * `ppforest2-golden-gen` writes the file of each case and
   * `Reproducibility.test.cpp` compares a freshly trained model against it.
   *
   * There are no regression cases: regression is experimental, and golden
   * files would pin numerics that may still change.
   */
  inline std::vector<GoldenCase> golden_cases() {
    using types::Mode;

    return {
        {"iris",
         "tree-pda-s0",
         TrainingSpec::builder(Mode::Classification).size(0).seed(0).threads(1).pp(pp::pda(0.0F)).build()},
        {"iris",
         "forest-pda-n5-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(5)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.0F))
             .vars(vars::uniform(2))
             .build()},
        {"iris",
         "forest-pda-l05-n5-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(5)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.5F))
             .vars(vars::uniform(2))
             .build()},
        {"crab",
         "tree-pda-s0",
         TrainingSpec::builder(Mode::Classification).size(0).seed(0).threads(1).pp(pp::pda(0.0F)).build()},
        {"crab",
         "forest-pda-n10-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(10)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.0F))
             .vars(vars::uniform(3))
             .build()},
        {"wine",
         "forest-pda-n10-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(10)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.0F))
             .vars(vars::uniform(4))
             .build()},
        {"glass",
         "forest-pda-n10-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(10)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.0F))
             .vars(vars::uniform(3))
             .build()},
        {"crab",
         "tree-pda-multiple-splits-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(0)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.5F))
             .cutpoint(cutpoint::min_entropy())
             .grouping(grouping::by_observation())
             .stop(stop::any({stop::pure_node(), stop::min_entropy(0.5F), stop::min_proportion(0.05F)}))
             .build()},
        {"crab",
         "forest-pda-l05-n10-multiple-splits-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(10)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.5F))
             .vars(vars::uniform(3))
             .cutpoint(cutpoint::min_entropy())
             .grouping(grouping::by_observation())
             .stop(stop::any({stop::pure_node(), stop::min_entropy(0.5F), stop::min_proportion(0.05F)}))
             .build()},
        {"crab",
         "forest-pda-l05-n10-multiple-splits-no-binarize-s0",
         TrainingSpec::builder(Mode::Classification)
             .size(10)
             .seed(0)
             .threads(1)
             .pp(pp::pda(0.5F))
             .vars(vars::uniform(3))
             .cutpoint(cutpoint::min_entropy())
             .binarization(binarize::none())
             .grouping(grouping::by_observation())
             .stop(stop::any({stop::pure_node(), stop::min_entropy(0.5F), stop::min_proportion(0.05F)}))
             .build()},
    };
  }
}
