#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "models/strategies/binarize/None.hpp"
#include "models/strategies/binarize/Binarization.hpp"
#include "models/strategies/binarize/LargestGap.hpp"

using namespace ppforest2;
using json = nlohmann::json;
using namespace ppforest2::binarize;

TEST(BinarizeNone, FromJsonRoundTrip) {
  json const j = {{"name", "none"}};

  EXPECT_EQ(None::from_json(j)->to_json(), j);
}

TEST(BinarizeNone, FromJsonUnknownParamThrows) {
  json const j = {{"name", "none"}, {"extra", 1}};
  EXPECT_THROW(None::from_json(j), std::runtime_error);
}

TEST(BinarizeNone, RegistryLookup) {
  json const j = {{"name", "none"}};

  EXPECT_EQ(Binarization::from_json(j)->to_json(), j);
}

TEST(BinarizeNone, DoesNotBinarize) {
  EXPECT_FALSE(None().binarizes());
  EXPECT_TRUE(LargestGap().binarizes());
}
