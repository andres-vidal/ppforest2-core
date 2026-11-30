#include <gtest/gtest.h>

#include "utils/NameTable.hpp"

#include <stdexcept>
#include <string>
#include <vector>

using namespace ppforest2;

namespace {
  enum class Color { Red, Green, Blue };

  constexpr auto color_names = utils::name_table<Color>({
      {Color::Red, "red"},
      {Color::Green, "green"},
  });
}

TEST(NameTable, NameOfEachValue) {
  EXPECT_STREQ(color_names.name_of(Color::Red), "red");
  EXPECT_STREQ(color_names.name_of(Color::Green), "green");
}

TEST(NameTable, ValueOfEachName) {
  EXPECT_EQ(color_names.value_of("red"), Color::Red);
  EXPECT_EQ(color_names.value_of(std::string("green")), Color::Green);
}

TEST(NameTable, NameOfValueMissingFromTableThrows) {
  EXPECT_THROW(color_names.name_of(Color::Blue), std::runtime_error);
}

TEST(NameTable, ValueOfUnknownNameThrows) {
  EXPECT_THROW(color_names.value_of("blue"), std::runtime_error);
}

TEST(NameTable, Contains) {
  EXPECT_TRUE(color_names.contains("green"));
  EXPECT_FALSE(color_names.contains("blue"));
  EXPECT_FALSE(color_names.contains("Green"));
}

TEST(NameTable, NamesInTableOrder) {
  auto const names = color_names.names();

  ASSERT_EQ(names.size(), 2U);
  EXPECT_STREQ(names[0], "red");
  EXPECT_STREQ(names[1], "green");
}
