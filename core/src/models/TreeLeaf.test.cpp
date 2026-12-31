#include <gtest/gtest.h>

#include "models/TreeLeaf.hpp"

using namespace ppforest2;

TEST(TreeLeaf, EqualsEqualResponses) {
  TreeLeaf const r1(1);
  TreeLeaf const r2(1);

  ASSERT_TRUE(r1 == r2);
}

TEST(TreeLeaf, EqualsDifferentResponses) {
  TreeLeaf const r1(1);
  TreeLeaf const r2(2);

  ASSERT_FALSE(r1 == r2);
}

TEST(IsLeaf, TrueForTreeLeaf) {
  TreeLeaf const leaf(0);
  EXPECT_TRUE(is_leaf(leaf));
}

TEST(IsLeaf, TrueForTreeLeafPtr) {
  TreeNode::Ptr const leaf = TreeLeaf::make(0);
  EXPECT_TRUE(is_leaf(leaf));
}

TEST(TreeLeaf, EqualsDifferentGroupCounts) {
  EXPECT_EQ(TreeLeaf(1, {{0, 1}, {1, 3}}), TreeLeaf(1, {{0, 1}, {1, 3}}));
  EXPECT_NE(TreeLeaf(1, {{0, 1}, {1, 3}}), TreeLeaf(1, {{0, 2}, {1, 3}}));
}

TEST(TreeLeaf, ProportionsAreTheShareOfEachGroup) {
  auto const proportions = TreeLeaf(1, {{0, 1}, {1, 3}}).proportions();

  ASSERT_EQ(proportions.size(), 2U);
  EXPECT_FLOAT_EQ(proportions.at(0), 0.25F);
  EXPECT_FLOAT_EQ(proportions.at(1), 0.75F);
}

TEST(TreeLeaf, ProportionsWithoutCountsAreAllOnTheValue) {
  auto const proportions = TreeLeaf(2).proportions();

  ASSERT_EQ(proportions.size(), 1U);
  EXPECT_FLOAT_EQ(proportions.at(2), 1.0F);
}
