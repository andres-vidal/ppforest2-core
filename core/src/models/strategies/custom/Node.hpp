#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Dense>

/**
 * @brief Strategies whose computation is a plain function.
 *
 * This header holds what such a function sees. It depends only on Eigen and
 * the standard library, so the function can be compiled outside ppforest2.
 */
namespace ppforest2::custom {
  /**
   * @brief Version of this header, for code compiled apart from ppforest2.
   *
   * Increase it when `Node`, `Projection` or a function type changes, so that
   * a function compiled against another version can be rejected.
   */
  constexpr int INTERFACE_VERSION = 1;

  /**
   * @brief How Eigen allocates memory here: 0 for plain `malloc`, otherwise its alignment.
   *
   * It depends on the compiler options, such as `-march=native`. Matrices
   * cannot cross between code compiled with different values.
   */
#if EIGEN_DEFAULT_ALIGN_BYTES == 0 || EIGEN_MALLOC_ALREADY_ALIGNED
  constexpr int EIGEN_ALLOCATION = 0;
#else
  constexpr int EIGEN_ALLOCATION = EIGEN_DEFAULT_ALIGN_BYTES;
#endif

  /** @brief Child of a split an observation or a group goes to. */
  constexpr int LOWER = 0;
  constexpr int UPPER = 1;

  /**
   * @brief A copy of the data of a tree node.
   *
   * Rows are the observations of the node. The groups are numbered from 0 to
   * `n_groups - 1` inside the node, in the order of their labels; after a
   * binarization they are its two groups. In regression they are the lower
   * and the upper half of the response.
   */
  struct Node {
    /** @brief Features of the node's observations: the selected variables, or all before they are selected and in a leaf. */
    Eigen::MatrixXf x;
    /** @brief Position in the training data of each column of `x`. */
    std::vector<int> variables;

    /** @brief Group of each observation. */
    Eigen::VectorXi group;
    int n_groups = 0;

    /** @brief Response of each observation: the continuous response, or the label's code for classification. */
    Eigen::VectorXf response;

    /** @brief Depth of the node; 0 at the root. */
    int depth = 0;
    /** @brief Observations in the whole training data. */
    int n_total = 0;

    /** @brief Projection of each observation. Empty until the projection is found. */
    Eigen::VectorXf projected;
    /** @brief The cutpoint. Set for the grouping. */
    float cutpoint = 0;
    /** @brief Group with the lower projected mean. Set for the grouping when there are two groups, -1 otherwise. */
    int lower_group = -1;

    /** @brief Parameters given with the strategy. */
    std::map<std::string, double> params;

    /** @brief Random number in [0, 1), from the generator that makes training reproducible. */
    std::function<double()> uniform;
  };

  /** @brief A projection and the value of its index. */
  struct Projection {
    /** @brief One coefficient per column of `Node::x`. Zero or not finite when there is no projection to be found. */
    Eigen::VectorXf coefficients;
    float index = 0;
  };

  /** @brief Columns of `Node::x` to use in the node. */
  using VariablesFunction = std::vector<int> (*)(Node const&);
  /** @brief The projection that best separates the groups. */
  using ProjectionFunction = Projection (*)(Node const&);
  /** @brief `LOWER` or `UPPER` for each group, which reduces them to two. */
  using BinarizationFunction = std::vector<int> (*)(Node const&);
  /** @brief The cutpoint on `Node::projected`. */
  using CutpointFunction = float (*)(Node const&);
  /** @brief `LOWER` or `UPPER` for each observation. */
  using GroupingFunction = std::vector<int> (*)(Node const&);
  /** @brief Whether the node is left as a leaf. */
  using StopFunction = bool (*)(Node const&);
  /** @brief The prediction of a leaf: one of its groups, or a value for regression. */
  using LeafFunction = float (*)(Node const&);
}
