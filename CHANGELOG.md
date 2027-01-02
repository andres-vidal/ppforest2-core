# ppforest2 (development version)

## Breaking changes

- Core: the `mean_of_means` cutpoint strategy is removed. `between_centers` with its defaults (`center=mean`, `weight=none`) computes the same midpoint of the two groups' projected means and replaces it as the default cutpoint. A saved model or configuration file that names `mean_of_means` no longer loads; use `between_centers` instead.
- Core: `Binarization::regroup()` and `TrainingSpec::regroup()` are renamed to `make_binary()`, which names what the step does: it reduces the groups of a node to two. Code that calls `regroup()` no longer compiles; call `make_binary()` instead.

## New features

- CLI: `predict --help` describes how the data's columns are matched to the model: by name, in any order, with the last column that is not a feature read as the response, or by position for a model saved without feature names.
- Core: the `between_centers` cutpoint strategy places the split between the two groups' projected means or medians (`center`), optionally weighted by group size, spread or standard error (`weight`). Its eight combinations are the split rules of PPforest's `rule` argument, of which only rule 1 was available. `between_centers` without parameters is that rule and the default cutpoint. On the command line: `--cutpoint between_centers:center=median,weight=size`.
- Core: the `min_entropy` cutpoint strategy (classification) tries the midpoint between every two consecutive projected observations and keeps the one whose two sides have the lowest weighted entropy. It works on a node with any number of groups.
- Core: the `by_observation` grouping strategy (classification) sends each observation to the child on its side of the cutpoint, whatever its group, so a group can be divided between the two children and end up in several leaves. The tree is no longer limited to one leaf per group.
- Core: the `none` binarization strategy keeps all the groups of a node, so the projection is optimized once over all of them. `--binarize none --cutpoint min_entropy --grouping by_observation` is the scheme of PPtreeExt, the second extension of PPtree ([da Silva, Cook and Lee, 2026](https://doi.org/10.1080/10618600.2026.2719812)). `none` is rejected with a cutpoint or a grouping that needs two groups.
- Core: the stop rules `min_entropy` (stop when the entropy of the node's groups is below a threshold) and `min_proportion` (stop when the node holds at most a share of the training observations) keep trees that split a group more than once small. On the command line: `--stop min_entropy:0.5 --stop min_proportion:0.05`.
- CLI: `--multiple-splits` sets up trees that split a class more than once in one flag: `--cutpoint min_entropy --grouping by_observation` and, unless `--stop` is given, PPtreeExt's stop rules. The binarization stays as given: the default one reduces a node to two groups and optimizes its projection again, and `--binarize none` reproduces PPtreeExt. `--min-entropy` and `--min-proportion` tune those rules (0.5 and 0.05 by default). A config file takes `multiple_splits`, `min_entropy` and `min_proportion`.
- Core: the leaves of a classification tree keep the number of training observations of each group. The proportions of a tree are the shares of its leaf instead of 1 for the predicted group and 0 for the rest, and those of a forest average them over its trees, so a leaf with several groups is no longer reported as certain. This changes the proportions of `predict` and `serve` for models with such leaves, as stop rules other than `pure_node` produce; predicted labels do not change. Saved models hold the counts of each leaf in `group_counts`.
- Core: a strategy of any family can be a function defined outside ppforest2. The function receives the data of the node (`custom::Node`, which depends only on Eigen and the standard library) and returns a plain value, such as a projection, a cutpoint or the side of each observation; it is defined under an id and used with the `custom` strategy, as in `{"name": "custom", "id": "my_index"}`. Errors of the function and values that do not fit the node end the training with an error that names the strategy. A saved model loads and predicts without the functions it was trained with.

## Bug fixes

- Core: an error while a tree is trained ends the training of the forest. The rest of its trees used to be trained before the error was reported.
- Core: a feature that is constant among the observations of a node no longer stops the tree there. It made the PDA eigenproblem singular, so the node became a leaf even when other features could split it. PDA now leaves such features out of the node's projection, with a zero coefficient. Models change for data where this happened, which is common in regression and in datasets with many repeated values; trees without such nodes are the same.
- CLI: `serve` no longer returns HTTP 500 on `GET /` from a browser when the saved model is a single tree. The HTML summary built its variable-importance section from permuted importance, which only forests have, so a tree aborted the render. The page now shows every importance measure the model has, each in its own section: projection importance for a tree, and projection, weighted projection and permuted importance for a forest.
- CLI: an exception escaping a `serve` request handler now produces a 500 whose JSON body carries the error message, and the message is echoed to stderr, instead of an empty 500 that hid the cause.
- CLI: `predict` accepts data without a response column. It read the last column as the response whatever the data held, so a CSV with only the model's features failed with `Data has 4 feature column(s) but the model was trained with 5`, even with `--no-metrics`. It now matches columns to the model's features with the same code `serve` uses for a request: by name, in any order, with the last column that is not a feature read as the response and reported with metrics; data without one is predicted without metrics, and a missing feature throws an error that names it. A model saved without feature names takes the columns by position, with the response optionally after the features. `--no-metrics` no longer parses the response column, and an error in the response column names its row and value and suggests the flag. Without metrics or `--output`, `predict` reports how many observations it predicted instead of printing nothing.
- CLI: `serve` reads a response column after the features of a model saved without feature names, and adds metrics for it, instead of rejecting the request with a 400. A regression response is parsed with the rules used for training data, so a value such as `12abc` leaves out the metrics instead of counting as 12.
- CLI: `predict` and `serve` convert only the model's feature columns of the data. Every column was converted, so one that prediction never uses, such as an ID column with a stray letter, failed the whole file or request when it mixed numbers and text. A response mixing them, such as a regression response with a missing value, now leaves out the metrics in `serve` instead of returning a 400, and no longer fails `predict --no-metrics`.
- CLI: the feature mismatch error of `predict` and `serve` lists the first 10 missing features and how many more are missing, instead of every one, which for a wide model printed hundreds of names.

# ppforest2 0.1.4

## Bug fixes

- Core: predicting with a feature matrix or vector whose number of columns differs from the training data throws a `UserError` instead of computing projections out of bounds. This covers trees and forests in both modes, class proportions, out-of-bag prediction and the node data used for visualization. The CLI already checked the column count when reading CSV files.

## Internal changes

- Core: refactored the models, statistics, serialization and CLI code to remove duplicated serializers, mode-dispatch visitors, unused methods and avoidable copies. Model outputs, the JSON format and the API used by ppforest2-r are unchanged.

# ppforest2 0.1.3

## New features

- R: `summary()` on a classification tree or forest now reports a per-class error rate alongside each confusion matrix, and prints the overall error rate above the matrix rather than below it. The headings, the quantities, and their precision now match the output of the `summarize` command, so an R summary and a command-line summary of the same model report the same numbers in the same order.
- R: text sizes in the tree structure plot are configurable through options (`ppforest2.text_edge`, `ppforest2.text_tick`, `ppforest2.text_leaf`, `ppforest2.text_proj`), and `ppforest2.text_scale` multiplies all of them at once for rendering the plot large.

## Bug fixes

- R: projection coefficients in the tree structure plot are formatted to three significant digits instead of two fixed decimals, matching the axis tick labels in the same plot. The projector is normalized so the values it projects always have the same spread whatever the units of the input data, which leaves its coefficients at a magnitude set by the data rather than by the split; the iris root projector `.00429 / -.0391 / .0259 / .0335` rendered as `.00 / .04 / .03 / .03`, merging the two petal terms and dropping sepal length to zero.
- R: `pptr()` and `pprf()` no longer abort with the internal error `Grouping::init: partition must be rooted at row 0` when the response's class blocks are contiguous but ordered by decreasing factor level (for example a two-class factor whose first row is its second level, or the bundled `crab` dataset with default alphabetical levels). The classification path now sorts the response into ascending group-id order whenever it is not already, matching the regression path and the command-line tool.
- CLI: a class with no observations in the data is rendered as `-` in the confusion matrix's error column instead of `nan%`. This happens when the model predicts a class that never appears as an actual label, for example when predicting on a subset of the data.

- CLI: `predict` now maps data-file labels through the model's training labels and keeps predictions in input row order. Previously the rows were re-sorted by label and label codes were compared by file position, so a data file listing classes in a different order than the training file reported inverted metrics and misaligned saved predictions. A label absent from training is now an error.
- CLI: `summarize --data` had the same label-space problem when recomputing metrics for a model saved with `--no-metrics`. It now maps labels through the model's training labels, validates the feature count of the data against the model, and reproduces the training row order so the recomputed out-of-bag metrics line up with the stored bootstrap sample indices.
- CLI: `train` and `evaluate` honor `--mode` when parsing the CSV — a regression response written as integers stays numeric instead of being label-encoded (previously the model silently trained on label codes).
- CLI: malformed CSVs are rejected instead of silently misread. Rows with a wrong column count are an error (they used to be silently dropped), a column mixing numeric and non-numeric cells (a stray `NA` or empty field) is an error naming the offending cell (it used to be silently integer-encoded), and non-finite cells (`nan`, `inf`) are rejected.
- CLI: `predict` validates the feature count of the data against the model, and `serve` validates the request's column count for models saved without feature names — both previously read out of bounds (a single `POST /predict` could crash the server).
- CLI: bad input that previously aborted with no usable message now produces a clean error: wrong-typed configuration-file values, out-of-range `--simulate` dimensions, wrong-typed benchmark scenario fields, and `--n-vars` exceeding the feature count.
- CLI: the `--config=path` form is honored (it used to be silently ignored; only `--config path` worked), and a configuration file whose top level is not a JSON object is rejected with a clear message.
- CLI: `benchmark` prints its report to stdout even under `-q` when no `-o` file is given. `-q` silences the progress lines, not the requested report, so `benchmark --format markdown -q` now yields the markdown report instead of nothing. With an `-o` file, `-q` still suppresses the stdout echo.
- Core: the resolved thread count is clamped to at least 1 — `hardware_concurrency()` may report 0, and a non-positive OpenMP thread count is undefined behavior.

## Build

- `make tidy` now fails when clang-tidy reports findings or unused includes; previously it always succeeded.
- Core: uses `Eigen::indexing::all` instead of `Eigen::all`, which does not compile as an index with Eigen 5.0.0. `Eigen::indexing::all` is available since Eigen 3.4.0, the minimum the core already requires.
- CI: the strict-warning compile of the sources ppforest2-r vendors runs against Eigen 3.4.0 and the latest Eigen 5.0.x, the versions RcppEigen ships now and is moving to, rather than against the Eigen pinned for the CMake build.
- CI: the pull-request benchmark comment renders correctly. The classification and regression sections were collapsed into a single glued heading with empty tables, because the report was suppressed by `-q` and the shell assembly stripped the separators between sections.

## Documentation

- README: the CLI reference was synced with the actual binary — corrected flag names (`--size`, `--pp`, `--vars`, `--cutpoint`, `--stop`, `--binarize`, and friends), documented all six commands including `summarize`, fixed the benchmark output flags, and corrected the CMake requirement to 3.24.

# ppforest2 0.1.2

## CRAN

- Fixed a `-Wdeprecated-declarations` warning reported by CRAN's macOS/M1mac additional check (Apple clang 21, macOS 26 SDK). The newer libc++ deprecates `std::char_traits<unsigned char>`, which the vendored nlohmann/json instantiates through its binary output/stream adapters (`std::basic_string<std::uint8_t>` / `std::basic_ostream<std::uint8_t>`). ppforest2 does not use the nlohmann/json binary formats, so the vendored `json.hpp` is now bracketed with a `_Pragma` guard that suppresses the deprecation. `_Pragma` (unlike `#pragma`) is not flagged by `R CMD check`'s pragma check. The guard is applied by `make r-vendor-deps` (`scripts/vendor-guard-json.sh`).

# ppforest2 0.1.1

## Packaging and build

- R: The R package now compiles the C++ core directly through `Makevars` instead of CMake, with no network access or downloaded dependencies at install time. Eigen is provided by RcppEigen; nlohmann/json and pcg headers are vendored under `inst/include`. This makes the package installable on CRAN's offline build machines. (`fmt` and `csv-parser`, used only by the CLI, are no longer part of the R build.)
- R: Self-registering strategies are compiled directly into the shared object, removing the previous whole-archive linking workaround.
- R: Compiler flags for the direct build mirror the standalone C++ build — `EIGEN_NO_AUTOMATIC_RESIZING` on all platforms and `EIGEN_DONT_VECTORIZE` on Windows.
- Core: Replaced C++20 designated initializers and fixed member-initialization order in `stats/GroupPartition` and `stats/Simulation` so the code compiles warning-free under a strict C++17 GCC (`-Wall -Wextra -pedantic`).
- Core: A compile-time `EIGEN_VERSION_AT_LEAST(3, 4, 0)` guard fails the build with a clear message if an incompatible Eigen is supplied (e.g. via RcppEigen).
- `make r-vendor-deps` re-vendors the committed json/pcg headers after a version bump in `core/Dependencies.cmake`.

## Documentation

- R: `DESCRIPTION` uses `Authors@R` and cites the projection-pursuit tree and forest references with DOIs.
- R: Examples for the parsnip and plot methods use `\donttest` with `requireNamespace()` guards instead of `\dontrun`, so they run under `--run-donttest` when the suggested packages are available.

## CRAN

- Added `cran-comments.md`. The package passes `R CMD check --as-cran` with no errors or warnings; remaining notes (new submission, cosmetic pragmas in the vendored nlohmann/json headers) are documented for the reviewer.

# ppforest2 0.1.0

## New features

- Core: Projection-pursuit oblique decision trees and random forests for classification, using LDA/PDA optimization.
- Core: Random uniform variable selection per split for forest diversity.
- Core: Three variable importance measures: permuted (VI1), projections (VI2), and weighted projections (VI3).
- Core: Out-of-bag error and confusion matrix for forests, with bootstrap sample indices persisted for recomputation. `oob_error` is `NA_real_` (R) / "not available" (CLI) when no observation has any out-of-bag tree.
- Core: Degenerate split detection when projection-pursuit cannot find a useful projection.
- Core: OpenMP multi-threaded forest training.
- Core: JSON serialization for trained models. Optional metrics fields use a uniform `null`-or-value representation so downstream tooling can distinguish "computed but empty" from other shapes without special-casing.
- Core: Cross-platform reproducibility — identical results for the same seed on Linux, macOS, and Windows, enforced by golden-file tests in CI.
- R: `pptr()` and `pprf()` with formula and matrix interfaces. Returned models carry an S3 class vector identifying both model type and mode (e.g. `c("pprf_classification", "pprf", "ppmodel")`).
- R: `predict()` returns group labels (`type = "class"`) or vote proportions (`type = "prob"`) for classification.
- R: `summary()` displays training and OOB confusion matrices.
- R: Lazy OOB accessors — `oob_error()`, `oob_predictions()`, `oob_samples()`, `bag_samples()`, `permuted_importance()`, `weighted_importance()` — compute from the training data stored on the model on first access and memoize in an environment cache, so training is fast and repeated access is free. `oob_predictions()` returns a factor with `NA` for rows with no OOB tree.
- R: Permuted variable importance may be negative; this is meaningful signal ("within noise") rather than a sentinel, so callers should rely on the ranking rather than clipping at zero. Weighted projection importance is non-negative by construction.
- R: Degenerate split warnings when projection-pursuit cannot separate groups.
- R: `save_json()` and `load_json()` for model persistence.
- R: tidymodels/parsnip integration: `pp_tree()` and `pp_rand_forest()` model specifications.
- R: ggplot2 visualizations — tree diagrams, variable importance plots, projection histograms, and decision boundary plots.
- R: Bundled classification datasets: crab, crabs, fishcatch, glass, image, leukemia, lymphoma, NCI60, olive, parkinson, and wine. (Use `datasets::iris` from base R for iris examples.)
- CLI: `train` fits a tree or forest from CSV and saves as JSON.
- CLI: `predict` applies a saved model to new data.
- CLI: `evaluate` runs train/test evaluation with smart convergence.
- CLI: `summarize` displays model configuration, data summary, and metrics from a saved model JSON. `--data` recomputes metrics from training data.
- CLI: `benchmark` runs multi-scenario performance benchmarks with baseline comparison.
- CLI: `serve` exposes a saved model over HTTP — `GET /` returns the model summary as JSON (or an HTML dashboard for browsers showing configuration, training metrics, and variable importance), `GET /health` is a liveness probe, and `POST /predict` accepts a feature CSV and returns predictions (JSON for API clients, an HTML predictions page for browsers, with a Download CSV button and confusion matrix when the request CSV includes a response column). Results are cached in-memory with shareable `?id=…` URLs; the dashboard binds to `127.0.0.1:8080` by default.

## Experimental features

Regression support is included but untested in production workloads. API surface and defaults may change in future releases.

- Core: Regression training via a `ByCutpoint` grouping strategy that quantile-slices the continuous response, a `MeanResponse` leaf, and `MinSize` / `MinVariance` / `CompositeStop` (`stop::any`) stop rules.
- Core: Regression metrics — MSE, MAE, and R² — computed for training and out-of-bag predictions. Forest OOB error is reported as MSE.
- R: Regression auto-detected when `y` is numeric (not a factor). `predict()` returns a numeric vector (`type = "response"`).
- R: Regression strategy wrappers: `grouping_by_cutpoint()`, `leaf_mean_response()`, `stop_min_size()`, `stop_min_variance()`, `stop_any()`.
- R: `summary()` displays MSE / MAE / R² for regression models. `oob_predictions()` returns a numeric vector with `NA_real_` for rows with no OOB tree.
- R: `save_json()` / `load_json()` preserve regression mode; parsnip `pp_tree()` / `pp_rand_forest()` accept `mode = "regression"`.
- CLI: `--mode classification|regression` selects the training mode; regression reads the last CSV column as the continuous response. `predict` returns numeric predictions and MSE/MAE/R²; `evaluate` reports MSE for regression.
- R: Bundled regression dataset `california_housing` (20,433 × 9, predict `median_house_value`). For smaller regression examples use `datasets::mtcars` from base R.
