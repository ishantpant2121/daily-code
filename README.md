# Daily Code Lab

A growing collection of practical Python exercises, data-science utilities, and
small developer tools. The repository contains foundational DSA examples and
**CSV Inspector**, a CSV profiler that uses only the Python standard library.

## CSV Inspector

CSV Inspector reads a CSV file one record at a time and reports row/column counts,
delimiter, inferred scalar types, missing-value counts, exact distinct counts,
numeric ranges, and structural problems such as duplicate headers or inconsistent
row widths. It does not upload files or make network requests.

### Run from the repository

~~~bash
python -m csv_inspector examples/sales.csv
python -m csv_inspector examples/sales.csv --json
python -m csv_inspector examples/sales.csv --strict
python -m csv_inspector examples/malformed.csv --strict
python -m csv_inspector examples/duplicates.csv --duplicates --missing-value unknown
~~~

### Install as a command

~~~bash
python -m pip install .
csv-inspector examples/sales.csv
~~~

The installation also exposes the top-level learning modules for imports from
outside the repository.

### Options

- **--delimiter CHAR**: override automatic delimiter detection.
- **--encoding NAME**: choose input encoding (default **utf-8-sig**, including BOM support).
- **--json**: emit a machine-readable JSON report.
- **--no-distinct**: avoid retaining unique values in memory.
- **--duplicates**: count exact repeated data rows (disabled by default; retains unique row tuples in memory).
- **--missing-value VALUE**: add a case-insensitive missing-value marker; repeat the option for multiple markers.
- **--max-issues N**: cap stored diagnostics (default 100); the total issue count remains available.
- **--max-examples N**: retain at most N distinct non-missing example values per column (default 5); use 0 to disable examples.
- **--strict**: exit with status 1 when structural issues are found.

Exact distinct counts use memory proportional to the number of unique non-empty
values. Use **--no-distinct** for high-cardinality or very large files. Exact
duplicate-row detection is opt-in because it retains unique row tuples in memory;
use it when the file size and row cardinality are appropriate. Additional missing
markers are combined with the built-in markers and compared case-insensitively.
Rows are streamed, issue storage is capped, and example retention is bounded by
the per-column limit. Example limits do not affect exact distinct counts. The
first record is treated as the header. Malformed rows are reported rather than silently repaired. Missing markers
are empty strings, **NA**, **N/A**, **null**, **none**, and **nan** (case-insensitive
after trim).

Schema fingerprints are available through `schema_fingerprint(profile)`.
They provide a stable SHA-256 identifier for ordered column names and inferred
types, excluding file contents and profiling metadata. See
[CSV schema fingerprints](docs/csv_schema_fingerprints.md).

Declarative quality contracts are available through `ColumnRule`, `QualityRules`,
and `validate_profile`. They check required/extra columns, order, row-count bounds,
inferred types, nullability/null fractions, numeric ranges, and profiler structural
issues without retaining source rows. See [CSV quality contracts](docs/csv_quality_contracts.md)
and run `python examples/csv_quality_contract.py examples/sales.csv`.

## Streaming row-level CSV quality checks

Profile contracts validate summaries; row-level contracts inspect actual values.
Use `RowRule` and `validate_csv_rows` for allowed values, regular expressions,
uniqueness, nullability, and decimal numeric bounds:

~~~python
from csv_inspector import RowRule, RowQualityRules, validate_csv_rows

rules = RowQualityRules((
    RowRule("id", nullable=False, unique=True, pattern=r"[0-9]+"),
    RowRule("status", allowed_values=("active", "inactive")),
    RowRule("amount", min_value=0),
))
report = validate_csv_rows("exports.csv", rules, max_findings=100)
print(report.passed, report.rows_checked, report.total_findings)
~~~

Rows are streamed and findings are bounded. Uniqueness checks retain observed
values for selected columns. See [streaming row-level validation](docs/csv_row_quality.md)
and run `python examples/csv_row_quality.py examples/sales.csv`.

Row-level reports can be exported with `report.to_dict()` or `report.to_json()`;
the versioned JSON includes summary counts, bounded findings, and truncation metadata.
See the [JSON report example](examples/csv_row_quality_json.py) and row-quality guide.

Composite identifiers can be checked with `RowQualityRules(unique_together=...)`
when uniqueness applies to a combination of columns, such as country code plus
account number. Incomplete composite keys are skipped by the composite check and
remain subject to each column's nullability rule. See the row-quality guide for
validation and memory details.

## Multi-file row-level validation

Apply one row-quality contract to multiple CSV files while keeping each file isolated:

~~~python
from csv_inspector import RowQualityRules, RowRule, validate_csv_files

rules = RowQualityRules((RowRule("customer_id", nullable=False, unique=True),))
batch = validate_csv_files(["north.csv", "south.csv"], rules, max_findings=50)
print(batch.passed, batch.files_checked, batch.files_failed, batch.rows_checked)
with open("batch-report.json", "w", encoding="utf-8") as output:
    output.write(batch.to_json())
~~~

Files are processed in input order. A file that cannot be read or contains malformed CSV is recorded as a per-file error and does not stop later files. Each file keeps its own bounded findings; aggregate counts do not discard per-file detail. See [batch row validation](docs/csv_batch_validation.md).

## DSA examples

- **day1.py**: hash map, two pointers, and sliding window.
- **day2.py**: prefix sums, binary search, and stack.
- **day3_linked_lists.py**: typed linked-list reversal, Floyd cycle detection, and cycle-safe conversion.

## Algorithm library

The repository includes focused, dependency-free implementations:

- **Sorting** — merge sort, three-way quick sort, counting sort (including
  one-shot iterables), heap sort, quickselect, and merge-based inversion counting.
- **Searching** — linear search, lower bound, duplicate-aware rotated-array
  search, and first/last position queries for repeated values.
- **Graphs** — BFS, DFS, Dijkstra distances and path reconstruction, Bellman-Ford,
  Floyd-Warshall, topological ordering, connected components, iterative strongly
  connected components, and minimum spanning trees with Kruskal and Prim.
- **Pathfinding** — A* shortest-path search with optional heuristic and
  non-negative weighted edges.
- **Dynamic programming** — climbing stairs, coin change, longest increasing
  subsequence, 0/1 knapsack, LCS length and sequence reconstruction, and edit distance.
- **Backtracking** — subsets, permutations, N-Queens, and combination sum.
- **Greedy algorithms** — activity selection, fractional knapsack, and interval merging.
- **Trees, heaps, and union-find** — binary-tree traversals, heap-based
  selection and merging, and disjoint-set operations.
- **Strings and matrices** — KMP and Rabin-Karp matching, prefix and Z functions,
  finite-real matrix multiplication, transpose, clockwise rotation, and spiral traversal.
Matrix multiplication uses an exact-rational fallback when float products or
summation overflow, allowing cancellation to yield a representable result; truly
out-of-range products raise `ValueError`.

Graph algorithms that operate on undirected graphs expect symmetric adjacency
lists. Dijkstra requires finite non-negative real weights; Bellman-Ford and
Floyd-Warshall support finite negative edges and detect reachable or global
negative cycles respectively. MST helpers support finite negative weights.
Accumulated shortest-path costs and spanning-tree totals that exceed the finite
floating-point range raise `OverflowError` rather than being silently treated as
unreachable or returned as infinity.

## Data science and machine learning utilities

- **classification_metrics.py** — accuracy, precision, recall, F1, balanced
  accuracy, Matthews correlation, confusion matrices, ROC/precision-recall
  curves, average precision, top-k accuracy, F-beta, classification reports,
  Cohen kappa, multilabel confusion matrices/Hamming loss, and binary/multiclass
  Brier, log, ROC AUC, and average-precision scores.
- **regression_metrics.py** — absolute, squared, logarithmic, median, and maximum
  errors, explained variance, and R-squared with an explicit constant-target policy.
- **data_splitting.py** — reproducible train/test splits, stratified holdout
  splits, balanced K-fold indices, and stratified K-fold indices.
- **preprocessing.py** — MinMaxScaler, StandardScaler, RobustScaler, polynomial
  expansion, variance-based feature selection, one-hot encoding, and label encoding.
- **text_vectorization/** — dependency-free CountVectorizer and TfidfVectorizer with word n-grams, document-frequency filtering, and TF-IDF normalization.
- **knn_classifier.py** and **knn_regressor.py** — dependency-free nearest-neighbor
  classification and regression with Euclidean/Manhattan distance and optional
  inverse-distance weighting.
- **logistic_regression.py** — binary logistic regression with batch gradient
  descent, stable sigmoid probabilities, and optional L2 regularization.
- **gaussian_nb.py** — Gaussian Naive Bayes with variance smoothing and normalized
  log-probability calculations.
- **kmeans.py** — k-means clustering with k-means++ initialization, multiple
  starts, deterministic seeds, and empty-cluster handling.
- **pca.py** — principal component analysis using a symmetric Jacobi eigensolver.
- **linear_regression.py** — simple univariate ordinary least-squares regression.
- **statistics_utils.py** — mean, median, interpolated quantiles, sample/population
  variance, standard deviation, covariance, and Pearson correlation.

- **decision_tree.py** — CART classification with Gini or entropy splits, optional per-node random feature subsets, reproducible sampling, leaf probabilities, and feature importances.
- **random_forest.py** — bootstrap-aggregated decision-tree classification with per-node random feature subsets, class-aligned probabilities, averaged feature importances, optional out-of-bag accuracy/probability diagnostics, per-tree leaf assignments, log probabilities, hard-vote counts, and per-tree feature-importance variability.
- **decision_tree_regressor.py** and **random_forest_regressor.py** — squared-error regression trees and bootstrap-aggregated regression forests with feature importances, optional out-of-bag R-squared diagnostics, and per-row tree prediction quantiles/spread.
- **gradient_boosting_regressor.py** — stage-wise squared-error boosting with shallow regression trees, reproducible stochastic subsampling, staged predictions, and feature importances.
- **imputation.py** — SimpleImputer with mean, median, most-frequent, and constant strategies, configurable missing sentinels, and empty-column handling.
- **pipeline.py** — ordered transformer and estimator composition so preprocessing statistics are learned from training data only.
- **model_selection.py** — reproducible cross-validation scoring with optional stratification, fresh estimator copies per fold, classification scorers, and R-squared/negative regression-error scorers. Evaluation, learning/validation curves, and hyperparameter search also accept validated explicit fold iterables

Example classification workflow:

~~~python
from data_splitting import stratified_train_test_split
from knn_classifier import KNNClassifier
from preprocessing import StandardScaler

features = [[0.0, 1.0], [0.2, 0.8], [4.8, 5.0], [5.2, 4.9]]
labels = ["near", "near", "far", "far"]
x_train, x_test, y_train, y_test = stratified_train_test_split(
    features, labels, labels=labels, test_size=0.5, random_state=42
)

scaler = StandardScaler().fit(x_train)
model = KNNClassifier(n_neighbors=1).fit(scaler.transform(x_train), y_train)
predictions = model.predict(scaler.transform(x_test))
print(predictions)
~~~

Additional unsupervised and dimensionality-reduction example:

~~~python
from kmeans import KMeans
from pca import PCA
from preprocessing import StandardScaler

features = [[1.0, 2.0], [1.2, 1.8], [8.0, 9.0], [8.2, 8.8]]
scaled = StandardScaler().fit_transform(features)
projection = PCA(n_components=1).fit_transform(scaled)
clusters = KMeans(n_clusters=2, random_state=42).fit_predict(projection)
print(clusters)
~~~

Fit preprocessing steps on training data only, then apply the fitted transform
to validation or test data. This avoids leaking information from held-out samples
into the training process. These utilities are educational, small-data tools and
do not replace the broader functionality or numerical performance of dedicated
scientific-computing libraries.

Additional model-selection and pipeline example:

~~~python
from decision_tree import DecisionTreeClassifier
from imputation import SimpleImputer
from model_selection import cross_val_score
from pipeline import Pipeline
from preprocessing import StandardScaler

features = [[0.0], [1.0], [None], [8.0], [9.0], [10.0]]
labels = ["near", "near", "near", "far", "far", "far"]
model = Pipeline([
    ("impute", SimpleImputer(strategy="mean")),
    ("scale", StandardScaler()),
    ("tree", DecisionTreeClassifier(max_depth=2)),
])
print(cross_val_score(
    model, features, labels, cv=3, scoring="accuracy", stratified=True
))
~~~

Cross-validation clones the supplied estimator for each fold. When a pipeline is
used, imputation and scaling are fitted independently on each training fold,
then applied to that fold's validation rows. Built-in scorers include accuracy,
balanced accuracy, R-squared, and negative regression-error metrics; a custom scorer receives the fitted estimator, validation
features, and validation labels. You can also pass a reusable iterable of
(train, validation) index pairs or a PredefinedSplit instance as cv to keep
temporal, group-aware, or manually specified folds identical across model
evaluation and parameter search. Explicit folds are validated and reused for
each search candidate. See [advanced validation](docs/advanced_validation.md)
and [the fixed-fold example](examples/predefined_cv.py). These small-data
helpers are educational and are not intended to replace optimized
model-selection libraries.


A random forest combines bootstrap samples with per-node feature sampling:

~~~python
from random_forest import RandomForestClassifier

forest = RandomForestClassifier(
    n_estimators=50,
    max_features="sqrt",
    random_state=42,
).fit(x_train, y_train)
print(forest.predict(x_test))
print(forest.predict_proba(x_test))
~~~

The implementation is sequential, dependency-free, and intended for learning
and small datasets. Set `oob_score=True` to estimate accuracy from trees that
did not train on each row; rows without OOB votes are marked with NaN and
excluded from the score. The forest also exposes per-tree leaf assignments
through `apply` natural-log class probabilities through `predict_log_proba`, hard-vote counts
through `predict_votes`, and per-tree feature-importance variability through
`feature_importances_std_`. See [the random forest guide](docs/random_forest.md)
and [the OOB example](examples/random_forest_oob.py) for details.


## Regression tree models

The regression estimators use squared-error splits and average target values in
leaf nodes. The forest averages bootstrap-fitted trees and can report an
out-of-bag R-squared estimate:

~~~python
from random_forest_regressor import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    max_features="sqrt",
    oob_score=True,
    random_state=42,
).fit(x_train, y_train)

print(model.predict(x_test))
print(model.score(x_test, y_test))
print(model.oob_score_)
~~~

See [the regression-tree guide](docs/regression_trees.md) and
[the runnable example](examples/regression_forest.py). These educational
implementations are sequential, dependency-free, and designed for small
numeric datasets.

## Tests

No third-party test runner is needed:

~~~bash
python -m unittest discover -s tests -v
~~~

Python 3.10 or newer is required.


## Model selection and ensembles

The model-selection helpers also include timed fold diagnostics and out-of-fold
predictions:

~~~python
from decision_tree import DecisionTreeClassifier
from model_selection import cross_validate, cross_val_predict

features = [[0], [1], [2], [8], [9], [10]]
labels = ["low", "low", "low", "high", "high", "high"]
tree = DecisionTreeClassifier(max_depth=2)

diagnostics = cross_validate(
    tree, features, labels, cv=3, stratified=True,
    scoring="accuracy", return_train_score=True,
)
out_of_fold = cross_val_predict(
    tree, features, labels, cv=3, stratified=True,
)
print(diagnostics["test_score"])
print(out_of_fold)
~~~

cross_validate reports fit time, score time, and test scores for every fold;
training scores and fitted fold estimators are optional. cross_val_predict
returns one held-out prediction per input row in original row order. Use these
predictions for diagnostics or model blending, not as a replacement for the
mean of fold-level scores.

Finite hyperparameter grids can be enumerated, sampled, or searched:

~~~python
from decision_tree import DecisionTreeClassifier
from hyperparameter_search import GridSearchCV, RandomizedSearchCV

grid = GridSearchCV(
    DecisionTreeClassifier(),
    {"max_depth": [1, 2, 3], "criterion": ["gini", "entropy"]},
    cv=3,
    scoring="accuracy",
    stratified=True,
).fit(features, labels)
print(grid.best_params_, grid.best_score_)

sampled = RandomizedSearchCV(
    DecisionTreeClassifier(),
    {"max_depth": [1, 2, 3, 4], "criterion": ["gini", "entropy"]},
    n_iter=4,
    cv=3,
    scoring="accuracy",
    stratified=True,
    random_state=42,
).fit(features, labels)
print(sampled.best_params_)
~~~

The search helpers support finite parameter sequences, deterministic sampling,
and direct estimator attributes or pipeline-step parameters such as
tree__max_depth. The best candidate is refitted on the full training dataset.
Randomized sampling selects integer positions from the finite Cartesian product
without constructing every candidate. See the
[hyperparameter search guide](docs/hyperparameter_search.md) for complexity
details and a large-grid example.

A voting ensemble can combine independent classifiers:

~~~python
from decision_tree import DecisionTreeClassifier
from ensemble import VotingClassifier
from gaussian_nb import GaussianNB

voter = VotingClassifier(
    [("tree", DecisionTreeClassifier()), ("bayes", GaussianNB())],
    voting="soft",
    weights=[2, 1],
).fit(features, labels)
print(voter.predict(features))
~~~

Hard voting combines predicted labels. Soft voting averages class-aligned
probabilities and therefore requires every component classifier to implement
predict_proba and expose classes_. Component estimators are copied before
fitting, so the original objects remain unchanged.


## Advanced validation and model evaluation

- **advanced_splitting.py** — chronological `TimeSeriesSplit`, group-disjoint `GroupKFold` and `GroupShuffleSplit`, repeated K-fold and stratified K-fold, stratified randomized holdouts, and leave-one-out indices. Use chronological or group-aware splits when random row-level splitting would leak information.
- **clustering_metrics.py** — per-sample and mean silhouette coefficients, adjusted Rand agreement, and Davies-Bouldin cluster separation.
- **feature_importance.py** — model-agnostic permutation importance for fitted classifiers and regressors, with classification/regression scorers, repeat-level score drops, and optional row subsampling for large evaluation sets (reproducible when random_state is set).
- **model_diagnostics.py** — learning curves, validation curves (including `step__parameter` pipeline parameters), and paired bootstrap confidence intervals for a fitted model's evaluation score.
- **paired_model_comparison.py** — paired bootstrap confidence intervals and prediction-swap permutation tests for comparing two models on the same held-out rows.
- **calibration_metrics.py** — binary uniform/quantile reliability bins, multiclass top-label and classwise reliability curves, and ECE/MCE/RMSCE summaries.
- **regression_metrics.py** — MAE, MSE, RMSE, median/max error, R-squared, explained variance, and logarithmic regression losses. See the [regression metrics guide](docs/regression_metrics.md) for numerical behavior.

Examples:

~~~bash
python examples/time_series_validation.py
python examples/group_validation.py
python examples/clustering_evaluation.py
python examples/model_inspection.py
python examples/probability_calibration.py
python examples/multiclass_probability_calibration.py
python examples/advanced_classification_metrics.py
python examples/text_vectorization_demo.py
python examples/paired_model_comparison.py
python examples/gradient_boosting_regression.py
~~~

Focused guides: [advanced validation](docs/advanced_validation.md), [clustering metrics](docs/clustering_metrics.md), [model inspection](docs/model_inspection.md), [paired model comparison](docs/paired_model_comparison.md), and [probability calibration](docs/probability_calibration.md), [classification metrics](docs/classification_metrics.md), plus [regression trees and boosting](docs/regression_trees.md).

These are educational, dependency-free implementations. Silhouette scoring is quadratic in sample count; permutation importance performs one model scoring pass per feature and repeat; bootstrap intervals condition on the already-fitted model. Paired model-comparison utilities use fixed predictions and assume the models were evaluated on the same held-out rows. Use held-out data for model inspection, and choose time- or group-aware validation whenever observations are not independent.


## Proportion uncertainty

- **proportion_intervals.py** — two-sided Wilson score intervals for binomial proportions. Use the interval around observed prediction coverage to communicate finite-test-sample uncertainty; independence and identical Bernoulli sampling assumptions apply. See [Wilson interval guide](docs/proportion_intervals.md) and run `python examples/coverage_uncertainty.py`.

## Split conformal regression

- **split_conformal.py** — dependency-free split conformal intervals for regression with finite-sample rank correction, empirical coverage, and mean interval width helpers. Calibration predictions must come from a model trained on a separate training split. See the [split conformal regression guide](docs/split_conformal_prediction.md) and run `python examples/split_conformal_regression.py`.
- **interval_diagnostics.py** — held-out prediction-interval coverage, mean/median width, Winkler score, and descriptive per-group summaries. Supports unbounded conformal intervals. See [interval diagnostics](docs/interval_diagnostics.md) and run `python examples/interval_diagnostics.py`.


Cross-column numeric relationships can also be enforced with `RowComparison`:

~~~python
from csv_inspector import RowComparison, RowQualityRules, RowRule, validate_csv_rows

rules = RowQualityRules(
    (RowRule("start_date_value"), RowRule("end_date_value")),
    comparisons=(RowComparison("start_date_value", "<=", "end_date_value"),),
)
report = validate_csv_rows("ranges.csv", rules)
~~~

Comparisons support `<`, `<=`, `>`, `>=`, `==`, and `!=` using finite decimal arithmetic. Empty values are skipped by the comparison and remain governed by nullability rules. See [cross-column validation](docs/csv_row_quality.md#cross-column-numeric-comparisons).


Row-level CSV validation also supports configurable missing-value markers.
The default is the empty field; use
`RowQualityRules(..., missing_values=("", "NA", "NULL"))` to recognize
exact, case-sensitive source-system sentinels. These markers share the
column's nullability policy and are excluded from uniqueness, numeric bounds,
composite keys, and comparisons. See the
[CSV row-quality guide](docs/csv_row_quality.md#configurable-missing-value-markers).


### Algorithm workflow reference

See [Algorithm workflows](docs/algorithm_workflows.md) for the graph traversal,
dynamic programming, string matching, range queries, robust statistics, and
ranking metrics APIs, including a runnable workload scheduling example.

### Data monitoring and time-series reference

See [Data monitoring and analytics toolkit](docs/data_monitoring.md) for drift,
time-series baselines, tabular processing, ranking metrics and a runnable example.


### Feature engineering and sampling

Run `python -m examples.feature_sampling_demo` from the checkout for a reproducible
stratified holdout and training-only transformations. `feature_engineering` includes
frequency and ordinal encoders, cyclic features, interval bins, missing indicators,
row normalization, categorical interactions and quantile clipping.
`sampling` offers reservoir, bootstrap, stratified, systematic, weighted,
moving-block, grouped-permutation and balanced sampling. Seeded examples use
local random generators and do not alter global random state. Fit encoders
and clippers only on training data; keep the holdout isolated.

## Data preparation and algorithm tools

See [data preparation and algorithm tools](docs/data_algorithm_tools.md) for streaming moments, time-aware alignment, event aggregation, missing-value handling, weighted summaries and additional graph, string, and interval algorithms.
