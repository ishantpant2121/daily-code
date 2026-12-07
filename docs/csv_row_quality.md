# Streaming row-level quality validation

The profile-level `validate_profile` API checks summary metadata. It cannot validate every source value because profiles deliberately do not retain all rows. Use `validate_csv_rows` when a contract needs allowed-value sets, regular expressions, uniqueness, or per-record numeric bounds.

~~~python
from csv_inspector import RowRule, RowQualityRules, validate_csv_rows

rules = RowQualityRules((
    RowRule("customer_id", nullable=False, unique=True, pattern=r"[0-9]+"),
    RowRule("status", allowed_values=("active", "inactive")),
    RowRule("amount", min_value="0.00", max_value="100000.00"),
))
report = validate_csv_rows("customers.csv", rules, max_findings=50)
print(report.passed, report.rows_checked)
for finding in report.findings:
    print(finding.code, finding.row_number, finding.column, finding.message)
print(report.total_findings, report.truncated_findings)
~~~

## Supported checks

- Required and optional headers.
- Empty-field/nullability checks.
- Exact allowed-value sets.
- Compiled regular expressions matched against the entire field.
- Per-column uniqueness.
- Inclusive numeric minimum and maximum bounds using decimal arithmetic.
- Unexpected columns and inconsistent record widths.

Duplicate headers are rejected because name-based rules would otherwise be ambiguous. Malformed CSV and non-numeric values under numeric rules raise `ValueError`; values are not silently coerced.

## Memory and row numbering

Records are read once and are not retained. Findings are capped by `max_findings`, while `total_findings` remains exact. Uniqueness checks necessarily retain distinct observed values for each selected column; avoid `unique=True` on high-cardinality columns when bounded memory is more important.

Row numbers are logical CSV record numbers: the header is record 1, so the first data record is 2. Quoted fields containing newlines remain one logical record. Numeric bounds use `Decimal(str(value))` to avoid binary floating-point comparison surprises.

This API complements `validate_profile`: use profile validation for checks against existing metadata, and row validation when actual values must be examined. It uses only Python's standard library.


## Composite-key uniqueness

Use `unique_together` when a record is identified by a combination of fields
rather than by one globally unique column:

~~~python
rules = RowQualityRules(
    columns=(
        RowRule("country_code"),
        RowRule("account_number"),
    ),
    unique_together=(("country_code", "account_number"),),
)
report = validate_csv_rows("accounts.csv", rules)
~~~

Each key must contain at least two distinct column names, and every name must
also have a `RowRule`. Multiple independent composite keys are supported.
A combination is checked only when all of its component fields are non-empty;
incomplete combinations are left to the individual columns' nullability rules.
A duplicate is reported on the later logical CSV record with code
`duplicate_composite_key` and the participating column names.

Composite uniqueness retains each observed complete tuple for every declared
key, so memory grows with the number of distinct combinations. It is not a
constant-memory operation on high-cardinality identifiers.


## Cross-column numeric comparisons

Use `RowComparison` when a valid row depends on the relationship between two numeric fields. For example, an order's minimum quantity must not exceed its maximum quantity:

~~~python
from csv_inspector import RowComparison, RowQualityRules, RowRule, validate_csv_rows

rules = RowQualityRules(
    columns=(RowRule("minimum"), RowRule("maximum")),
    comparisons=(RowComparison("minimum", "<=", "maximum"),),
)
report = validate_csv_rows("ranges.csv", rules)
~~~

The supported operators are `<`, `<=`, `>`, `>=`, `==`, and `!=`. Both non-empty values are parsed as finite `Decimal` values, so comparisons are exact for decimal input. Empty values skip the comparison and remain subject to each column's nullability rule. A non-numeric or non-finite value raises `ValueError` rather than being silently accepted. Invalid operators, self-comparisons, and references without a corresponding `RowRule` are rejected before the CSV is read.

A failed relationship produces a `column_comparison_failed` finding on the logical record and identifies the expression in its `column` field. Comparisons use constant additional state per row; only the configured, bounded finding collection is retained.


## Configurable missing-value markers

By default, only the empty CSV field is treated as missing. Supply exact,
case-sensitive field strings through `RowQualityRules.missing_values` to
recognize source-system sentinels such as `NA` and `NULL`:

~~~python
rules = RowQualityRules(
    columns=(
        RowRule("customer_id", nullable=False, unique=True),
        RowRule("status", allowed_values=("active", "inactive")),
    ),
    missing_values=("", "NA", "NULL"),
)
~~~

Every configured marker follows the same nullability policy as an empty field:
non-nullable columns report `null_not_allowed`; nullable columns skip value
constraints. Missing markers are excluded from single-column uniqueness,
composite-key uniqueness, numeric bounds, and cross-column comparisons.
Matching is exact and case-sensitive; whitespace is not stripped. Use
`missing_values=()` when empty strings should be treated as ordinary values.
The option must be a tuple of distinct strings.



## Machine-readable validation reports

`RowQualityReport.to_dict()` returns a JSON-compatible mapping with
schema version `1.0`. Its `summary` records pass status, rows checked,
total findings, stored findings, and truncated findings. Each finding includes
its code, message, logical record number, and column; unavailable row/column
values are represented as JSON `null`.

Use `to_json()` to serialize the same structure without writing source
rows or retaining additional report state:

~~~python
report = validate_csv_rows("customers.csv", rules, max_findings=100)
with open("quality-report.json", "w", encoding="utf-8") as output:
    output.write(report.to_json())
~~~

Serialization is deterministic (sorted object keys), preserves Unicode, and
rejects non-finite numbers to keep output valid JSON. The optional `indent`
argument accepts `None`, a non-negative integer, or an indentation string.
The report schema is versioned so downstream consumers can detect future
format changes. `truncated_findings` makes clear when the stored diagnostic
list is only a bounded sample of all findings.
