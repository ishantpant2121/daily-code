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
