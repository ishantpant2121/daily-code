# CSV quality contracts

CSV Inspector can validate a previously generated `CSVProfile` against a small,
declarative contract. This is useful for checking recurring exports before
passing them to an ETL or machine-learning pipeline.

```python
from csv_inspector import (
    ColumnRule, QualityRules, profile_csv, validate_profile,
)

profile = profile_csv("exports/today.csv")
rules = QualityRules(
    columns=(
        ColumnRule("customer_id", allowed_types=("integer",), nullable=False),
        ColumnRule(
            "amount", allowed_types=("integer", "number"),
            nullable=False, min_value=0, max_value=1_000_000,
        ),
        ColumnRule("region", required=False),
    ),
    allow_extra_columns=False,
    ordered=True,
    min_rows=1,
)
report = validate_profile(profile, rules)

for finding in report.findings:
    print(f"{finding.code}: {finding.message}")
if not report.passed:
    raise SystemExit(1)
```

## Supported checks

- Required and optional columns.
- Unexpected columns and declared column order.
- Minimum and maximum data-row counts.
- Allowed inferred scalar types.
- Nullability and maximum null fraction.
- Observed numeric minimum and maximum.
- Structural issues already detected by the CSV profiler.

Numeric comparisons use `Decimal` values derived from the profile's exact
decimal text, avoiding an additional binary-float rounding step.

## Scope and limitations

Quality validation is metadata-level: it does not reread the CSV and does not
retain all source values. It therefore cannot validate allowed-value sets,
uniqueness, regular expressions, cross-column relationships, or arbitrary
per-row predicates. Inferred types and numeric extrema describe observed data;
they are not a guarantee about future records. For row-level rules, add a
separate streaming pass or use a full dataframe validation framework.

The module is dependency-free and does not coerce, modify, or repair data.
All findings are returned in deterministic order and the input profile remains
unchanged.
