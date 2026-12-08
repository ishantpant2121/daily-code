# Batch row-level CSV validation

Use `validate_csv_files(paths, rules)` to apply one `RowQualityRules`
contract to several CSV files. Each file is streamed independently and results
retain the original input order.

~~~python
from csv_inspector import RowQualityRules, RowRule, validate_csv_files

rules = RowQualityRules((
    RowRule("customer_id", nullable=False, unique=True),
    RowRule("status", allowed_values=("active", "inactive")),
))
batch = validate_csv_files(
    ["north.csv", "south.csv"],
    rules,
    max_findings=50,
)
print(batch.passed, batch.files_checked, batch.files_failed)
for item in batch.files:
    print(item.path, item.passed, item.error)
    if item.report is not None:
        print(item.report.total_findings, item.report.truncated_findings)
~~~ 

## Failure isolation

A missing, unreadable, undecodable, or malformed input is represented by that
file's `error` field. Remaining paths are still processed. Contract and input
validation errors raised by the row validator are likewise recorded for the
affected file. A programming error outside the documented input exceptions is
not swallowed.

The report distinguishes submitted files, successfully checked files, and
failed files. Row and finding totals include only files that produced a row
report. A validation report with findings counts as a checked file but makes
the batch fail.

## Memory and ordering

Source records are not retained. Each file uses the row validator's memory
profile: bounded findings plus any state required by uniqueness constraints.
The batch stores one compact report per input file, so memory grows with the
number of files and their configured diagnostic limits, not with source row
counts. Uniqueness tracking still grows with distinct observed keys.

The output preserves input order, including repeated paths. At least one path
is required; pass an iterable rather than a single path string.

## JSON output

`BatchRowQualityReport.to_dict()` and `to_json()` produce a versioned
aggregate document. Each successful file embeds its existing versioned
row-quality report; failed files carry an error and a null report. Aggregate
counts make it possible to gate an ETL job while retaining per-file details.
