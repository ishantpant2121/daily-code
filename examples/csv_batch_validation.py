"""Validate several CSV files and emit one aggregate JSON report."""
import argparse
from pathlib import Path

from csv_inspector import RowQualityRules, RowRule, validate_csv_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="CSV files to validate")
    parser.add_argument("--output", type=Path, default=Path("batch-quality.json"))
    args = parser.parse_args()
    rules = RowQualityRules((
        RowRule("customer_id", nullable=False, unique=True),
        RowRule("status", allowed_values=("active", "inactive")),
        RowRule("amount", min_value="0"),
    ))
    report = validate_csv_files(args.paths, rules, max_findings=50)
    args.output.write_text(report.to_json(), encoding="utf-8")
    print(
        f"Files checked: {report.files_checked}; failed: {report.files_failed}; "
        f"rows checked: {report.rows_checked}; findings: {report.total_findings}"
    )
    for item in report.files:
        if item.error:
            print(f"{item.path}: {item.error}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
