"""Demonstrate source-specific missing markers in CSV row validation."""
import argparse

from csv_inspector import RowQualityRules, RowRule, validate_csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="CSV containing id and amount columns")
    args = parser.parse_args()
    rules = RowQualityRules(
        columns=(
            RowRule("id", nullable=False, unique=True),
            RowRule("amount", min_value="0", max_value="20"),
        ),
        missing_values=("", "NA", "NULL"),
    )
    report = validate_csv_rows(args.path, rules)
    for finding in report.findings:
        print(f"{finding.code}: record {finding.row_number}: {finding.message}")
    print(f"Checked {report.rows_checked} records; {report.total_findings} finding(s)")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
