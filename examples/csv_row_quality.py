"""Run a streaming row-level quality contract against a CSV file."""
import argparse

from csv_inspector import RowRule, RowQualityRules, validate_csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--max-findings", type=int, default=100)
    args = parser.parse_args()
    rules = RowQualityRules((
        RowRule("id", nullable=False, unique=True, pattern=r"[0-9]+"),
        RowRule("status", allowed_values=("active", "inactive")),
        RowRule("amount", min_value=0),
        RowRule("country_code"),
        RowRule("government_id"),
    ), unique_together=(("country_code", "government_id"),))
    report = validate_csv_rows(args.path, rules, max_findings=args.max_findings)
    for finding in report.findings:
        location = f"record {finding.row_number}" if finding.row_number else "header"
        print(f"{finding.code}: {location}: {finding.message}")
    print(f"Checked {report.rows_checked} records; {report.total_findings} finding(s)")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
