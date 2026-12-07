"""Write a versioned JSON report for a CSV row-quality contract."""
import argparse
from pathlib import Path

from csv_inspector import RowQualityRules, RowRule, validate_csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--output", type=Path, default=Path("quality-report.json"))
    parser.add_argument("--max-findings", type=int, default=100)
    args = parser.parse_args()
    rules = RowQualityRules((
        RowRule("id", nullable=False, unique=True),
        RowRule("status", allowed_values=("active", "inactive")),
    ))
    report = validate_csv_rows(args.csv_file, rules, max_findings=args.max_findings)
    args.output.write_text(report.to_json(), encoding="utf-8")
    print(f"{report.rows_checked} rows checked; {report.total_findings} findings")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
