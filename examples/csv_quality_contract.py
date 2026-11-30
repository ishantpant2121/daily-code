"""Validate a CSV export against a lightweight quality contract."""
from pathlib import Path
import sys

from csv_inspector import (
    ColumnRule,
    QualityRules,
    profile_csv,
    validate_profile,
)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} FILE.csv", file=sys.stderr)
        return 2

    profile = profile_csv(sys.argv[1])
    rules = QualityRules(
        columns=(
            ColumnRule("id", allowed_types=("integer",), nullable=False),
            ColumnRule(
                "amount", allowed_types=("integer", "number"),
                nullable=False, min_value=0,
            ),
        ),
        allow_extra_columns=True,
        min_rows=1,
    )
    report = validate_profile(profile, rules)
    if report.passed:
        print(f"Quality contract passed for {profile.path}")
        return 0

    for finding in report.findings:
        location = f" [{finding.column}]" if finding.column else ""
        print(f"ERROR {finding.code}{location}: {finding.message}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
