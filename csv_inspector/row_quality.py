"""Streaming row-level CSV quality checks.

Rows are read once and never retained. Uniqueness rules retain the distinct
values for their selected columns; all other checks use bounded state.
"""
import csv
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RowRule:
    """Value constraints for one named column."""
    name: str
    required: bool = True
    nullable: bool = True
    allowed_values: tuple[str, ...] = ()
    pattern: str | None = None
    unique: bool = False
    min_value: str | int | float | None = None
    max_value: str | int | float | None = None


@dataclass(frozen=True, slots=True)
class RowComparison:
    """Numeric relationship required between two columns."""
    left: str
    operator: str
    right: str


@dataclass(frozen=True, slots=True)
class RowQualityRules:
    """Rules applied to individual CSV records."""
    columns: tuple[RowRule, ...]
    allow_extra_columns: bool = True
    unique_together: tuple[tuple[str, ...], ...] = ()
    comparisons: tuple[RowComparison, ...] = ()
    missing_values: tuple[str, ...] = ("",)


@dataclass(frozen=True, slots=True)
class RowFinding:
    """One diagnostic; row numbers are logical CSV record numbers."""
    code: str
    message: str
    row_number: int | None = None
    column: str | None = None


@dataclass(frozen=True, slots=True)
class RowQualityReport:
    """Summary of a streaming validation pass."""
    rows_checked: int
    findings: tuple[RowFinding, ...]
    total_findings: int
    truncated_findings: int

    @property
    def passed(self) -> bool:
        return self.total_findings == 0

    def to_dict(self) -> dict:
        """Return a versioned, JSON-compatible report."""
        return {
            "schema_version": "1.0",
            "summary": {
                "passed": self.passed,
                "rows_checked": self.rows_checked,
                "total_findings": self.total_findings,
                "stored_findings": len(self.findings),
                "truncated_findings": self.truncated_findings,
            },
            "findings": [
                {"code": item.code, "message": item.message,
                 "row_number": item.row_number, "column": item.column}
                for item in self.findings
            ],
        }

    def to_json(self, *, indent=2) -> str:
        """Return deterministic, standards-compliant JSON."""
        if (indent is not None and
                (isinstance(indent, bool) or
                 not isinstance(indent, (int, str)) or
                 (isinstance(indent, int) and indent < 0))):
            raise ValueError("indent must be None, a non-negative integer, or a string")
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False,
                          sort_keys=True, indent=indent)


def _decimal(value, field):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a finite number") from None
    if not number.is_finite():
        raise ValueError(f"{field} must be a finite number")
    return number


def _prepare(rules):
    if not isinstance(rules, RowQualityRules):
        raise TypeError("rules must be a RowQualityRules instance")
    if type(rules.allow_extra_columns) is not bool:
        raise ValueError("allow_extra_columns must be a boolean")
    if not isinstance(rules.columns, tuple):
        raise ValueError("columns must be a tuple of RowRule instances")
    if not isinstance(rules.unique_together, tuple):
        raise ValueError("unique_together must be a tuple of column-name tuples")
    if not isinstance(rules.comparisons, tuple):
        raise ValueError("comparisons must be a tuple of RowComparison instances")
    if (not isinstance(rules.missing_values, tuple)
            or any(not isinstance(value, str) for value in rules.missing_values)):
        raise ValueError("missing_values must be a tuple of strings")
    if len(set(rules.missing_values)) != len(rules.missing_values):
        raise ValueError("missing_values cannot contain duplicates")
    missing_values = frozenset(rules.missing_values)
    prepared = {}
    for rule in rules.columns:
        if not isinstance(rule, RowRule):
            raise ValueError("columns must contain only RowRule instances")
        if not isinstance(rule.name, str) or not rule.name:
            raise ValueError("rule names must be non-empty strings")
        if rule.name in prepared:
            raise ValueError(f"duplicate rule for column {rule.name!r}")
        if any(type(value) is not bool for value in (rule.required, rule.nullable, rule.unique)):
            raise ValueError(f"boolean options for {rule.name!r} must be booleans")
        if not isinstance(rule.allowed_values, tuple) or any(not isinstance(v, str) for v in rule.allowed_values):
            raise ValueError(f"allowed_values for {rule.name!r} must be a tuple of strings")
        if rule.pattern is not None and not isinstance(rule.pattern, str):
            raise ValueError(f"pattern for {rule.name!r} must be a string")
        try:
            pattern = re.compile(rule.pattern) if rule.pattern is not None else None
        except re.error as exc:
            raise ValueError(f"invalid pattern for {rule.name!r}: {exc}") from None
        lower = _decimal(rule.min_value, f"min_value for {rule.name!r}")
        upper = _decimal(rule.max_value, f"max_value for {rule.name!r}")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"min_value exceeds max_value for {rule.name!r}")
        prepared[rule.name] = (rule, pattern, lower, upper)
    composite_keys = set()
    for key in rules.unique_together:
        if not isinstance(key, tuple) or len(key) < 2:
            raise ValueError("each unique_together key must contain at least two column names")
        if any(not isinstance(name, str) or not name for name in key):
            raise ValueError("composite-key column names must be non-empty strings")
        if len(set(key)) != len(key):
            raise ValueError("a composite key cannot repeat a column name")
        if any(name not in prepared for name in key):
            raise ValueError("every composite-key column must have a RowRule")
        if key in composite_keys:
            raise ValueError("duplicate composite-key declaration")
        composite_keys.add(key)
    comparisons = []
    operators = {"<", "<=", ">", ">=", "==", "!="}
    for comparison in rules.comparisons:
        if not isinstance(comparison, RowComparison):
            raise ValueError("comparisons must contain only RowComparison instances")
        if (not isinstance(comparison.left, str) or not comparison.left
                or not isinstance(comparison.right, str) or not comparison.right):
            raise ValueError("comparison column names must be non-empty strings")
        if comparison.left == comparison.right:
            raise ValueError("a comparison must reference two different columns")
        if not isinstance(comparison.operator, str) or comparison.operator not in operators:
            raise ValueError(f"unsupported comparison operator: {comparison.operator!r}")
        if comparison.left not in prepared or comparison.right not in prepared:
            raise ValueError("every comparison column must have a RowRule")
        comparisons.append(comparison)
    return prepared, rules.unique_together, tuple(comparisons), missing_values


def validate_csv_rows(path, rules, *, delimiter=",", encoding="utf-8-sig", max_findings=100):
    """Validate every record without retaining source rows.

    Uniqueness checks retain the set of observed non-null values for each
    selected column. All other checks use constant state plus bounded findings.
    ``missing_values`` controls which exact field strings are treated as null.
    """
    prepared, composite_keys, comparisons, missing_values = _prepare(rules)
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in {"\r", "\n", '"'}:
        raise ValueError("delimiter must be one non-newline, non-quote character")
    if not isinstance(encoding, str) or not encoding.strip():
        raise ValueError("encoding must be a non-empty string")
    if type(max_findings) is not int or max_findings < 1:
        raise ValueError("max_findings must be a positive integer")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    findings = []
    total = 0

    def add(code, message, row=None, column=None):
        nonlocal total
        total += 1
        if len(findings) < max_findings:
            findings.append(RowFinding(code, message, row, column))

    seen = {name: set() for name, item in prepared.items() if item[0].unique}
    seen_composite = {key: set() for key in composite_keys}
    with source.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter, strict=True)
        try:
            headers = next(reader)
        except StopIteration:
            raise ValueError("CSV file is empty or has no header") from None
        if not headers:
            raise ValueError("CSV header is blank")
        if len(headers) != len(set(headers)):
            raise ValueError("duplicate CSV headers are ambiguous for row rules")
        positions = {name: index for index, name in enumerate(headers)}
        for name, (rule, _, _, _) in prepared.items():
            if name not in positions and rule.required:
                add("missing_column", f"Required column {name!r} is missing", column=name)
        if not rules.allow_extra_columns:
            expected = set(prepared)
            for name in headers:
                if name not in expected:
                    add("unexpected_column", f"Unexpected column {name!r}", column=name)

        rows = 0
        try:
            for row in reader:
                rows += 1
                record = rows + 1
                if len(row) != len(headers):
                    add("row_width_mismatch", f"Record {record} has {len(row)} fields; expected {len(headers)}", record)
                for name, (rule, pattern, lower, upper) in prepared.items():
                    if name not in positions:
                        continue
                    index = positions[name]
                    value = row[index] if index < len(row) else ""
                    if value in missing_values:
                        if not rule.nullable:
                            add("null_not_allowed", f"Column {name!r} contains a configured missing value", record, name)
                        continue
                    if rule.allowed_values and value not in rule.allowed_values:
                        add("value_not_allowed", f"Value {value!r} is not allowed", record, name)
                    if pattern is not None and pattern.fullmatch(value) is None:
                        add("pattern_mismatch", f"Value {value!r} does not match the required pattern", record, name)
                    if lower is not None or upper is not None:
                        number = _decimal(value, f"value in {name!r} at record {record}")
                        if lower is not None and number < lower:
                            add("below_minimum", f"Value {value!r} is below {lower}", record, name)
                        if upper is not None and number > upper:
                            add("above_maximum", f"Value {value!r} is above {upper}", record, name)
                    if rule.unique:
                        if value in seen[name]:
                            add("duplicate_value", f"Value {value!r} is not unique", record, name)
                        else:
                            seen[name].add(value)
                for key in composite_keys:
                    if any(name not in positions for name in key):
                        continue
                    values = tuple(row[positions[name]] if positions[name] < len(row) else "" for name in key)
                    if any(value in missing_values for value in values):
                        continue
                    if values in seen_composite[key]:
                        add("duplicate_composite_key", f"Combination {values!r} is not unique", record, ", ".join(key))
                    else:
                        seen_composite[key].add(values)
                for comparison in comparisons:
                    if comparison.left not in positions or comparison.right not in positions:
                        continue
                    left_index, right_index = positions[comparison.left], positions[comparison.right]
                    left_value = row[left_index] if left_index < len(row) else ""
                    right_value = row[right_index] if right_index < len(row) else ""
                    if left_value in missing_values or right_value in missing_values:
                        continue
                    left_number = _decimal(left_value, f"value in {comparison.left!r} at record {record}")
                    right_number = _decimal(right_value, f"value in {comparison.right!r} at record {record}")
                    valid = {
                        "<": left_number < right_number,
                        "<=": left_number <= right_number,
                        ">": left_number > right_number,
                        ">=": left_number >= right_number,
                        "==": left_number == right_number,
                        "!=": left_number != right_number,
                    }[comparison.operator]
                    if not valid:
                        expression = f"{comparison.left} {comparison.operator} {comparison.right}"
                        add("column_comparison_failed", f"Expected {expression}, got {left_value!r} and {right_value!r}", record, expression)
        except csv.Error as exc:
            raise ValueError(f"malformed CSV near physical line {reader.line_num}: {exc}") from exc

    return RowQualityReport(rows, tuple(findings), total, total - len(findings))
