"""Declarative quality checks for CSV profiling results.

This module validates profile metadata only; it never rereads or mutates the
source file. Value-level checks require a separate streaming validation pass.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite

from .models import CSVProfile


@dataclass(frozen=True, slots=True)
class ColumnRule:
    """Expected properties for one named column."""

    name: str
    required: bool = True
    nullable: bool = True
    max_null_fraction: float = 1.0
    allowed_types: tuple[str, ...] = ()
    min_value: str | int | float | None = None
    max_value: str | int | float | None = None


@dataclass(frozen=True, slots=True)
class QualityRules:
    """A small schema contract for a CSV profile."""

    columns: tuple[ColumnRule, ...]
    allow_extra_columns: bool = True
    ordered: bool = False
    min_rows: int = 0
    max_rows: int | None = None


@dataclass(frozen=True, slots=True)
class QualityFinding:
    """One deterministic validation finding."""

    code: str
    message: str
    column: str | None = None


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Immutable result of applying quality rules to a profile."""

    findings: tuple[QualityFinding, ...]

    @property
    def passed(self) -> bool:
        return not self.findings

    @property
    def error_count(self) -> int:
        return len(self.findings)


_KNOWN_TYPES = frozenset({
    "empty", "boolean", "date", "datetime", "integer",
    "number", "string", "mixed",
})


def _bound(value: str | int | float | None, field: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a finite number") from None
    if not result.is_finite():
        raise ValueError(f"{field} must be a finite number")
    return result


def _validate_rules(rules: QualityRules) -> None:
    if not isinstance(rules, QualityRules):
        raise TypeError("rules must be a QualityRules instance")
    if type(rules.allow_extra_columns) is not bool or type(rules.ordered) is not bool:
        raise ValueError("allow_extra_columns and ordered must be booleans")
    if type(rules.min_rows) is not int or rules.min_rows < 0:
        raise ValueError("min_rows must be a non-negative integer")
    if rules.max_rows is not None and (
        type(rules.max_rows) is not int or rules.max_rows < rules.min_rows
    ):
        raise ValueError("max_rows must be an integer greater than or equal to min_rows")
    if not isinstance(rules.columns, tuple):
        raise ValueError("columns must be a tuple of ColumnRule instances")
    names = []
    for rule in rules.columns:
        if not isinstance(rule, ColumnRule):
            raise ValueError("columns must contain only ColumnRule instances")
        if not isinstance(rule.name, str) or not rule.name:
            raise ValueError("column rule names must be non-empty strings")
        names.append(rule.name)
        if type(rule.required) is not bool or type(rule.nullable) is not bool:
            raise ValueError(f"boolean options for {rule.name!r} must be booleans")
        fraction = rule.max_null_fraction
        # Check the range before any float conversion: math.isfinite() converts
        # integers to float and raises OverflowError for arbitrarily large ints.
        # Ordered comparisons also reject NaN and both infinities.
        if (
            type(fraction) not in (int, float)
            or not 0.0 <= fraction <= 1.0
            or (type(fraction) is float and not isfinite(fraction))
        ):
            raise ValueError(f"max_null_fraction for {rule.name!r} must be between 0 and 1")
        if not isinstance(rule.allowed_types, tuple) or any(
            not isinstance(item, str) or item not in _KNOWN_TYPES
            for item in rule.allowed_types
        ):
            raise ValueError(f"allowed_types for {rule.name!r} contains an unknown type")
        lower = _bound(rule.min_value, f"min_value for {rule.name!r}")
        upper = _bound(rule.max_value, f"max_value for {rule.name!r}")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"min_value exceeds max_value for {rule.name!r}")
    if len(names) != len(set(names)):
        raise ValueError("column rule names must be unique")


def validate_profile(profile: CSVProfile, rules: QualityRules) -> QualityReport:
    """Return all contract violations found in a CSV profile.

    Supported checks include required/extra columns, optional column ordering,
    row-count bounds, inferred types, nullability/null-rate limits, and observed
    numeric minima/maxima. Numeric bounds are compared as Decimals to avoid
    introducing binary-float rounding into the contract check.

    This is metadata-level validation. It cannot check allowed-value sets,
    uniqueness, regexes, or individual row predicates because CSVProfile does
    not retain every source value.
    """
    if not isinstance(profile, CSVProfile):
        raise TypeError("profile must be a CSVProfile instance")
    _validate_rules(rules)
    findings: list[QualityFinding] = []
    actual = {column.name: column for column in profile.columns}
    expected_names = [rule.name for rule in rules.columns]

    if profile.row_count < rules.min_rows:
        findings.append(QualityFinding(
            "min_rows", f"Expected at least {rules.min_rows} rows; found {profile.row_count}"
        ))
    if rules.max_rows is not None and profile.row_count > rules.max_rows:
        findings.append(QualityFinding(
            "max_rows", f"Expected at most {rules.max_rows} rows; found {profile.row_count}"
        ))

    for rule in rules.columns:
        column = actual.get(rule.name)
        if column is None:
            if rule.required:
                findings.append(QualityFinding(
                    "missing_column", f"Required column {rule.name!r} is missing", rule.name
                ))
            continue
        if not rule.nullable and column.null_count:
            findings.append(QualityFinding(
                "null_not_allowed",
                f"Column {rule.name!r} contains {column.null_count} missing value(s)",
                rule.name,
            ))
        fraction = column.null_count / profile.row_count if profile.row_count else 0.0
        if fraction > rule.max_null_fraction:
            findings.append(QualityFinding(
                "null_fraction",
                f"Column {rule.name!r} has null fraction {fraction:.6g}; "
                f"maximum is {rule.max_null_fraction:.6g}",
                rule.name,
            ))
        if rule.allowed_types and column.inferred_type not in rule.allowed_types:
            findings.append(QualityFinding(
                "type_not_allowed",
                f"Column {rule.name!r} has inferred type {column.inferred_type!r}; "
                f"allowed types are {rule.allowed_types!r}",
                rule.name,
            ))
        observed_min = _bound(column.min_value, f"observed minimum for {rule.name!r}")
        observed_max = _bound(column.max_value, f"observed maximum for {rule.name!r}")
        lower = _bound(rule.min_value, f"min_value for {rule.name!r}")
        upper = _bound(rule.max_value, f"max_value for {rule.name!r}")
        if (lower is not None or upper is not None) and column.inferred_type not in {"integer", "number"}:
            findings.append(QualityFinding(
                "numeric_bound_not_applicable",
                f"Numeric bounds for {rule.name!r} cannot be checked for inferred type "
                f"{column.inferred_type!r}",
                rule.name,
            ))
        if lower is not None and observed_min is not None and observed_min < lower:
            findings.append(QualityFinding(
                "below_minimum",
                f"Column {rule.name!r} has observed minimum {observed_min}; expected at least {lower}",
                rule.name,
            ))
        if upper is not None and observed_max is not None and observed_max > upper:
            findings.append(QualityFinding(
                "above_maximum",
                f"Column {rule.name!r} has observed maximum {observed_max}; expected at most {upper}",
                rule.name,
            ))

    if not rules.allow_extra_columns:
        expected = set(expected_names)
        for column in profile.columns:
            if column.name not in expected:
                findings.append(QualityFinding(
                    "unexpected_column", f"Unexpected column {column.name!r}", column.name
                ))

    if rules.ordered:
        present_expected = [name for name in expected_names if name in actual]
        actual_expected = [column.name for column in profile.columns if column.name in set(expected_names)]
        if actual_expected != present_expected:
            findings.append(QualityFinding(
                "column_order", "Columns do not match the declared order"
            ))

    if profile.has_issues:
        findings.append(QualityFinding(
            "structural_issues",
            f"CSV profiling reported {profile.issue_count} structural issue(s)"
        ))
    return QualityReport(tuple(findings))
