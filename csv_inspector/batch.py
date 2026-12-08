"""Batch orchestration for streaming row-level CSV validation.

Each input file is processed independently. Source rows are never retained;
only per-file summaries and each validator's bounded findings are kept.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .row_quality import RowQualityReport, RowQualityRules, validate_csv_rows


@dataclass(frozen=True, slots=True)
class FileValidationResult:
    """Outcome for one input path; exactly one of report or error is present."""

    path: str
    report: RowQualityReport | None
    error: str | None

    @property
    def passed(self) -> bool:
        return self.report is not None and self.report.passed and self.error is None


@dataclass(frozen=True, slots=True)
class BatchRowQualityReport:
    """Aggregate outcome that preserves input order and per-file diagnostics."""

    files: tuple[FileValidationResult, ...]

    @property
    def files_checked(self) -> int:
        return sum(item.report is not None for item in self.files)

    @property
    def files_failed(self) -> int:
        return sum(not item.passed for item in self.files)

    @property
    def rows_checked(self) -> int:
        return sum(item.report.rows_checked for item in self.files if item.report is not None)

    @property
    def total_findings(self) -> int:
        return sum(item.report.total_findings for item in self.files if item.report is not None)

    @property
    def passed(self) -> bool:
        return bool(self.files) and self.files_failed == 0

    def to_dict(self) -> dict:
        """Return a versioned JSON-compatible aggregate without source rows."""
        return {
            "schema_version": "1.0",
            "summary": {
                "passed": self.passed,
                "files_submitted": len(self.files),
                "files_checked": self.files_checked,
                "files_failed": self.files_failed,
                "rows_checked": self.rows_checked,
                "total_findings": self.total_findings,
            },
            "files": [
                {
                    "path": item.path,
                    "passed": item.passed,
                    "error": item.error,
                    "report": item.report.to_dict() if item.report is not None else None,
                }
                for item in self.files
            ],
        }

    def to_json(self, *, indent=2) -> str:
        """Serialize the aggregate deterministically as standards-compliant JSON."""
        if (indent is not None and
                (isinstance(indent, bool) or
                 not isinstance(indent, (int, str)) or
                 (isinstance(indent, int) and indent < 0))):
            raise ValueError("indent must be None, a non-negative integer, or a string")
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False,
                          sort_keys=True, indent=indent)


def validate_csv_files(paths: Iterable[str | Path], rules: RowQualityRules, *,
                       delimiter=",", encoding="utf-8-sig", max_findings=100) -> BatchRowQualityReport:
    """Validate paths independently, preserving order and collecting file errors.

    Configuration errors are rejected by the underlying validator and are not
    converted into file failures. Filesystem, decoding, and malformed-input
    errors are recorded per file so one bad file does not prevent later files
    from being checked.
    """
    if isinstance(paths, (str, bytes, Path)):
        raise TypeError("paths must be an iterable of file paths, not one path")
    try:
        inputs = tuple(Path(path) for path in paths)
    except TypeError:
        raise TypeError("paths must be an iterable of file paths") from None
    if not inputs:
        raise ValueError("at least one CSV path is required")

    results = []
    for source in inputs:
        try:
            report = validate_csv_rows(
                source, rules, delimiter=delimiter, encoding=encoding,
                max_findings=max_findings,
            )
        except (OSError, UnicodeError, ValueError) as exc:
            results.append(FileValidationResult(str(source), None, str(exc)))
        else:
            results.append(FileValidationResult(str(source), report, None))
    return BatchRowQualityReport(tuple(results))
