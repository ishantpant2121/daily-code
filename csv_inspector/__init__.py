"""A dependency-free CSV profiling and quality utility."""

from .models import CSVProfile, ColumnProfile, RowIssue
from .profiler import CSVInspectionError, profile_csv
from .fingerprint import schema_fingerprint
from .quality import ColumnRule, QualityFinding, QualityReport, QualityRules, validate_profile
from .row_quality import RowComparison, RowFinding, RowQualityReport, RowQualityRules, RowRule, validate_csv_rows
from .batch import BatchRowQualityReport, FileValidationResult, validate_csv_files

__all__ = [
    "CSVInspectionError", "CSVProfile", "ColumnProfile", "RowIssue",
    "profile_csv", "schema_fingerprint", "ColumnRule", "QualityFinding",
    "QualityReport", "QualityRules", "validate_profile", "RowFinding",
    "RowQualityReport", "RowQualityRules", "RowRule", "RowComparison", "validate_csv_rows",
    "BatchRowQualityReport", "FileValidationResult", "validate_csv_files",
]
__version__ = "0.2.0"
