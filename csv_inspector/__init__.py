"""A dependency-free CSV profiling and quality utility."""

from .models import CSVProfile, ColumnProfile, RowIssue
from .profiler import CSVInspectionError, profile_csv
from .fingerprint import schema_fingerprint
from .quality import ColumnRule, QualityFinding, QualityReport, QualityRules, validate_profile

__all__ = [
    "CSVInspectionError", "CSVProfile", "ColumnProfile", "RowIssue",
    "profile_csv", "schema_fingerprint", "ColumnRule", "QualityFinding",
    "QualityReport", "QualityRules", "validate_profile",
]
__version__ = "0.2.0"
