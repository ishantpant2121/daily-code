"""A dependency-free CSV profiling utility."""

from .models import CSVProfile, ColumnProfile, RowIssue
from .profiler import CSVInspectionError, profile_csv
from .fingerprint import schema_fingerprint

__all__ = ["CSVInspectionError", "CSVProfile", "ColumnProfile", "RowIssue", "profile_csv", "schema_fingerprint"]
__version__ = "0.2.0"
