# CSV schema fingerprints

`schema_fingerprint(profile)` returns a deterministic SHA-256 digest for
the inferred structure of a `CSVProfile`.

~~~python
from csv_inspector import profile_csv, schema_fingerprint

profile = profile_csv("exports/today.csv")
fingerprint = schema_fingerprint(profile)
print(fingerprint)
~~~

The versioned canonical payload includes each column's name, position, and
inferred scalar type. It preserves duplicate headers and column order, so
reordering or ambiguous duplicate-name changes produce a different digest.

The digest deliberately excludes source path, delimiter, row count, examples,
distinct counts, missing-value counts, and row diagnostics. Therefore two
exports with different data but the same ordered names and inferred types
share a fingerprint.

The output is a lowercase 64-character SHA-256 hexadecimal string. It is
intended for deterministic change detection and cache keys, not authentication,
tamper-proof provenance, or a guarantee that two datasets contain the same data.
The payload version is explicit so a future schema definition can evolve
without silently pretending its fingerprint format is unchanged.
