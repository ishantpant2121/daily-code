"""Tests for deterministic CSV schema fingerprints."""
import tempfile
import unittest
from pathlib import Path

from csv_inspector import profile_csv
from csv_inspector.fingerprint import schema_fingerprint


class CSVSchemaFingerprintTests(unittest.TestCase):
    def setUp(self):
        self.paths = []

    def tearDown(self):
        for path in self.paths:
            path.unlink(missing_ok=True)

    def profile(self, content):
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".csv", delete=False
        )
        with handle:
            handle.write(content)
        path = Path(handle.name)
        self.paths.append(path)
        return profile_csv(path)

    def test_same_schema_ignores_path_and_row_values(self):
        first = self.profile("id,amount\\n1,2.5\\n")
        second = self.profile("id,amount\\n900,4.5\\n800,7.5\\n")
        self.assertEqual(schema_fingerprint(first), schema_fingerprint(second))

    def test_column_order_changes_fingerprint(self):
        first = self.profile("id,name\\n1,Ada\\n")
        second = self.profile("name,id\\nAda,1\\n")
        self.assertNotEqual(schema_fingerprint(first), schema_fingerprint(second))

    def test_column_name_changes_fingerprint(self):
        first = self.profile("id\\n1\\n")
        second = self.profile("customer_id\\n1\\n")
        self.assertNotEqual(schema_fingerprint(first), schema_fingerprint(second))

    def test_inferred_type_changes_fingerprint(self):
        first = self.profile("amount\\n1\\n2\\n")
        second = self.profile("amount\\n1.5\\n2.5\\n")
        self.assertNotEqual(schema_fingerprint(first), schema_fingerprint(second))

    def test_duplicate_headers_are_preserved_in_fingerprint(self):
        first = self.profile("id,name\\n1,Ada\\n")
        second = self.profile("id,name,name\\n1,Ada,Other\\n")
        self.assertNotEqual(schema_fingerprint(first), schema_fingerprint(second))

    def test_digest_is_lowercase_sha256_hex(self):
        digest = schema_fingerprint(self.profile("id\\n1\\n"))
        self.assertEqual(len(digest), 64)
        self.assertTrue(all(char in "0123456789abcdef" for char in digest))

    def test_rejects_non_profile(self):
        with self.assertRaises(TypeError):
            schema_fingerprint(object())


if __name__ == "__main__":
    unittest.main()
