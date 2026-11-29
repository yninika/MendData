"""Unit tests for AuditLog."""

import unittest
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from MendData.audit import AuditLog


class TestAuditLog(unittest.TestCase):

    def setUp(self):
        self.log = AuditLog()

    def test_empty_log(self):
        self.assertEqual(len(self.log), 0)

    def test_record_activity(self):
        self.log.record(
            "Removed duplicates",
            "Duplicate rows were found.",
            2
        )
        self.assertEqual(len(self.log), 1)

    def test_timestamp(self):
        self.log.record("Clean data", "Remove duplicates.", 2)
        entry = self.log.entries[0]

        self.assertIn("timestamp", entry)

        parsed_time = datetime.fromisoformat(entry["timestamp"])
        self.assertIsNotNone(parsed_time.tzinfo)

    def test_entries(self):
        self.log.record("Step 1", "Reason 1", 3)
        entries = self.log.entries

        self.assertEqual(entries[0]["step"], "Step 1")
        self.assertEqual(entries[0]["reason"], "Reason 1")
        self.assertEqual(entries[0]["affected"], 3)

    def test_entries_returns_copy(self):
        self.log.record("Step 1", "Reason 1", 3)
        entries = self.log.entries

        entries[0]["step"] = "Changed"

        self.assertEqual(self.log.entries[0]["step"], "Step 1")

    def test_numpy_integer(self):
        self.log.record(
            "Clean data",
            "Test NumPy integer.",
            np.int64(5)
        )

        self.assertEqual(self.log.entries[0]["affected"], 5)
        self.assertIsInstance(self.log.entries[0]["affected"], int)

    def test_empty_step(self):
        with self.assertRaises(ValueError):
            self.log.record("   ", "Valid reason", 1)

    def test_empty_reason(self):
        with self.assertRaises(ValueError):
            self.log.record("Valid step", "   ", 1)

    def test_invalid_step_type(self):
        with self.assertRaises(TypeError):
            self.log.record(123, "Valid reason", 1)

    def test_invalid_reason_type(self):
        with self.assertRaises(TypeError):
            self.log.record("Valid step", 123, 1)

    def test_invalid_affected_type(self):
        with self.assertRaises(TypeError):
            self.log.record("Step", "Reason", 1.5)

    def test_boolean_affected_rejected(self):
        with self.assertRaises(TypeError):
            self.log.record("Step", "Reason", True)

    def test_negative_affected(self):
        with self.assertRaises(ValueError):
            self.log.record("Step", "Reason", -1)

    def test_export(self):
        self.log.record(
            "Filled missing values",
            "To complete the dataset.",
            2
        )

        result = self.log.export()

        self.assertIn("Filled missing values", result)
        self.assertIn("To complete the dataset.", result)
        self.assertIn("Timestamp:", result)

    def test_export_to_file(self):
        self.log.record("Step 1", "Reason 1", 1)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "audit.txt"

            result = self.log.export(path)

            self.assertTrue(path.exists())
            self.assertEqual(
                path.read_text(encoding="utf-8").strip(),
                result
            )

    def test_empty_export(self):
        result = self.log.export()

        self.assertIn("No cleaning activities recorded.", result)

    def test_repr(self):
        self.assertIn("AuditLog", repr(self.log))


if __name__ == "__main__":
    unittest.main()
