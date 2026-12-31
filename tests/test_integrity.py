"""Integrity checks for the language entry point."""
import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SourceIntegrity(unittest.TestCase):
    def test_study_parser(self):
        entry = ROOT / "src_clean/pipelines/train_final_slide_friction_grounding.py"
        self.assertEqual(
            hashlib.sha256(entry.read_bytes()).hexdigest(),
            "10083a474e2c4279da5d4b29c8f46fc290ad2027193bd33748baa4da126717ca",
        )
