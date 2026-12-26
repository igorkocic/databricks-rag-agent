import json, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from core import chunk, cites_expected, mask_pii


class CoreTest(unittest.TestCase):
    def test_mask(self):
        out = mask_pii("Mail jane.doe@example.com or call +56 9 1234 5678 within 30 days.")
        self.assertEqual(out, "Mail [EMAIL] or call [PHONE] within 30 days.")

    def test_chunks(self):
        rows = chunk("a.md", "# A\none two\n## B\n" + "w " * 250)
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({r["id"] for r in rows}), 4)

    def test_every_expected_source_exists(self):
        for line in (ROOT / "data/questions.jsonl").read_text().splitlines():
            self.assertTrue((ROOT / "data" / json.loads(line)["source"]).exists())

    def test_citation(self):
        self.assertTrue(cites_expected("30 days [a.md]", "a.md"))
        self.assertFalse(cites_expected("30 days", "a.md"))


if __name__ == "__main__":
    unittest.main()
