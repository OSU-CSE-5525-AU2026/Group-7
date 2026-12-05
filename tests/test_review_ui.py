import csv
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from review_ui.server import create_server


SAMPLE_RECORDS = [
    {
        "id": "gen-000001",
        "iteration": 1,
        "scenario": "I worked at the campus cafe and got a W-2.",
        "label": "Form W-2",
        "related_resources": ["1040"],
        "assumptions": ["Student is an employee."],
        "explanation": "Campus cafe wages are generally reported on Form W-2. Confirm in About Form W-2.",
        "sources": ["About Form W-2"],
        "persona": {"status": "undergrad", "international": False, "dependent": "yes"},
        "style": "plain",
        "confusable_with": "Schedule C (Form 1040)",
        "generator_confidence": "high",
        "review_flag": False,
        "review_note": "",
    },
    {
        "id": "gen-000002",
        "iteration": 2,
        "scenario": "F-1 student from China working as an RA for $4,000.",
        "label": "Form 8233",
        "related_resources": ["w2", "8843"],
        "assumptions": ["Nonresident alien in first five years."],
        "explanation": "Form 8233 may apply to treaty-exempt wages. Confirm with your international office.",
        "sources": ["About Form 8233", "Publication 519"],
        "persona": {"status": "grad", "international": "nonresident", "dependent": "no"},
        "style": "amount_given",
        "confusable_with": "Form W-2",
        "generator_confidence": "high",
        "review_flag": True,
        "review_note": "Verify treaty threshold.",
    },
]


class ReviewUIServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        root = Path(self.tmpdir.name)
        self.train_path = root / "train.jsonl"
        self.coverage_path = root / "coverage.json"
        self.reviews_path = root / "reviews.json"

        with self.train_path.open("w", encoding="utf-8") as f:
            for rec in SAMPLE_RECORDS:
                f.write(json.dumps(rec) + "\n")
            f.write("{broken json line\n")

        self.coverage_path.write_text(
            json.dumps({"total": 2, "target_total": 3000, "labels": {}, "confusable_with_nonnull_pct": 100.0}),
            encoding="utf-8",
        )

        self.server = create_server(
            host="127.0.0.1",
            port=0,
            train_path=self.train_path,
            coverage_path=self.coverage_path,
            reviews_path=self.reviews_path,
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmpdir.cleanup()

    def _get(self, path: str) -> tuple[int, bytes]:
        with urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            return resp.status, resp.read()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_static_and_health(self) -> None:
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok"})

        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"TaxAid", html)

    def test_dataset_skips_bad_lines_and_keeps_train_read_only(self) -> None:
        before = self.train_path.read_text(encoding="utf-8")
        status, raw = self._get("/api/dataset")
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(data["records"]), 2)
        self.assertEqual(data["skipped_lines"], 1)
        self.assertEqual(data["summary"]["flagged_total"], 1)
        self.assertEqual(self.train_path.read_text(encoding="utf-8"), before)

    def test_save_clear_and_export_reviews(self) -> None:
        status, res = self._post_json(
            "/api/review",
            {"id": "gen-000001", "verdict": "ok", "note": "Looks good"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(res["review"]["verdict"], "ok")
        self.assertEqual(res["summary"]["reviewed"], 1)

        status, res2 = self._post_json(
            "/api/review",
            {"id": "gen-000002", "verdict": "wrong_fact", "note": "Check treaty article"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(res2["summary"]["flagged_reviewed"], 1)

        # Export issues only
        status, csv_bytes = self._get("/api/export.csv?scope=issues")
        self.assertEqual(status, 200)
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "gen-000002")
        self.assertEqual(rows[0]["reviewer_verdict"], "wrong_fact")

        # Clear verdict
        status, res3 = self._post_json(
            "/api/review",
            {"id": "gen-000001", "verdict": "", "note": ""},
        )
        self.assertEqual(status, 200)
        self.assertIsNone(res3["review"])
        self.assertEqual(res3["summary"]["reviewed"], 1)

    def test_invalid_verdict_rejected(self) -> None:
        req = Request(
            f"http://127.0.0.1:{self.port}/api/review",
            data=json.dumps({"id": "gen-000001", "verdict": "bogus", "note": ""}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
