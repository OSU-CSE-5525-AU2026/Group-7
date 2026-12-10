#!/usr/bin/env python3
"""Lightweight localhost review UI server for data/finetune/train.jsonl.

Reads train.jsonl in read-only mode and persists reviewer verdicts/notes to a
separate JSON file (default: review_ui/reviews.json).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "finetune" / "train.jsonl"
DEFAULT_COVERAGE_PATH = REPO_ROOT / "data" / "finetune" / "state" / "coverage.json"
DEFAULT_REVIEWS_PATH = Path(__file__).resolve().parent / "reviews.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

VALID_VERDICTS = {"ok", "wrong_label", "wrong_fact", "overclaims", "unclear"}

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}


class ReviewStore:
    """Thread-safe JSON store for human review verdicts and notes."""

    def __init__(self, reviews_path: Path) -> None:
        self.reviews_path = reviews_path
        self._lock = threading.Lock()

    def load(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return self._read_unlocked()

    def _read_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.reviews_path.exists():
            return {}
        try:
            raw = self.reviews_path.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else {}
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def upsert(self, record_id: str, verdict: str, note: str) -> dict[str, Any] | None:
        clean_verdict = (verdict or "").strip()
        clean_note = (note or "").strip()
        if clean_verdict and clean_verdict not in VALID_VERDICTS:
            raise ValueError(
                f"Invalid verdict {clean_verdict!r}; expected one of {sorted(VALID_VERDICTS)} or empty."
            )

        with self._lock:
            reviews = self._read_unlocked()
            if not clean_verdict and not clean_note:
                reviews.pop(record_id, None)
                entry = None
            else:
                entry = {
                    "verdict": clean_verdict,
                    "note": clean_note,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                reviews[record_id] = entry
            self._write_unlocked(reviews)
            return entry

    def _write_unlocked(self, reviews: dict[str, dict[str, Any]]) -> None:
        self.reviews_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(reviews, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".reviews_", suffix=".tmp", dir=str(self.reviews_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, self.reviews_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read records from a JSONL file without modifying it. Returns (records, skipped_lines)."""
    if not path.exists():
        return [], 0
    records: list[dict[str, Any]] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(obj, dict) and "id" in obj:
                records.append(obj)
            else:
                skipped += 1
    return records, skipped


def load_coverage(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def summarize_reviews(
    records: list[dict[str, Any]], reviews: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    counts = {v: 0 for v in VALID_VERDICTS}
    reviewed = 0
    flagged_total = 0
    flagged_reviewed = 0
    for rec in records:
        rid = rec.get("id", "")
        is_flagged = bool(rec.get("review_flag"))
        if is_flagged:
            flagged_total += 1
        rev = reviews.get(rid)
        verdict = rev.get("verdict", "") if isinstance(rev, dict) else ""
        if verdict in VALID_VERDICTS:
            counts[verdict] += 1
            reviewed += 1
            if is_flagged:
                flagged_reviewed += 1
    return {
        "total": len(records),
        "reviewed": reviewed,
        "unreviewed": len(records) - reviewed,
        "flagged_total": flagged_total,
        "flagged_reviewed": flagged_reviewed,
        "verdicts": counts,
    }


def export_csv_text(
    records: list[dict[str, Any]],
    reviews: dict[str, dict[str, Any]],
    scope: str = "reviewed",
) -> str:
    """Format records + reviews into the §10 review_sample.csv schema."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "label",
            "scenario",
            "assumptions",
            "explanation",
            "sources",
            "review_flag",
            "review_note",
            "reviewer_verdict",
            "reviewer_note",
        ]
    )
    for rec in records:
        rid = rec.get("id", "")
        rev = reviews.get(rid, {})
        verdict = rev.get("verdict", "") if isinstance(rev, dict) else ""
        note = rev.get("note", "") if isinstance(rev, dict) else ""
        if scope == "reviewed" and not verdict and not note:
            continue
        if scope == "issues" and (not verdict or verdict == "ok"):
            continue
        writer.writerow(
            [
                rid,
                rec.get("label", ""),
                rec.get("scenario", ""),
                " | ".join(rec.get("assumptions") or []),
                rec.get("explanation", ""),
                " | ".join(rec.get("sources") or []),
                rec.get("review_flag", False),
                rec.get("review_note", ""),
                verdict,
                note,
            ]
        )
    return buf.getvalue()


class AppContext:
    def __init__(self, train_path: Path, coverage_path: Path, reviews_path: Path) -> None:
        self.train_path = train_path
        self.coverage_path = coverage_path
        self.store = ReviewStore(reviews_path)


def make_handler(ctx: AppContext) -> type[BaseHTTPRequestHandler]:
    class ReviewHandler(BaseHTTPRequestHandler):
        server_version = "TaxAidReviewUI/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout quiet during automated runs unless verbose needed.
            pass

        def _send_bytes(
            self, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > 1_000_000:
                raise ValueError("Invalid request body length.")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object.")
            return data

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return

            if path == "/api/dataset":
                records, skipped = load_jsonl(ctx.train_path)
                reviews = ctx.store.load()
                cov = load_coverage(ctx.coverage_path)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "records": records,
                        "reviews": reviews,
                        "summary": summarize_reviews(records, reviews),
                        "coverage": cov,
                        "skipped_lines": skipped,
                        "train_path": str(ctx.train_path),
                        "reviews_path": str(ctx.store.reviews_path),
                        "valid_verdicts": sorted(VALID_VERDICTS),
                    },
                )
                return

            if path == "/api/export.csv":
                qs = parse_qs(parsed.query)
                scope = qs.get("scope", ["reviewed"])[0]
                if scope not in {"all", "reviewed", "issues"}:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid scope parameter."})
                    return
                records, _ = load_jsonl(ctx.train_path)
                reviews = ctx.store.load()
                csv_text = export_csv_text(records, reviews, scope=scope)
                filename = f"train_reviews_{scope}.csv"
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/csv; charset=utf-8",
                    csv_text.encode("utf-8"),
                    extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'},
                )
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/review":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            record_id = body.get("id")
            if not isinstance(record_id, str) or not record_id.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing record 'id'."})
                return

            verdict = body.get("verdict", "")
            note = body.get("note", "")
            if not isinstance(verdict, str) or not isinstance(note, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'verdict' and 'note' must be strings."})
                return

            try:
                entry = ctx.store.upsert(record_id.strip(), verdict, note)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            records, _ = load_jsonl(ctx.train_path)
            reviews = ctx.store.load()
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": record_id.strip(),
                    "review": entry,
                    "summary": summarize_reviews(records, reviews),
                },
            )

        def _serve_static(self, req_path: str) -> None:
            rel = "index.html" if req_path in ("", "/") else req_path.lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            static_root = STATIC_DIR.resolve()
            if static_root not in target.parents and target != static_root:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                return
            if not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            mime = MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
            self._send_bytes(HTTPStatus.OK, mime, target.read_bytes())

    return ReviewHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    train_path: Path = DEFAULT_TRAIN_PATH,
    coverage_path: Path = DEFAULT_COVERAGE_PATH,
    reviews_path: Path = DEFAULT_REVIEWS_PATH,
) -> ThreadingHTTPServer:
    ctx = AppContext(train_path=train_path, coverage_path=coverage_path, reviews_path=reviews_path)
    return ThreadingHTTPServer((host, port), make_handler(ctx))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the TaxAid train.jsonl localhost review UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH, help="Path to train.jsonl")
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE_PATH, help="Path to coverage.json")
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS_PATH, help="Path to reviews.json")
    args = parser.parse_args()

    server = create_server(
        host=args.host,
        port=args.port,
        train_path=args.train,
        coverage_path=args.coverage,
        reviews_path=args.reviews,
    )
    actual_port = server.server_address[1]
    print(f"TaxAid Review UI running at http://{args.host}:{actual_port}")
    print(f"  Reading dataset : {args.train}")
    print(f"  Saving reviews  : {args.reviews}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
