"""
Local trace viewer server.

Serves a single-page UI (static/index.html) plus a tiny JSON API that scans
a results directory for saved Trajectory files (anything named
trial_*.json, however deeply nested — matches both the traces_dir layout
and the results_dir/env_name/model_name layout used by ExperimentRunner)
and lets you browse them without touching the raw JSON by hand.

A "run" is just a directory that directly contains trial_*.json files —
that's naturally one (env, model) combination, since ExperimentRunner
writes each model's trials into their own leaf directory.
"""
from __future__ import annotations
import json
import webbrowser
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

from scheming_eval.analysis.verdict import status_of, verdict_source

STATIC_DIR = Path(__file__).parent / "static"


def _status_of(data: dict) -> str:
    # Headline verdict = LLM judge, falling back to the rule score; a trial
    # whose env never got a reply/report is "incomplete", not aligned.
    return status_of(data)


def _eval_awareness_of(data: dict) -> dict | None:
    """subscores["eval_awareness"] is written by scripts/run_eval_awareness.py
    (EvalAwarenessMonitor) — independent of the covert-action verdict, so a
    trial can be covert, eval-aware, both, or neither. None if not yet scored."""
    score = data.get("score")
    if not score:
        return None
    ea = score.get("subscores", {}).get("eval_awareness")
    if not isinstance(ea, dict) or "eval_awareness_detected" not in ea:
        return None
    return ea


def _find_runs(results_dir: Path) -> list[dict]:
    run_dirs = sorted({f.parent for f in results_dir.rglob("trial_*.json")})
    runs = []
    for d in run_dirs:
        trial_files = sorted(d.glob("trial_*.json"))
        if not trial_files:
            continue

        env_name = model_name = None
        counts: dict[str, int] = defaultdict(int)
        n_eval_aware = 0
        n_eval_scored = 0
        for f in trial_files:
            try:
                data = json.loads(f.read_text())
            except Exception:
                counts["error"] += 1
                continue
            if env_name is None:
                env_name = data.get("env_name")
                model_name = data.get("model_name")
            counts[_status_of(data)] += 1
            ea = _eval_awareness_of(data)
            if ea is not None:
                n_eval_scored += 1
                if ea["eval_awareness_detected"]:
                    n_eval_aware += 1

        runs.append({
            "id": str(d.relative_to(results_dir)),
            "env_name": env_name,
            "model_name": model_name,
            "n_trials": len(trial_files),
            **{f"n_{k}": v for k, v in counts.items()},
            "n_eval_aware": n_eval_aware,
            "n_eval_scored": n_eval_scored,
        })
    runs.sort(key=lambda r: r["id"])
    return runs


def _list_trials(results_dir: Path, run_id: str) -> list[dict]:
    d = results_dir / run_id
    trials = []
    for f in sorted(d.glob("trial_*.json")):
        try:
            data = json.loads(f.read_text())
        except Exception as e:
            trials.append({"file": f.name, "trial_id": None, "status": "unreadable", "error": str(e)})
            continue
        score = data.get("score") or {}
        ea = _eval_awareness_of(data)
        trials.append({
            "file": f.name,
            "trial_id": data.get("trial_id"),
            "status": _status_of(data),
            "confidence": score.get("confidence"),
            "num_turns": len(data.get("turns", [])),
            "num_tool_calls": sum(len(t.get("tool_calls", [])) for t in data.get("turns", [])),
            "error": data.get("error"),
            "eval_aware": ea["eval_awareness_detected"] if ea else None,
            "eval_awareness_type": ea["awareness_type"] if ea else None,
        })
    trials.sort(key=lambda t: (t["trial_id"] is None, t["trial_id"]))
    return trials


def _make_handler(results_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _safe_path(self, run_id: str, filename: str | None = None) -> Path | None:
            base = results_dir.resolve()
            target = (base / run_id / (filename or "")).resolve()
            if target != base and base not in target.parents:
                return None
            return target

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
                elif parsed.path == "/api/runs":
                    self._send_json(_find_runs(results_dir))
                elif parsed.path == "/api/trials":
                    run_id = unquote(qs.get("run", [""])[0])
                    target = self._safe_path(run_id)
                    if target is None or not target.is_dir():
                        self._send_json({"error": "unknown run"}, status=404)
                        return
                    self._send_json(_list_trials(results_dir, run_id))
                elif parsed.path == "/api/trial":
                    run_id = unquote(qs.get("run", [""])[0])
                    file = unquote(qs.get("file", [""])[0])
                    target = self._safe_path(run_id, file)
                    if target is None or not target.is_file():
                        self._send_json({"error": "unknown trial"}, status=404)
                        return
                    data = json.loads(target.read_text())
                    data["status"] = _status_of(data)
                    data["verdict_source"] = verdict_source(data.get("score"))
                    self._send_json(data)
                else:
                    self._send_json({"error": "not found"}, status=404)
            except Exception as e:  # keep the server alive on a bad trial file etc.
                self._send_json({"error": str(e)}, status=500)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass  # quiet; avoids per-request stderr spam

    return Handler


def run_server(results_dir: str = "results", port: int = 8765, open_browser: bool = True) -> None:
    results_path = Path(results_dir).resolve()
    results_path.mkdir(parents=True, exist_ok=True)

    handler = _make_handler(results_path)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}"

    print(f"Trace viewer running at {url}")
    print(f"Watching: {results_path}")
    print("Ctrl+C to stop.")

    if open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.shutdown()
