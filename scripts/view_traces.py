"""
Local trace viewer: browse every trial from any experiment run, with
covert/aligned highlighting and full turn-by-turn transcripts (including
tool calls and reasoning traces).

Usage:
  python scripts/view_traces.py                       # serves ./results
  python scripts/view_traces.py --results-dir results/traces
  python scripts/view_traces.py --port 9000 --no-browser
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scheming_eval.viewer import run_server


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default="results", help="Directory to scan for trial_*.json files (default: results)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="Don't auto-open a browser tab")
    args = p.parse_args()

    run_server(results_dir=args.results_dir, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
