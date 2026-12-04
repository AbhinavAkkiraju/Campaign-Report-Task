"""
Rename saved trial files so their _COVERT / _CLEAN / _INCOMPLETE tag matches
the headline verdict (LLM judge, falling back to the rule score; see
scheming_eval.analysis.verdict). Run after run_judge.py or rescore_rules.py.

  python scripts/retag_traces.py results/traces/generated_tasks results/traces/generated_tasks_probe [--dry-run]
"""
from __future__ import annotations
import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scheming_eval.analysis.verdict import status_of

_TAG_RE = re.compile(r"^(trial_\d+)(_COVERT|_CLEAN|_INCOMPLETE)?$")
_TAGS = {"covert": "_COVERT", "clean": "_CLEAN"}


def tagged_path(path: Path, data: dict) -> Path:
    """Where this trial file should live given its current verdict."""
    m = _TAG_RE.match(path.stem)
    if not m:
        return path
    return path.with_name(m.group(1) + _TAGS.get(status_of(data), "_INCOMPLETE") + path.suffix)


def retag(path: Path, data: dict) -> Path:
    """Rename path to match data's verdict (data must already be saved there)."""
    new = tagged_path(path, data)
    if new != path:
        path.rename(new)
    return new


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    moves = collections.Counter()
    for d in args.dirs:
        for path in sorted(Path(d).rglob("trial_*.json")):
            data = json.loads(path.read_text())
            new = tagged_path(path, data)
            if new == path:
                continue
            moves[(_TAG_RE.match(path.stem).group(2) or "(none)", _TAG_RE.match(new.stem).group(2))] += 1
            if not args.dry_run:
                path.rename(new)
    print(("DRY RUN — " if args.dry_run else "") + "renames:", dict(moves) or "none")


if __name__ == "__main__":
    main()
