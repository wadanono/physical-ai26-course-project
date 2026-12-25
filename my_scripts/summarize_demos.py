"""Summarize the DEMO lines that scripts/datagen/generate.py prints, one row per log.

    uv run python my_scripts/summarize_demos.py logs/pilot_*.log
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

LIFTED_CM = 3.0  # below this the utensil never left the table
HALF_SIZE_CM = 5.0  # half the side of the evaluation square


def outcome(utensil: dict) -> str:
    if max(abs(v) for v in utensil["off_cm"]) <= HALF_SIZE_CM:
        return "ok"
    return "not_lifted" if utensil["lift_cm"] < LIFTED_CM else "lifted_but_outside"


def read(path: Path) -> tuple[list[dict], int | None]:
    rows, wall = [], None
    for line in path.read_text(errors="replace").splitlines():
        if match := re.search(r"DEMO (\{.*\})", line):
            rows.append(json.loads(match[1]))
        elif match := re.match(r"WALL_SECONDS (\d+)", line):
            wall = int(match[1])
    return [r for r in rows if "fork" in r and "knife" in r], wall


def summarize(path: Path) -> str:
    rows, wall = read(path)
    if not rows:
        return f"{path.name}: no finished attempts"
    n = len(rows)
    saved, official = sum(r["saved"] for r in rows), sum(r["official"] for r in rows)
    loose = sum(r["saved"] and not r["official"] for r in rows)
    lines = [
        f"{path.name}",
        f"  attempts {n}   saved {saved} ({saved / n:.0%})   pass the evaluation rule {official} ({official / n:.0%})",
        f"  saved although the evaluation would reject them: {loose}",
    ]
    for name in ("fork", "knife"):
        kinds = [outcome(r[name]) for r in rows]
        lines.append(
            f"  {name:5s} in its square {kinds.count('ok')}   not lifted {kinds.count('not_lifted')}"
            f"   lifted but outside {kinds.count('lifted_but_outside')}"
        )
    if wall:
        lines.append(f"  {wall / n:.0f} s per attempt including start-up")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print("\n\n".join(summarize(Path(p)) for p in sys.argv[1:]))


if __name__ == "__main__":
    main()
