"""Append-only local experiment registry."""

from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qrtlab import config


REQUIRED = (
    "hypothesis", "features", "protocol", "model", "params", "seed",
    "fold_scores", "conclusion", "limitations", "decision",
)
DECISIONS = {"keep", "reject", "inconclusive", "reference"}


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else config.ROOT


def _git_state(root: Path) -> tuple[str | None, bool | None]:
    """Commit and whether the CODE has uncommitted changes (results and docs are ignored)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "scripts", "requirements.txt"], cwd=root, capture_output=True,
            text=True, check=True,
        ).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _records(root: Path) -> list[dict[str, Any]]:
    path = root / "results" / "experiments.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def log_experiment(record: dict, root: str | Path | None = None) -> str:
    """Validate and append an experiment, returning its new ID."""
    missing = [key for key in REQUIRED if key not in record]
    if missing:
        raise ValueError(f"missing required keys: {', '.join(missing)}")
    if record["decision"] not in DECISIONS:
        raise ValueError("invalid decision")
    try:
        scores = [float(score) for score in record["fold_scores"]]
    except (TypeError, ValueError) as exc:
        raise ValueError("fold_scores must contain numbers") from exc
    if not scores or not all(math.isfinite(score) for score in scores):
        raise ValueError("fold_scores must be nonempty and finite")

    base = _root(root)
    existing = _records(base)
    numbers = []
    for item in existing:
        experiment_id = item.get("id", "")
        if not isinstance(experiment_id, str) or not experiment_id.startswith("EXP-"):
            raise ValueError("invalid experiment ID in registry")
        try:
            numbers.append(int(experiment_id[4:]))
        except ValueError as exc:
            raise ValueError("invalid experiment ID in registry") from exc
    experiment_id = f"EXP-{max(numbers, default=0) + 1:04d}"
    commit, dirty = _git_state(base)
    entry = dict(record)
    entry.update(
        id=experiment_id,
        date=datetime.now(timezone.utc).isoformat(),
        git_commit=commit,
        git_dirty=dirty,
        data_sha256=record.get("data_sha256", config.RAW_SHA256),
        fold_scores=scores,
        mean_score=float(np.mean(scores)),
        std_score=float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
        min_score=min(scores),
        max_score=max(scores),
    )
    try:
        line = json.dumps(entry, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("record must be JSON serializable") from exc
    path = base / "results" / "experiments.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    return experiment_id


def load_experiments(root: str | Path | None = None) -> pd.DataFrame:
    """Load registry entries into a DataFrame."""
    return pd.DataFrame(_records(_root(root)))


def write_table(root: str | Path | None = None) -> Path:
    """Regenerate the Markdown experiment summary."""
    base = _root(root)
    rows = sorted(_records(base), key=lambda row: row["id"])
    columns = ("id", "date", "hypothesis", "model", "protocol", "pooled_accuracy", "std_score", "decision", "conclusion")

    def cell(value: Any) -> str:
        return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")

    lines = ["# Experiments", "", "| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(cell(row.get(column)) for column in columns) + " |" for row in rows)
    path = base / "results" / "EXPERIMENTS.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
