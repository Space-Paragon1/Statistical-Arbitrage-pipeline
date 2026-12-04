"""Durable state for the live job: one JSON document plus one record per run.

Layout of a state directory::

    state.json            strategy state after the last completed run
    runs/<YYYY-MM-DD>.json one record per decision date (signals, checks, orders)

Writes are atomic (a temporary file in the same directory, then ``os.replace``),
so a crash mid-write leaves the previous version intact. ``state.json`` carries
a schema version and the configuration hash it was produced with; loading a
state written by a different configuration is refused, because the positions
in it would not be ones this strategy would hold.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class StateError(RuntimeError):
    """The state on disk cannot be used with this configuration."""


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class StateStore:
    root: Path

    @property
    def state_path(self) -> Path:
        return Path(self.root) / "state.json"

    @property
    def runs_dir(self) -> Path:
        return Path(self.root) / "runs"

    def load(self, config_hash: str) -> dict[str, Any] | None:
        """The saved state, or None if there is none yet."""
        if not self.state_path.exists():
            return None
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise StateError(
                f"{self.state_path} has schema {payload.get('schema_version')}, "
                f"expected {SCHEMA_VERSION}"
            )
        if payload.get("config_hash") != config_hash:
            raise StateError(
                f"{self.state_path} was written by configuration {payload.get('config_hash')}, "
                f"not {config_hash}; use a new state directory for a new configuration"
            )
        return payload

    def save(self, config_hash: str, decision_date: str, strategy: dict[str, Any]) -> None:
        atomic_write_json(
            self.state_path,
            {
                "schema_version": SCHEMA_VERSION,
                "config_hash": config_hash,
                "last_decision_date": decision_date,
                "strategy": strategy,
            },
        )

    def last_decision_date(self, config_hash: str) -> str | None:
        payload = self.load(config_hash)
        return None if payload is None else payload.get("last_decision_date")

    def write_run(self, decision_date: str, record: dict[str, Any]) -> Path:
        path = self.runs_dir / f"{decision_date}.json"
        atomic_write_json(path, record)
        return path

    def runs(self) -> list[dict[str, Any]]:
        """Every run record, oldest first."""
        if not self.runs_dir.exists():
            return []
        return [
            json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.runs_dir.glob("*.json"))
        ]
