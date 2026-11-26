"""SQLite in WAL mode. This file is the experiment record. results.tsv is only an export."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pareto_infer.state import INTERRUPTABLE, ExperimentState


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ExperimentRow:
    id: str
    parent_id: str | None
    state: str
    status: str | None
    commit_sha: str | None
    engine: str | None
    stage: str | None
    hypothesis: dict
    slack: str
    error: str
    created_at: str


@dataclass
class CandidateRow:
    id: str
    experiment_id: str | None
    parent_id: str | None
    git_ref: str
    commit_sha: str
    engine: str
    tensor_parallel: int
    status: str
    feasible: bool
    uncertainty: float
    vector: list[float]
    manifest: dict


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def close(self) -> None:
        self.conn.close()

    def _migrate(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
              id TEXT PRIMARY KEY,
              parent_id TEXT,
              state TEXT NOT NULL,
              status TEXT,
              commit_sha TEXT,
              engine TEXT,
              stage TEXT,
              hypothesis_json TEXT,
              slack TEXT,
              error TEXT,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS measurements (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              experiment_id TEXT NOT NULL,
              tier TEXT NOT NULL,
              trial INTEGER NOT NULL,
              concurrency INTEGER,
              metric TEXT NOT NULL,
              value REAL NOT NULL,
              raw_path TEXT
            );
            CREATE TABLE IF NOT EXISTS candidates (
              id TEXT PRIMARY KEY,
              experiment_id TEXT,
              parent_id TEXT,
              git_ref TEXT NOT NULL,
              commit_sha TEXT NOT NULL,
              engine TEXT,
              tensor_parallel INTEGER,
              status TEXT NOT NULL,
              feasible INTEGER NOT NULL,
              uncertainty REAL NOT NULL DEFAULT 0,
              vector_json TEXT NOT NULL,
              manifest_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              experiment_id TEXT,
              state TEXT,
              note TEXT,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS engine_verdicts (
              name TEXT PRIMARY KEY,
              supported INTEGER NOT NULL,
              installed INTEGER NOT NULL,
              fit_score REAL NOT NULL,
              reasons_json TEXT NOT NULL,
              notes_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def next_experiment_id(self) -> str:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM experiments").fetchone()
        return f"exp-{int(row['n']) + 1:04d}"

    def next_candidate_id(self) -> str:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM candidates").fetchone()
        return f"candidate-{int(row['n']):04d}"

    def create_experiment(self, parent_id: str | None, stage: str) -> str:
        exp_id = self.next_experiment_id()
        now = _now()
        self.conn.execute(
            """
            INSERT INTO experiments (id, parent_id, state, stage, hypothesis_json, slack, error, created_at, updated_at)
            VALUES (?, ?, ?, ?, '{}', '', '', ?, ?)
            """,
            (exp_id, parent_id, ExperimentState.PLANNED.value, stage, now, now),
        )
        self._event(exp_id, ExperimentState.PLANNED.value, "planned")
        self.conn.commit()
        return exp_id

    def set_state(self, exp_id: str, state: ExperimentState, **fields: object) -> None:
        assignments = ["state = ?", "updated_at = ?"]
        values: list[object] = [state.value, _now()]
        for key, value in fields.items():
            if key == "hypothesis":
                continue
            column = {
                "status": "status",
                "commit_sha": "commit_sha",
                "engine": "engine",
                "stage": "stage",
                "slack": "slack",
                "error": "error",
            }.get(key)
            if column is None:
                raise KeyError(key)
            assignments.append(f"{column} = ?")
            values.append(value)
        if "hypothesis" in fields:
            assignments.append("hypothesis_json = ?")
            values.append(json.dumps(fields["hypothesis"]))
        values.append(exp_id)
        self.conn.execute(f"UPDATE experiments SET {', '.join(assignments)} WHERE id = ?", values)
        self._event(exp_id, state.value, str(fields.get("error") or fields.get("status") or ""))
        self.conn.commit()

    def unfinished(self) -> list[ExperimentRow]:
        names = [state.value for state in INTERRUPTABLE]
        placeholders = ",".join("?" for _ in names)
        rows = self.conn.execute(
            f"SELECT * FROM experiments WHERE state IN ({placeholders}) ORDER BY created_at",
            names,
        ).fetchall()
        return [self._exp(row) for row in rows]

    def recent_experiments(self, limit: int = 30) -> list[ExperimentRow]:
        rows = self.conn.execute(
            "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._exp(row) for row in rows]

    def experiments(self) -> list[ExperimentRow]:
        rows = self.conn.execute("SELECT * FROM experiments ORDER BY created_at, rowid").fetchall()
        return [self._exp(row) for row in rows]

    def measurement_means(self) -> dict[tuple[str, str, int, str], float]:
        rows = self.conn.execute(
            """SELECT experiment_id, tier, concurrency, metric, AVG(value) AS mean
               FROM measurements WHERE raw_path IS NOT NULL
               GROUP BY experiment_id, tier, concurrency, metric"""
        ).fetchall()
        return {(row["experiment_id"], row["tier"], row["concurrency"], row["metric"]): row["mean"] for row in rows}

    def add_measurement(
        self,
        experiment_id: str,
        tier: str,
        trial: int,
        concurrency: int | None,
        metric: str,
        value: float,
        raw_path: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO measurements (experiment_id, tier, trial, concurrency, metric, value, raw_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (experiment_id, tier, trial, concurrency, metric, value, raw_path),
        )
        self.conn.commit()

    def insert_candidate(self, candidate: CandidateRow) -> None:
        with self.conn:
            self._insert_candidate(candidate)

    def finish_candidate(self, candidate: CandidateRow, drop_ids: list[str]) -> None:
        status = "kept" if candidate.feasible else candidate.status
        slack = "; ".join(candidate.manifest["validation"]["slack"])
        with self.conn:
            self._insert_candidate(candidate)
            self.conn.executemany("UPDATE candidates SET status = 'archived' WHERE id = ?",
                                  [(candidate_id,) for candidate_id in drop_ids])
            self.conn.execute(
                "UPDATE experiments SET state = ?, status = ?, slack = ?, error = '', updated_at = ? WHERE id = ?",
                (ExperimentState.ARCHIVED.value, status, slack, _now(), candidate.experiment_id),
            )
            self._event(candidate.experiment_id, status.upper(), status)
            self._event(candidate.experiment_id, ExperimentState.ARCHIVED.value, status)

    def _insert_candidate(self, candidate: CandidateRow) -> None:
        self.conn.execute(
            """
            INSERT INTO candidates (
              id, experiment_id, parent_id, git_ref, commit_sha, engine, tensor_parallel,
              status, feasible, uncertainty, vector_json, manifest_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                candidate.id,
                candidate.experiment_id,
                candidate.parent_id,
                candidate.git_ref,
                candidate.commit_sha,
                candidate.engine,
                candidate.tensor_parallel,
                candidate.status,
                int(candidate.feasible),
                candidate.uncertainty,
                json.dumps(candidate.vector),
                json.dumps(candidate.manifest),
                _now(),
            ),
        )

    def record_baseline(self, vector: list[float], feasible: bool, manifest: dict) -> None:
        with self.conn:
            for candidate in self.candidates("frontier"):
                if candidate.id != "candidate-0000" and candidate.manifest.get("validation", {}).get("estimate") != "conservative_90":
                    self.conn.execute("UPDATE candidates SET status = 'archived' WHERE id = ?", (candidate.id,))
        frontier_exists = any(candidate.id != "candidate-0000" for candidate in self.candidates("frontier"))
        self.conn.execute(
            """UPDATE candidates SET vector_json = ?, manifest_json = ?, feasible = ?, status = ?
               WHERE id = 'candidate-0000'""",
            (json.dumps(vector), json.dumps(manifest), int(feasible),
             "frontier" if feasible and not frontier_exists else "archived"),
        )
        self.conn.commit()

    def candidates(self, status: str | None = None) -> list[CandidateRow]:
        if status is None:
            rows = self.conn.execute("SELECT * FROM candidates ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM candidates WHERE status = ? ORDER BY id",
                (status,),
            ).fetchall()
        return [self._cand(row) for row in rows]

    def set_candidate_status(self, candidate_id: str, status: str) -> None:
        self.conn.execute("UPDATE candidates SET status = ? WHERE id = ?", (status, candidate_id))
        self.conn.commit()

    def save_verdicts(self, verdicts: list[dict]) -> None:
        self.conn.execute("DELETE FROM engine_verdicts")
        for verdict in verdicts:
            self.conn.execute(
                """
                INSERT INTO engine_verdicts (name, supported, installed, fit_score, reasons_json, notes_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    verdict["name"],
                    int(verdict["supported"]),
                    int(verdict["installed"]),
                    float(verdict["fit_score"]),
                    json.dumps(verdict["reasons"]),
                    json.dumps(verdict["notes"]),
                ),
            )
        self.conn.commit()

    def verdicts(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM engine_verdicts ORDER BY name").fetchall()
        return [
            {
                "name": row["name"],
                "supported": bool(row["supported"]),
                "installed": bool(row["installed"]),
                "fit_score": row["fit_score"],
                "reasons": json.loads(row["reasons_json"]),
                "notes": json.loads(row["notes_json"]),
            }
            for row in rows
        ]

    def export_tsv(self, path: Path) -> None:
        rows = self.conn.execute(
            "SELECT id, parent_id, state, status, commit_sha, engine, stage, slack, error FROM experiments ORDER BY created_at"
        ).fetchall()
        lines = ["id\tparent\tstate\tstatus\tcommit\tengine\tstage\tslack\terror"]
        for row in rows:
            lines.append(
                "\t".join(
                    str(row[key] or "").replace("\t", " ").replace("\r", " ").replace("\n", " ")
                    for key in ("id", "parent_id", "state", "status", "commit_sha", "engine", "stage", "slack", "error")
                )
            )
        path.write_text("\n".join(lines) + "\n")

    def _event(self, exp_id: str, state: str, note: str) -> None:
        self.conn.execute(
            "INSERT INTO events (experiment_id, state, note, created_at) VALUES (?, ?, ?, ?)",
            (exp_id, state, note, _now()),
        )

    def _exp(self, row: sqlite3.Row) -> ExperimentRow:
        return ExperimentRow(
            id=row["id"],
            parent_id=row["parent_id"],
            state=row["state"],
            status=row["status"],
            commit_sha=row["commit_sha"],
            engine=row["engine"],
            stage=row["stage"],
            hypothesis=json.loads(row["hypothesis_json"] or "{}"),
            slack=row["slack"] or "",
            error=row["error"] or "",
            created_at=row["created_at"],
        )

    def _cand(self, row: sqlite3.Row) -> CandidateRow:
        return CandidateRow(
            id=row["id"],
            experiment_id=row["experiment_id"],
            parent_id=row["parent_id"],
            git_ref=row["git_ref"],
            commit_sha=row["commit_sha"],
            engine=row["engine"] or "",
            tensor_parallel=int(row["tensor_parallel"] or 1),
            status=row["status"],
            feasible=bool(row["feasible"]),
            uncertainty=float(row["uncertainty"] or 0),
            vector=json.loads(row["vector_json"] or "[]"),
            manifest=json.loads(row["manifest_json"] or "{}"),
        )
