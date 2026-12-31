"""Persistent expert queue: triage_queue.csv (everything) and verified_dataset.csv (confirmed / relabelled / auto).

UI-independent so it can be tested without Streamlit. Writes are atomic (temp file + rename) and every
expert decision is stamped with reviewer and UTC time. Re-reviewing a clip overwrites its earlier decision.
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

QUEUE_COLUMNS = ["clip_id", "source_file", "engine", "start_s", "end_s", "species", "common_name", "confidence",
                 "iucn_status", "tier", "reason", "spot_check", "threat_weight", "out_of_range", "range_note", "detail", "audio_path", "audio_note",
                 "status", "final_species", "reviewer", "reviewed_at_utc", "spot_checked", "spot_checked_by", "spot_checked_utc"]
VERIFIED_COLUMNS = ["clip_id", "source_file", "engine", "start_s", "end_s", "original_species", "original_confidence",
                    "final_species", "action", "needs_spot_check", "reviewer", "reviewed_at_utc", "audio_path"]
QUARANTINE_COLUMNS = ["clip_id", "source_file", "engine", "start_s", "end_s", "species", "confidence", "snr_db", "gates_failed",
                      "reason", "quarantined_utc"]
ACTIONS = {"confirm": "confirmed", "relabel": "relabelled", "reject": "rejected"}
RUN_COLUMNS = ["source_file", "mode", "raw_seconds", "kept_seconds", "logged_at_utc"]
NUMERIC = {"start_s", "end_s", "confidence", "threat_weight", "original_confidence", "raw_seconds", "kept_seconds", "snr_db"}
BOOLEAN = {"spot_check", "needs_spot_check", "out_of_range", "spot_checked"}
TIER_STATUS = {"EXPERT_REVIEW": "pending", "AUTO_VERIFIED": "auto", "BACKGROUND": "background"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


class QueueStore:
    def __init__(self, root="data"):
        self.root = Path(root)
        self.queue_path = self.root / "triage_queue.csv"
        self.verified_path = self.root / "verified_dataset.csv"
        self.clip_dir = self.root / "clips"
        self.runs_path = self.root / "run_log.csv"
        self.domains_path = self.root / "auto_domains.csv"             # source_file -> auto-detected domain (cws.router)
        self.quarantine_path = self.root / "auto_quarantine.csv"       # written only by the autonomous watchdog (cws.autonomous)

    # -- reading ----------------------------------------------------------------------------------
    def _read(self, path: Path, cols) -> pd.DataFrame:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame(columns=cols)
        df = pd.read_csv(path, dtype=str, keep_default_na=False)      # text first: empty columns stay text
        for c in cols:
            if c not in df:
                df[c] = ""
        df = df[cols].copy()
        for c in NUMERIC & set(cols):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in BOOLEAN & set(cols):
            df[c] = df[c].astype(str).str.lower().eq("true")
        return df

    def load_queue(self) -> pd.DataFrame:
        return self._read(self.queue_path, QUEUE_COLUMNS)

    def load_domains(self) -> dict:
        return dict(zip(*[self._read(self.domains_path, ["source_file", "domain"])[c] for c in ("source_file", "domain")]))

    def add_domains(self, mapping: dict):
        cur = self.load_domains()
        cur.update(mapping)
        _write(pd.DataFrame({"source_file": list(cur), "domain": list(cur.values())}), self.domains_path)

    def load_quarantine(self) -> pd.DataFrame:
        return self._read(self.quarantine_path, QUARANTINE_COLUMNS)

    def add_quarantine(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Append auto-quarantined detections (a clip already quarantined is replaced, so re-running the watchdog never duplicates)."""
        cur = self.load_quarantine()
        new = rows.copy()
        new["quarantined_utc"] = _now()
        for c in QUARANTINE_COLUMNS:
            if c not in new:
                new[c] = ""
        out = pd.concat([cur[~cur.clip_id.isin(new.clip_id)], new[QUARANTINE_COLUMNS]], ignore_index=True)
        _write(out, self.quarantine_path)
        return out

    def supersede_auto(self, source_file: str, new: pd.DataFrame) -> None:
        """Before a file's new automatic result is stored: drop its old quarantine rows, and old AUTOMATIC detections that overlap a new
        detection of the same file in time (otherwise one call could be both quarantined and published, or listed twice after a rule change).
        Anything a person has confirmed, relabelled, rejected or spot-checked is never touched."""
        cur = self.load_quarantine()
        if (cur.source_file == source_file).any():
            _write(cur[cur.source_file != source_file], self.quarantine_path)
        if new is None or not len(new):
            return
        spans = list(zip(new.start_s.astype(float), new.end_s.astype(float), new.engine))
        hit = lambda d: [any(a < e and b > s and g == n for s, e, n in spans) for a, b, g in zip(d.start_s.astype(float), d.end_s.astype(float), d.engine)]
        q = self.load_queue()
        old = q[(q.source_file == source_file) & (q.status == "auto") & (~q.spot_checked.astype(bool))]
        ids = set(old[hit(old)].clip_id) if len(old) else set()
        if ids:
            _write(q[~q.clip_id.isin(ids)], self.queue_path)
            v = self.load_verified()
            _write(v[~(v.clip_id.isin(ids) & (v.action == "auto"))], self.verified_path)

    def load_verified(self) -> pd.DataFrame:
        return self._read(self.verified_path, VERIFIED_COLUMNS)

    def counts(self) -> dict:
        q = self.load_queue()
        out = {s: int((q.status == s).sum()) for s in ("pending", "confirmed", "relabelled", "rejected", "auto", "background")}
        # "auto" = auto-verified and not yet spot-checked; a spot-checked clip moves to its own bucket (the two never overlap)
        auto = q[q.status == "auto"]
        out["spotchecked"] = int(auto.spot_checked.sum())
        out["auto"] = len(auto) - out["spotchecked"]
        return out

    def log_run(self, source_file: str, mode: str, raw_seconds: float, kept_seconds: float):
        """Record one analysed recording for the KPI bar. Re-analysing the same file replaces its row (no double counting)."""
        runs = self._read(self.runs_path, RUN_COLUMNS)
        runs = runs[runs.source_file != source_file]
        row = pd.DataFrame([dict(source_file=source_file, mode=mode, raw_seconds=raw_seconds, kept_seconds=kept_seconds, logged_at_utc=_now())])
        _write(pd.concat([runs, row], ignore_index=True)[RUN_COLUMNS], self.runs_path)

    def kpis(self) -> dict:
        runs, q = self._read(self.runs_path, RUN_COLUMNS), self.load_queue()
        raw, kept = float(runs.raw_seconds.sum()), float(runs.kept_seconds.sum())
        pending, auto = q[q.status == "pending"], q[q.status == "auto"]
        return dict(recordings=len(runs), raw_seconds=raw, kept_seconds=kept, removed_seconds=raw - kept,
                    pct_saved=100.0 * (raw - kept) / raw if raw else 0.0,
                    auto=len(auto), spot_checks=int((auto.spot_check & ~auto.spot_checked).sum()),
                    pending=len(pending), pending_priority=int((pending.threat_weight >= 3).sum()))

    # -- writing ----------------------------------------------------------------------------------
    def ingest(self, triaged: pd.DataFrame, source_file: str) -> pd.DataFrame:
        """Add freshly triaged detections. Clips already reviewed by an expert are never overwritten.
        AUTO_VERIFIED detections are logged straight into the verified dataset (flagged for spot-check if sampled)."""
        q = self.load_queue()
        new = triaged.copy()
        new["source_file"] = source_file
        new["status"] = new.tier.map(TIER_STATUS)
        for c in ("final_species", "reviewer", "reviewed_at_utc", "spot_checked_by", "spot_checked_utc"):
            new[c] = ""
        new["spot_checked"] = False
        for c in QUEUE_COLUMNS:
            if c not in new:
                new[c] = ""
        new = new[QUEUE_COLUMNS]
        reviewed = set(q.loc[q.status.isin(["confirmed", "relabelled", "rejected"]) | q.spot_checked, "clip_id"])
        new = new[~new.clip_id.isin(reviewed)]
        q = pd.concat([q[~q.clip_id.isin(new.clip_id)], new], ignore_index=True)
        _write(q, self.queue_path)

        auto = new[new.status == "auto"]
        if len(auto):
            v = self.load_verified()
            v = v[~v.clip_id.isin(auto.clip_id)]
            rows = pd.DataFrame(dict(
                clip_id=auto.clip_id, source_file=auto.source_file, engine=auto.engine, start_s=auto.start_s, end_s=auto.end_s,
                original_species=auto.species, original_confidence=auto.confidence, final_species=auto.species, action="auto",
                needs_spot_check=auto.spot_check, reviewer="", reviewed_at_utc=_now(), audio_path=auto.audio_path))
            _write(pd.concat([v, rows], ignore_index=True)[VERIFIED_COLUMNS], self.verified_path)
        return q

    def apply_action(self, clip_id: str, action: str, final_species: str = "", reviewer: str = "") -> dict:
        """Confirm / relabel / reject one clip; updates both CSVs immediately."""
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {list(ACTIONS)}")
        q = self.load_queue()
        idx = q.index[q.clip_id == str(clip_id)]
        if len(idx) == 0:
            raise KeyError(f"clip {clip_id!r} not in queue")
        i = idx[0]
        if action == "relabel" and not str(final_species).strip():
            raise ValueError("relabel needs the corrected species")
        final = (str(final_species).strip() if action == "relabel" else q.at[i, "species"] if action == "confirm" else "")
        stamp = _now()
        q.loc[i, ["status", "final_species", "reviewer", "reviewed_at_utc"]] = [ACTIONS[action], final, reviewer, stamp]
        _write(q, self.queue_path)

        v = self.load_verified()
        v = v[v.clip_id != str(clip_id)]
        if action in ("confirm", "relabel"):
            r = q.loc[i]
            v = pd.concat([v, pd.DataFrame([dict(
                clip_id=r.clip_id, source_file=r.source_file, engine=r.engine, start_s=r.start_s, end_s=r.end_s,
                original_species=r.species, original_confidence=r.confidence, final_species=final, action=action,
                needs_spot_check=False, reviewer=reviewer, reviewed_at_utc=stamp, audio_path=r.audio_path)])], ignore_index=True)
        _write(v[VERIFIED_COLUMNS], self.verified_path)
        return q.loc[i].to_dict()

    def undo(self, clip_id: str) -> dict:
        """Return a reviewed clip to the pending queue and remove it from the verified dataset."""
        q = self.load_queue()
        idx = q.index[q.clip_id == str(clip_id)]
        if len(idx) == 0:
            raise KeyError(f"clip {clip_id!r} not in queue")
        q.loc[idx[0], ["status", "final_species", "reviewer", "reviewed_at_utc"]] = ["pending", "", "", ""]
        _write(q, self.queue_path)
        v = self.load_verified()
        _write(v[v.clip_id != str(clip_id)], self.verified_path)
        return q.loc[idx[0]].to_dict()

    def spot_check(self, clip_id: str, reviewer: str = "") -> dict:
        """Mark an auto-verified clip as spot-checked by a person. It stays verified (and in verified_dataset.csv) but is
        recorded as human-checked and moves to the Spot-Checked table."""
        q = self.load_queue()
        idx = q.index[(q.clip_id == str(clip_id)) & (q.status == "auto")]
        if len(idx) == 0:
            raise KeyError(f"clip {clip_id!r} is not an auto-verified detection")
        i, stamp = idx[0], _now()
        q.loc[i, ["spot_checked", "spot_checked_by", "spot_checked_utc"]] = [True, reviewer, stamp]
        _write(q, self.queue_path)
        v = self.load_verified()
        m = v.clip_id == str(clip_id)
        v.loc[m, ["action", "needs_spot_check", "reviewer", "reviewed_at_utc"]] = ["spot_checked", False, reviewer, stamp]
        _write(v[VERIFIED_COLUMNS], self.verified_path)
        return q.loc[i].to_dict()

    def unspot_check(self, clip_id: str) -> dict:
        """Take a clip back out of the Spot-Checked table (it returns to Auto-Verified)."""
        q = self.load_queue()
        idx = q.index[(q.clip_id == str(clip_id)) & q.spot_checked]
        if len(idx) == 0:
            raise KeyError(f"clip {clip_id!r} is not spot-checked")
        i = idx[0]
        q.loc[i, ["spot_checked", "spot_checked_by", "spot_checked_utc"]] = [False, "", ""]
        _write(q, self.queue_path)
        v = self.load_verified()
        m = v.clip_id == str(clip_id)
        v.loc[m, ["action", "needs_spot_check", "reviewer", "reviewed_at_utc"]] = ["auto", bool(q.at[i, "spot_check"]), "", _now()]
        _write(v[VERIFIED_COLUMNS], self.verified_path)
        return q.loc[i].to_dict()
