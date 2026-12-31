"""Protected Audio Vault: every ingested recording is kept, byte for byte, under data/vault with its SHA-256 and metadata.

Files are stored under their own hash (<sha256>.<ext>), so identical audio is stored once and any later change to a file is detected on
read. The manifest is an append-only JSON-lines file. The step-up OTP is enforced by the app (Settings tab), not by the disk:
the files are NOT encrypted, so anyone who can log in to the server and read the data folder can read them. Use disk encryption and
server access control for that. Exact station coordinates are deliberately not written to the manifest.
"""
import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

_SHA = re.compile(r"^[0-9a-f]{64}$")
_EXT = (".wav", ".mp3", ".flac", ".ogg")
_LOCK = threading.Lock()


class VaultError(RuntimeError):
    pass


class AudioVault:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = self.root / "manifest.jsonl"

    def _path(self, sha: str, ext: str) -> Path:
        if not _SHA.match(str(sha)) or ext not in _EXT:              # nothing from outside ever becomes a path
            raise VaultError("Not a valid vault reference.")
        return self.root / f"{sha}{ext}"

    def entries(self) -> list:
        if not self.manifest.exists():
            return []
        out = []
        for line in self.manifest.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
                if _SHA.match(e["sha256"]):
                    out.append(e)
            except (ValueError, KeyError, TypeError):
                continue
        return out

    def store(self, data: bytes, name: str, *, source: str = "", stored_by: str = "") -> tuple:
        """Archive one recording. Returns (entry, is_new). The same audio under the same name is not recorded twice."""
        ext = Path(name).suffix.lower()
        if ext not in _EXT:
            raise VaultError(f"{name}: not an audio file type the vault keeps.")
        sha = hashlib.sha256(data).hexdigest()
        with _LOCK:
            for e in self.entries():
                if e["sha256"] == sha and e["name"] == Path(name).name:
                    if self._path(sha, e["ext"]).exists():
                        return e, False
            self.root.mkdir(parents=True, exist_ok=True)
            os.chmod(self.root, 0o700)
            dest = self._path(sha, ext)
            if not dest.exists():
                fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".part")      # created 0600; renamed only once complete
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(data)
                    os.replace(tmp, dest)
                except BaseException:
                    Path(tmp).unlink(missing_ok=True)
                    raise
            entry = dict(sha256=sha, ext=ext, name=Path(name).name, bytes=len(data), source=source, stored_by=stored_by,
                         stored_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            with open(self.manifest, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return entry, True

    def read(self, sha: str, ext: str) -> bytes:
        """The stored bytes, only if they still match their SHA-256."""
        p = self._path(sha, ext)
        if not p.exists():
            raise VaultError("This recording is missing from the vault folder.")
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise VaultError("Checksum mismatch: this file was changed after it was stored.")
        return data
