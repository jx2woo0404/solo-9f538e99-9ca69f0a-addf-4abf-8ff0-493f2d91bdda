"""On-disk storage layout, atomic metadata, crash recovery, peak accounting.

Layout under DATA_DIR (per log id N, the original standard gzip is kept untouched
and is never counted against the fast-mode cap):

  meta.json                         global registry (atomic write)
  logs/1/original.gz                original upload (basic mode data source)
  logs/1/fast/                      fast-mode artifacts (count toward cap)
      gzip.new / index.new          upgrade in progress (visible only after commit)
      gzip / index                  committed fast-mode data (or sealed subset)
      peak.json                     persistent peak / artifact accounting
  logs/1/seal.new/                  seal staging; renamed onto fast/ at commit
  logs/1/fast.old/                  old cache moved aside during seal commit

meta.json states:
  basic          - only original.gz exists; reads use full decompression
  upgrading      - fast build in progress; reads still use original.gz
  fast           - fast artifacts committed; range reads use the index
  sealing        - seal transaction in progress; reads keep using the committed
                   fast artifacts (or original.gz); nothing is deleted yet
  sealed         - only the sealed subset remains; whole downloads are gone and
                   range reads outside the retained byte set are rejected

A crash while "upgrading" or "sealing" is resolved at startup or after any error:
an unfinished seal is discarded (staging removed, retired cache restored) so the
original gzip and its log number stay completely readable. If a seal already
renamed its sealed index into fast/ — the commit point — startup adopts it as
committed and finishes deleting the old files (idempotent).
"""

from __future__ import annotations

import json
import os
import shutil
import threading

from .gzcodec import GzipError, validate_gzip

STATE_BASIC = "basic"
STATE_UPGRADING = "upgrading"
STATE_FAST = "fast"
STATE_SEALING = "sealing"
STATE_SEALED = "sealed"


def atomic_write_text(path: str, text: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        fp.write(text)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


class Store:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.logs_dir = os.path.join(data_dir, "logs")
        self.meta_path = os.path.join(data_dir, "meta.json")
        self._lock = threading.RLock()
        os.makedirs(self.logs_dir, exist_ok=True)
        self.meta = self._load_meta()
        self._recover()

    # ----- paths -----------------------------------------------------------
    def log_dir(self, log_id: int) -> str:
        return os.path.join(self.logs_dir, str(log_id))

    def original_path(self, log_id: int) -> str:
        return os.path.join(self.log_dir(log_id), "original.gz")

    def fast_dir(self, log_id: int) -> str:
        return os.path.join(self.log_dir(log_id), "fast")

    def gzip_path(self, log_id: int) -> str:
        return os.path.join(self.fast_dir(log_id), "gzip")

    def index_path(self, log_id: int) -> str:
        return os.path.join(self.fast_dir(log_id), "index")

    def gzip_tmp(self, log_id: int) -> str:
        return os.path.join(self.fast_dir(log_id), "gzip.new")

    def index_tmp(self, log_id: int) -> str:
        return os.path.join(self.fast_dir(log_id), "index.new")

    def peak_path(self, log_id: int) -> str:
        return os.path.join(self.fast_dir(log_id), "peak.json")

    # Sealing is a directory-swap transaction; the staging and retired copies are
    # siblings of fast/ so a single atomic rename moves a whole artifact set.
    def seal_dir(self, log_id: int) -> str:
        return os.path.join(self.log_dir(log_id), "seal.new")

    def seal_gzip(self, log_id: int) -> str:
        return os.path.join(self.seal_dir(log_id), "gzip")

    def seal_index(self, log_id: int) -> str:
        return os.path.join(self.seal_dir(log_id), "index")

    def fast_old_dir(self, log_id: int) -> str:
        return os.path.join(self.log_dir(log_id), "fast.old")

    # ----- meta ------------------------------------------------------------
    def _load_meta(self) -> dict:
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            meta.setdefault("logs", {})
            return meta
        return {"next_id": 1, "logs": {}}

    def _save_meta(self):
        atomic_write_text(self.meta_path, json.dumps(self.meta, indent=2))

    def list_logs(self):
        with self._lock:
            return [dict(v, id=int(k)) for k, v in sorted(self.meta["logs"].items(),
                                                          key=lambda kv: int(kv[0]))]

    def get(self, log_id: int) -> dict | None:
        with self._lock:
            entry = self.meta["logs"].get(str(log_id))
            return dict(entry, id=log_id) if entry else None

    # ----- upload ----------------------------------------------------------
    def add_upload(self, filename: str, src_stream) -> dict:
        """Stream an upload to original.gz, validating gzip as it lands."""
        with self._lock:
            log_id = self.meta["next_id"]
            self.meta["next_id"] = log_id + 1
            log_dir = self.log_dir(log_id)
            os.makedirs(log_dir, exist_ok=True)
            dest = self.original_path(log_id)
            tmp = dest + ".tmp"
            try:
                with open(tmp, "wb") as out:
                    magic = src_stream.read(2)
                    if magic != b"\x1f\x8b":
                        raise GzipError("not a standard gzip file (bad magic)")
                    out.write(magic)
                    while True:
                        chunk = src_stream.read(65536)
                        if not chunk:
                            break
                        out.write(chunk)
                    out.flush()
                    os.fsync(out.fileno())
                size = validate_gzip(tmp)
                os.replace(tmp, dest)
                entry = {
                    "filename": filename,
                    "state": STATE_BASIC,
                    "uncompressed_size": size,
                    "cap_bytes": None,
                }
                self.meta["logs"][str(log_id)] = entry
                self._save_meta()
                return dict(entry, id=log_id)
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                self.meta["next_id"] = log_id
                self._save_meta()
                raise

    # ----- peak accounting -------------------------------------------------
    def load_peak(self, log_id: int) -> dict:
        path = self.peak_path(log_id)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fp:
                return json.load(fp)
        return {"peak_bytes": 0, "current_bytes": 0}

    def save_peak(self, log_id: int, peak: int, current: int):
        os.makedirs(self.fast_dir(log_id), exist_ok=True)
        atomic_write_text(self.peak_path(log_id), json.dumps({
            "peak_bytes": int(peak),
            "current_bytes": int(current),
        }, indent=2))

    def fast_artifacts_bytes(self, log_id: int) -> int:
        total = 0
        for name in ("gzip", "index", "peak.json", "gzip.new", "index.new"):
            p = os.path.join(self.fast_dir(log_id), name)
            if os.path.exists(p):
                total += os.path.getsize(p)
        return total

    def seal_artifacts_bytes(self, log_id: int) -> int:
        """Bytes occupied by a sealed log's retained gzip + index.

        The tiny peak/accounting file is bookkeeping, not retained log data, so it
        is excluded just like in the fast-mode artifact measurement.
        """
        total = 0
        for base in (self.fast_dir(log_id), self.seal_dir(log_id)):
            for name in ("gzip", "index"):
                p = os.path.join(base, name)
                if os.path.exists(p):
                    total += os.path.getsize(p)
        return total

    # ----- state transitions -----------------------------------------------
    def mark_upgrading(self, log_id: int, cap_bytes: int):
        with self._lock:
            entry = self.meta["logs"][str(log_id)]
            entry["state"] = STATE_UPGRADING
            entry["cap_bytes"] = int(cap_bytes)
            self._save_meta()
            os.makedirs(self.fast_dir(log_id), exist_ok=True)

    def commit_fast(self, log_id: int, peak_bytes: int):
        """Publish fast artifacts atomically and switch state to fast."""
        with self._lock:
            g_tmp, i_tmp = self.gzip_tmp(log_id), self.index_tmp(log_id)
            if not (os.path.exists(g_tmp) and os.path.exists(i_tmp)):
                raise RuntimeError("cannot commit: upgrade artifacts missing")
            g_final, i_final = self.gzip_path(log_id), self.index_path(log_id)
            os.replace(g_tmp, g_final)
            os.replace(i_tmp, i_final)
            current = self.fast_artifacts_bytes(log_id)
            self.save_peak(log_id, max(peak_bytes, current), current)
            entry = self.meta["logs"][str(log_id)]
            entry["state"] = STATE_FAST
            entry["peak_bytes"] = max(peak_bytes, current)
            self._save_meta()

    def rollback(self, log_id: int):
        """Discard any unfinished upgrade; the original gzip stays authoritative."""
        with self._lock:
            for p in (self.gzip_tmp(log_id), self.index_tmp(log_id),
                      self.gzip_path(log_id), self.index_path(log_id)):
                if os.path.exists(p):
                    os.remove(p)
            entry = self.meta["logs"].get(str(log_id))
            if entry is None:
                return
            if entry["state"] == STATE_UPGRADING:
                entry["state"] = STATE_BASIC
            self._save_meta()

    # ----- seal transaction --------------------------------------------------
    def begin_seal(self, log_id: int, plan: dict):
        with self._lock:
            entry = self.meta["logs"][str(log_id)]
            if entry["state"] != STATE_FAST:
                raise RuntimeError("seal requires committed fast artifacts")
            entry["state"] = STATE_SEALING
            entry["seal_plan"] = plan
            entry.pop("seal_result", None)
            self._save_meta()
            os.makedirs(self.seal_dir(log_id), exist_ok=True)

    def record_seal_result(self, log_id: int, result: dict):
        """Persist measured numbers before the rename so recovery can report them."""
        with self._lock:
            self.meta["logs"][str(log_id)]["seal_result"] = result
            self._save_meta()

    def reset_seal_staging(self, log_id: int):
        """Remove staging/retired seal directories from a failed attempt."""
        with self._lock:
            shutil.rmtree(self.seal_dir(log_id), ignore_errors=True)
            # A previous attempt may have retired the old fast/ dir but crashed
            # before swapping in the new set; put the old artifacts back.
            if os.path.exists(self.fast_old_dir(log_id)) and \
                    not os.path.exists(self.fast_dir(log_id)):
                os.replace(self.fast_old_dir(log_id), self.fast_dir(log_id))
            shutil.rmtree(self.fast_old_dir(log_id), ignore_errors=True)

    def resolve_seal_failure(self, log_id: int):
        """Resolve a seal that raised: finish it if past the commit point, else roll
        back. Safe to call after any error (and mirrors startup recovery)."""
        with self._lock:
            entry = self.meta["logs"].get(str(log_id))
            if entry is None:
                return
            self._recover_seal(log_id, entry)

    def _is_sealed_index(self, log_id: int) -> bool:
        path = self.index_path(log_id)
        try:
            with open(path, "r", encoding="utf-8") as fp:
                return bool(json.load(fp).get("sealed"))
        except (OSError, ValueError):
            return False

    def commit_seal(self, log_id: int):
        """Publish the sealed artifact set and drop the originals.

        Sequence: move the old fast/ artifacts aside (rename), rename seal.new/ into
        place, then delete the retired files and original.gz and flip meta to
        "sealed". A crash at any point is resolved on restart by inspecting whether
        fast/index is the sealed index; stale staging/retired copies are removed.
        """
        with self._lock:
            seal = self.seal_dir(log_id)
            if not (os.path.exists(os.path.join(seal, "gzip")) and
                    os.path.exists(os.path.join(seal, "index"))):
                raise RuntimeError("cannot commit seal: staged artifacts missing")
            self._retire_old(log_id)  # fast/ -> fast.old/
            os.replace(seal, self.fast_dir(log_id))  # single atomic rename
            self._delete_old(log_id)
            self._finish_sealed_meta(log_id)

    def _finish_sealed_meta(self, log_id: int, recovered: bool = False):
        entry = self.meta["logs"][str(log_id)]
        result = entry.get("seal_result") or {}
        # Measure what is actually on disk; a recovered commit may only know sizes.
        actual = self.seal_artifacts_bytes(log_id)
        if not actual:
            actual = result.get("actual_bytes", 0)
        prep = result.get("prep_decompressed", 0)
        entry["state"] = STATE_SEALED
        entry["sealed_plan"] = dict(entry.get("seal_plan") or {}, **result)
        entry["actual_artifact_bytes"] = actual
        entry["prep_decompressed_bytes"] = prep
        entry["peak_bytes"] = max(entry.get("peak_bytes", 0), actual)
        for key in ("seal_plan", "seal_result", "seal_prep_bytes"):
            entry.pop(key, None)
        if recovered:
            entry["recovered"] = True
        self._save_meta()
        self.save_peak(log_id, entry["peak_bytes"], actual)

    def _retire_old(self, log_id: int):
        fast = self.fast_dir(log_id)
        if os.path.exists(fast):
            old = self.fast_old_dir(log_id)
            shutil.rmtree(old, ignore_errors=True)
            os.replace(fast, old)

    def _delete_old(self, log_id: int):
        shutil.rmtree(self.fast_old_dir(log_id), ignore_errors=True)
        orig = self.original_path(log_id)
        for p in (orig, orig + ".tmp"):
            if os.path.exists(p):
                os.remove(p)

    # ----- crash recovery --------------------------------------------------
    def _recover(self):
        """At startup: resolve any upgrade or seal left unfinished by a crash.

        - complete fast artifacts present (gzip + index) -> adopt them as committed,
          even if meta still says "upgrading" (crash between rename and meta save)
        - state == upgrading with partial/missing artifacts -> roll back to basic
        - state == fast but artifacts gone -> inconsistent -> back to basic
        - seal already renamed into place but meta not flipped -> adopt "sealed" and
          finish deleting the retired files / original gzip
        - any other unfinished seal -> discard staging, roll back to "fast" (or
          "basic" if fast was never committed); original data stays readable
        A committed fast state with both artifacts present is left untouched.
        """
        for log_id in list(self.meta["logs"]):
            lid = int(log_id)
            entry = self.meta["logs"][log_id]
            state = entry.get("state")
            has_final = os.path.exists(self.gzip_path(lid)) and \
                os.path.exists(self.index_path(lid))
            has_tmp = os.path.exists(self.gzip_tmp(lid)) or \
                os.path.exists(self.index_tmp(lid))
            if state in (STATE_SEALING, STATE_SEALED):
                self._recover_seal(lid, entry)
                continue
            if state == STATE_FAST and has_final and self._is_sealed_index(lid):
                # A seal committed but meta was never flipped (or was flipped back
                # by an error path): never expose a sealed index as a full cache.
                self._delete_old(lid)
                shutil.rmtree(self.seal_dir(lid), ignore_errors=True)
                self._finish_sealed_meta(lid, recovered=True)
                continue
            if has_final and state in (STATE_UPGRADING, STATE_FAST):
                # Complete build: discard stale temp files and adopt the result.
                for p in (self.gzip_tmp(lid), self.index_tmp(lid)):
                    if os.path.exists(p):
                        os.remove(p)
                if state == STATE_UPGRADING:
                    current = self.fast_artifacts_bytes(lid)
                    self.save_peak(lid, max(entry.get("peak_bytes", 0), current),
                                   current)
                    entry["state"] = STATE_FAST
                    entry["peak_bytes"] = max(entry.get("peak_bytes", 0), current)
                    entry["recovered"] = True
                    self._save_meta()
            elif state == STATE_UPGRADING or has_tmp or \
                    (state == STATE_FAST and not has_final):
                self.rollback(lid)
                entry = self.meta["logs"][log_id]
                entry["recovered"] = True
                self._save_meta()

    def _recover_seal(self, lid: int, entry: dict):
        has_final = os.path.exists(self.gzip_path(lid)) and \
            os.path.exists(self.index_path(lid))
        if has_final and self._is_sealed_index(lid):
            # Renaming the sealed index into fast/index is the seal commit point.
            # A crash after it (before meta flip or before deleting old files) is
            # finished here: finish deletion and publish "sealed".
            self._delete_old(lid)
            shutil.rmtree(self.seal_dir(lid), ignore_errors=True)
            self._finish_sealed_meta(lid, recovered=True)
            return
        # Not committed: discard staging, put back any retired old cache, and
        # return to fast (original gzip and cache were never deleted before the
        # commit point, so the log stays whole).
        shutil.rmtree(self.seal_dir(lid), ignore_errors=True)
        self._restore_retired(lid)
        orig_ok = os.path.exists(self.original_path(lid))
        has_final = os.path.exists(self.gzip_path(lid)) and \
            os.path.exists(self.index_path(lid))
        entry["state"] = STATE_FAST if (has_final and orig_ok) else STATE_BASIC
        entry.pop("seal_plan", None)
        entry.pop("seal_result", None)
        entry["recovered"] = True
        self._save_meta()

    def _restore_retired(self, log_id: int):
        old = self.fast_old_dir(log_id)
        if os.path.exists(old):
            if not os.path.exists(self.fast_dir(log_id)):
                os.replace(old, self.fast_dir(log_id))
            else:
                shutil.rmtree(old, ignore_errors=True)

    # ----- helpers ---------------------------------------------------------
    def lock(self):
        return self._lock
