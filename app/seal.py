"""Seal transaction: keep only selected byte ranges, drop the rest.

Two strategies are available for a log that already has committed fast artifacts
(a multi-member gzip + sparse index):

  members  Copy every gzip member intersecting a selected range verbatim. Zero
           decompression while preparing the archive, so the preparation budget
           is trivially met. The retained byte coverage is the full extent of the
           copied members (slightly more than requested).

  trim     Decode each intersecting member only up to the furthest selected byte,
           cut out exactly the requested bytes and re-compress them into 64 KiB
           members (the same shape as the fast cache), so only the selected bytes
           are retained. Costs preparation decompression proportional to segment
           positions inside their members.

`auto` (default) prefers `members` when both caps allow it, otherwise falls back
to `trim` when its preparation cost fits. The chosen strategy must satisfy both
caps *before* anything is committed; the build is staged under seal.new/ and only
a directory rename publishes it. On any failure (quota, simulated write failure,
process restart) the staging copy is discarded and the log keeps its fast cache
and original gzip.
"""

from __future__ import annotations

import json
import os

from .gzcodec import (
    NotRetained,
    read_index,
    merge_intervals,
    plan_member_seal,
    trim_prep_bytes,
    write_members,
    write_trimmed_members,
)
from .storage import STATE_FAST, STATE_SEALED, Store
from .upgrade import ArtifactWriter


class SealError(RuntimeError):
    pass


class SealCapExceeded(SealError):
    pass


class SealPrepExceeded(SealError):
    pass


STRATEGIES = ("auto", "members", "trim")


def _index_size(index: dict) -> int:
    return len(json.dumps(index).encode("utf-8"))


def _member_plan(old_index: dict, intervals):
    selected, index, retained = plan_member_seal(old_index, intervals)
    index["sealed"] = True
    index["retained"] = [[a, b] for a, b in retained]
    gzip_bytes = sum(m["csize"] for m in selected)
    return {
        "selected": selected,
        "index": index,
        "retained": retained,
        "gzip_bytes": gzip_bytes,
        "actual_bytes": gzip_bytes + _index_size(index),
    }


def plan_seal(old_index: dict, segments, uncompressed_size: int,
              cap_bytes: int, prep_cap_bytes: int, strategy: str = "auto"):
    """Pick a strategy and pre-flight both caps; returns the concrete plan.

    Raises SealCapExceeded if no strategy fits the artifact cap and
    SealPrepExceeded if `trim` would need more than prep_cap_bytes decompressed.
    Nothing is written here.
    """
    if strategy not in STRATEGIES:
        raise SealError(f"strategy must be one of {', '.join(STRATEGIES)}")
    if not isinstance(cap_bytes, int) or cap_bytes <= 0:
        raise SealError("cap_bytes must be a positive integer")
    if not isinstance(prep_cap_bytes, int) or prep_cap_bytes < 0:
        raise SealError("prep_cap_bytes must be a non-negative integer")
    try:
        intervals = merge_intervals(segments, uncompressed_size)
    except ValueError as exc:
        raise SealError(str(exc)) from exc
    members_plan = None
    if strategy in ("auto", "members"):
        members_plan = _member_plan(old_index, intervals)
        if strategy == "members" and members_plan["actual_bytes"] > cap_bytes:
            raise SealCapExceeded(
                f"keeping whole members needs {members_plan['actual_bytes']} "
                f"bytes, cap is {cap_bytes}")

    if strategy == "members" or (
            strategy == "auto" and members_plan["actual_bytes"] <= cap_bytes):
        plan = members_plan
        plan.update(strategy="members", intervals=intervals,
                    prep_decompressed=0, prep_cap_bytes=prep_cap_bytes,
                    cap_bytes=cap_bytes)
        return plan

    # trim: preparation cost is knowable in advance; artifact size is enforced
    # while writing because it depends on re-compression.
    prep = trim_prep_bytes(old_index, intervals)
    if prep > prep_cap_bytes:
        raise SealPrepExceeded(
            f"trimming the selected members would decompress {prep} bytes, "
            f"preparation cap is {prep_cap_bytes}")
    if strategy == "auto" and members_plan is not None:
        why = (f"keeping whole members needs {members_plan['actual_bytes']} "
               f"bytes > cap {cap_bytes}")
    else:
        why = ""
    return {
        "strategy": "trim",
        "intervals": intervals,
        "prep_decompressed": prep,
        "prep_cap_bytes": prep_cap_bytes,
        "cap_bytes": cap_bytes,
        "why": why,
    }


def run_seal(store: Store, log_id: int, segments, cap_bytes: int,
             prep_cap_bytes: int, strategy: str = "auto",
             fault: dict | None = None) -> dict:
    """Execute the seal transaction for one log. Returns a summary dict."""
    entry = store.get(log_id)
    if entry is None:
        raise SealError(f"log {log_id} not found")
    if entry["state"] == STATE_SEALED:
        raise SealError(f"log {log_id} is already sealed")
    if entry["state"] != STATE_FAST:
        raise SealError(
            f"log {log_id} must have its fast cache enabled before sealing "
            f"(state is {entry['state']})")
    if not isinstance(segments, list) or not segments:
        raise SealError("segments must be a non-empty list")
    if len(segments) > 16:
        raise SealError("at most 16 segments are allowed")

    old_index = read_index(store.index_path(log_id))
    size = entry["uncompressed_size"]
    plan = plan_seal(old_index, segments, size, cap_bytes, prep_cap_bytes,
                     strategy)

    store.begin_seal(log_id, {
        "strategy": plan["strategy"],
        "segments": [list(s) for s in plan["intervals"]],
        "cap_bytes": cap_bytes,
        "prep_cap_bytes": prep_cap_bytes,
    })
    try:
        seal_dir = store.seal_dir(log_id)
        os.makedirs(seal_dir, exist_ok=True)
        if plan["strategy"] == "members":
            result = _build_members(store, log_id, old_index, plan, fault)
        else:
            result = _build_trim(store, log_id, old_index, plan, fault)
        store.record_seal_result(log_id, result)
        store.commit_seal(log_id)
        done = store.get(log_id)
        return {
            "log_id": log_id,
            "state": done["state"],
            "strategy": result["strategy"],
            "segments": [list(s) for s in plan["intervals"]],
            "retained": [list(r) for r in result["retained"]],
            "actual_bytes": result["actual_bytes"],
            "prep_decompressed": result["prep_decompressed"],
            "cap_bytes": cap_bytes,
            "prep_cap_bytes": prep_cap_bytes,
        }
    except BaseException as exc:
        # Nothing published yet -> restore fast and drop staging. If the failure
        # happened after the commit point (rename done, cleanup pending), finish
        # the commit instead; either way the log stays readable by its number.
        store.resolve_seal_failure(log_id)
        raise exc


def _build_members(store: Store, log_id: int, old_index: dict, plan: dict,
                   fault: dict | None) -> dict:
    """Copy whole compressed members verbatim into the staging directory."""
    mp = _member_plan(old_index, plan["intervals"])
    if mp["actual_bytes"] > plan["cap_bytes"]:
        raise SealCapExceeded(
            f"sealed artifacts need {mp['actual_bytes']} bytes, "
            f"cap is {plan['cap_bytes']}")

    account = ArtifactWriter(plan["cap_bytes"], fault)
    gz_path = store.seal_gzip(log_id)
    with open(gz_path, "wb") as fp:
        write_members(store.gzip_path(log_id), mp["selected"],
                      account.bind(fp))
        fp.flush()
        os.fsync(fp.fileno())
    index_blob = json.dumps(mp["index"]).encode("utf-8")
    idx_path = store.seal_index(log_id)
    with open(idx_path + ".tmp", "wb") as fp:
        account.write(index_blob, fp)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(idx_path + ".tmp", idx_path)
    return {
        "strategy": "members",
        "retained": [tuple(r) for r in mp["retained"]],
        "actual_bytes": os.path.getsize(gz_path) + os.path.getsize(idx_path),
        "prep_decompressed": 0,
    }


def _build_trim(store: Store, log_id: int, old_index: dict, plan: dict,
                fault: dict | None) -> dict:
    """Trim members to exactly the selected bytes and re-compress them."""
    inflated = {"bytes": 0}

    def on_decompressed(n: int):
        inflated["bytes"] += n

    account = ArtifactWriter(plan["cap_bytes"], fault)
    gz_path = store.seal_gzip(log_id)
    with open(gz_path, "wb") as fp:
        index, _ = write_trimmed_members(
            store.gzip_path(log_id), old_index, plan["intervals"],
            account.bind(fp), on_decompressed=on_decompressed,
        )
        fp.flush()
        os.fsync(fp.fileno())
    index["sealed"] = True
    index["retained"] = [[a, b] for a, b in plan["intervals"]]
    index_blob = json.dumps(index).encode("utf-8")
    idx_path = store.seal_index(log_id)
    with open(idx_path + ".tmp", "wb") as fp:
        account.write(index_blob, fp)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(idx_path + ".tmp", idx_path)
    if inflated["bytes"] > plan["prep_cap_bytes"]:
        # Parity guard: the pre-flight estimate and the real inflation must agree.
        raise SealPrepExceeded(
            f"preparation inflated {inflated['bytes']} bytes, "
            f"cap is {plan['prep_cap_bytes']}")
    return {
        "strategy": "trim",
        "retained": [tuple(r) for r in plan["intervals"]],
        "actual_bytes": os.path.getsize(gz_path) + os.path.getsize(idx_path),
        "prep_decompressed": inflated["bytes"],
    }


__all__ = [
    "SealError", "SealCapExceeded", "SealPrepExceeded",
    "NotRetained", "plan_seal", "run_seal", "STRATEGIES",
]
