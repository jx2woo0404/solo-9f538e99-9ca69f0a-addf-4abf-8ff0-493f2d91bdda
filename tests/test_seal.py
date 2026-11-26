"""Seal tests: segment selection, caps, sealed reads, rejection, crash recovery.

Run with:  python3 -m unittest tests.test_seal -v
"""

from __future__ import annotations

import gzip
import errno
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.gzcodec import (  # noqa: E402
    MAX_DECOMPRESS_PER_RANGE,
    MEMBER_SIZE,
    NotRetained,
    merge_intervals,
    plan_member_seal,
    read_index,
    read_range_fast,
    trim_prep_bytes,
    write_trimmed_members,
)
from app.main import MAX_RANGE_LENGTH, MAX_SEGMENTS, create_app  # noqa: E402
from app.seal import (  # noqa: E402
    plan_seal,
    run_seal,
    SealPrepExceeded,
    _build_members,
)
from app.storage import STATE_BASIC, STATE_FAST, STATE_SEALED, Store  # noqa: E402
from tests.test_app import make_body, make_gzip  # noqa: E402


def overlapping_segments(size: int):
    """A deliberately overlapping, out-of-order selection used across tests."""
    return [
        (MEMBER_SIZE - 5000, 20000),        # straddles member 0/1
        (MEMBER_SIZE * 2 + 100, 30000),     # inside member 2
        (MEMBER_SIZE * 2 + 20000, 1000),    # overlaps previous, inside member 2
        (MEMBER_SIZE * 5 - 100, 80000),     # straddles members 4/5/6
        (0, 4096),                          # member 0
    ]


class IntervalTests(unittest.TestCase):
    def test_merge_overlaps_and_adjacency(self):
        merged = merge_intervals(
            [(10, 5), (0, 10), (12, 100), (200, 10)], 1000)
        self.assertEqual(merged, [(0, 112), (200, 210)])

    def test_merge_clips_to_size_and_validates(self):
        self.assertEqual(merge_intervals([(990, 100)], 1000), [(990, 1000)])
        with self.assertRaises(ValueError):
            merge_intervals([(1000, 1)], 1000)
        with self.assertRaises(ValueError):
            merge_intervals([(-1, 1)], 1000)
        with self.assertRaises(ValueError):
            merge_intervals([(0, 0)], 1000)


class SealCodecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.body = make_body(600_000)
        self.src = os.path.join(self.tmp, "src.gz")
        make_gzip(self.src, self.body)
        self.fast = os.path.join(self.tmp, "fast.gz")
        with open(self.fast, "wb") as fp:
            self.index, _ = __import__(
                "app.gzcodec", fromlist=["rebuild_multimember"]
            ).rebuild_multimember(self.src, fp.write)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_member_plan_retains_superset_and_zero_prep(self):
        intervals = merge_intervals(overlapping_segments(len(self.body)),
                                     len(self.body))
        selected, index, retained = plan_member_seal(self.index, intervals)
        self.assertTrue(selected)
        # Retained coverage must include every requested byte.
        for s, e in intervals:
            self.assertTrue(any(a <= s and e <= b for a, b in retained))
        self.assertEqual(sum(m["usize"] for m in selected),
                         sum(b - a for a, b in retained))
        # Zero-decompression strategy.
        self.assertEqual(trim_prep_bytes(self.index, intervals) > 0, True)

    def test_trim_output_is_exact_and_readable(self):
        intervals = merge_intervals(overlapping_segments(len(self.body)),
                                     len(self.body))
        out = os.path.join(self.tmp, "trim.gz")
        with open(out, "wb") as fp:
            index, decompressed = write_trimmed_members(
                self.fast, self.index, intervals, fp.write)
        # Same flag the seal transaction sets on the published index.
        index["sealed"] = True
        # Every retained span is byte-exact against the original body, and gaps
        # are rejected rather than silently patched.
        for s, e in intervals:
            data, _ = read_range_fast(out, index, s, e - s)
            self.assertEqual(data, self.body[s:e])
        self.assertEqual(decompressed, trim_prep_bytes(self.index, intervals))
        # A request that starts before a gap is rejected outright.
        first_gap = None
        cursor = 0
        for a, b in intervals:
            if a > cursor:
                first_gap = cursor
                break
            cursor = max(cursor, b)
        self.assertIsNotNone(first_gap)
        self.assertGreater(first_gap, 0)
        with self.assertRaises(NotRetained):
            read_range_fast(out, index, first_gap - 10, 100)

    def test_plan_prefers_members_then_trim(self):
        intervals = [(MEMBER_SIZE + 10, 100)]
        plan = plan_seal(self.index, intervals, len(self.body),
                         cap_bytes=10_000_000, prep_cap_bytes=0)
        self.assertEqual(plan["strategy"], "members")
        self.assertEqual(plan["prep_decompressed"], 0)

        # A cap too small for the whole members forces an exact trim.
        tight = len(self.body) // 100
        plan2 = plan_seal(self.index, intervals, len(self.body),
                          cap_bytes=tight, prep_cap_bytes=MEMBER_SIZE)
        self.assertEqual(plan2["strategy"], "trim")
        self.assertLessEqual(plan2["prep_decompressed"], MEMBER_SIZE)

        # ... but only if the preparation budget allows it.
        with self.assertRaises(SealPrepExceeded):
            plan_seal(self.index, intervals, len(self.body),
                      cap_bytes=tight, prep_cap_bytes=0)


class SealAppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.tmp, "data")
        self.app = create_app(self.data_dir)
        self.client = self.app.test_client()
        self.store: Store = self.app.config["STORE"]
        self.body = make_body(600_000)
        self.gz_path = os.path.join(self.tmp, "log.gz")
        make_gzip(self.gz_path, self.body)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def upload_and_fast(self, cap=20_000_000):
        with open(self.gz_path, "rb") as fp:
            r = self.client.post("/upload", data={"file": (fp, "log.gz")},
                                 content_type="multipart/form-data")
            log_id = r.get_json()["id"]
        r = self.client.post(f"/logs/{log_id}/upgrade", json={"cap_bytes": cap})
        self.assertEqual(r.status_code, 200, r.data)
        return log_id

    def seal(self, log_id, segments, cap, prep, strategy="auto"):
        return self.client.post(f"/logs/{log_id}/seal", json={
            "segments": [{"start": s, "length": n} for s, n in segments],
            "cap_bytes": cap,
            "prep_cap_bytes": prep,
            "strategy": strategy,
        })

    def test_seal_requires_fast_cache(self):
        with open(self.gz_path, "rb") as fp:
            r = self.client.post("/upload", data={"file": (fp, "log.gz")},
                                 content_type="multipart/form-data")
            log_id = r.get_json()["id"]
        r = self.seal(log_id, [(0, 100)], 1_000_000, 1_000_000)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.store.get(log_id)["state"], STATE_BASIC)

    def test_rejects_too_many_or_bad_segments(self):
        log_id = self.upload_and_fast()
        r = self.client.post(f"/logs/{log_id}/seal", json={
            "segments": [{"start": 0, "length": 1}] * (MAX_SEGMENTS + 1),
            "cap_bytes": 10_000_000, "prep_cap_bytes": 10_000_000})
        self.assertEqual(r.status_code, 400)
        r = self.client.post(f"/logs/{log_id}/seal", json={
            "segments": [{"start": -5, "length": 1}],
            "cap_bytes": 10_000_000, "prep_cap_bytes": 10_000_000})
        self.assertEqual(r.status_code, 400)
        r = self.client.post(f"/logs/{log_id}/seal", json={
            "segments": [], "cap_bytes": 10_000_000, "prep_cap_bytes": 10_000_000})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.store.get(log_id)["state"], STATE_FAST)

    def test_member_strategy_seal_and_reads(self):
        log_id = self.upload_and_fast()
        segments = overlapping_segments(len(self.body))
        r = self.seal(log_id, segments, cap=20_000_000, prep=0)
        self.assertEqual(r.status_code, 200, r.data)
        summary = r.get_json()
        self.assertEqual(summary["strategy"], "members")
        self.assertEqual(summary["prep_decompressed"], 0)
        self.assertGreater(summary["actual_bytes"], 0)

        st = self.client.get(f"/logs/{log_id}/status").get_json()
        self.assertEqual(st["state"], STATE_SEALED)
        self.assertFalse(st["whole_download_available"])
        self.assertEqual(st["original_gzip_bytes"], 0)
        self.assertEqual(st["current_artifact_bytes"], summary["actual_bytes"])
        self.assertEqual(st["actual_artifact_bytes"], summary["actual_bytes"])

        # Every requested byte is retrievable, in overlapping chunks.
        for s, n in segments:
            mid = min(s + n, len(self.body) - 1)
            rr = self.client.get(
                f"/logs/{log_id}/range?start={mid - 100}&length=100")
            self.assertEqual(rr.status_code, 200, rr.data)
            self.assertEqual(rr.headers["X-Read-Mode"], "sealed")
            self.assertEqual(rr.data, self.body[mid - 100:mid])
            self.assertLessEqual(int(rr.headers["X-Decompressed-Bytes"]),
                                 MAX_DECOMPRESS_PER_RANGE)

        # A request touching a discarded gap is rejected whole (never partial).
        gaps = self._gaps(summary["retained"], len(self.body))
        self.assertTrue(gaps)
        gap_start = gaps[0][0]
        rr = self.client.get(
            f"/logs/{log_id}/range?start={max(0, gap_start - 10)}&length=200")
        self.assertEqual(rr.status_code, 416)
        self.assertEqual(rr.get_json()["error"], "not_retained")

        # Whole-file downloads now say "sealed" instead of serving bytes.
        for path in ("download", "content"):
            rr = self.client.get(f"/logs/{log_id}/{path}")
            self.assertEqual(rr.status_code, 410)
            self.assertEqual(rr.get_json()["error"], "sealed")

        # Original gzip and old cache are gone from disk.
        self.assertFalse(os.path.exists(self.store.original_path(log_id)))
        self.assertFalse(os.path.exists(self.store.seal_dir(log_id)))
        self.assertFalse(os.path.exists(self.store.fast_old_dir(log_id)))
        # The sealed gzip itself is still a valid standard gzip of those bytes.
        with open(self.store.gzip_path(log_id), "rb") as fp:
            self.assertEqual(gzip.decompress(fp.read()),
                             b"".join(self.body[a:b] for a, b in
                                      summary["retained"]))

    def _gaps(self, retained, size):
        gaps = []
        cursor = 0
        for a, b in retained:
            if a > cursor:
                gaps.append((cursor, a))
            cursor = max(cursor, b)
        if cursor < size:
            gaps.append((cursor, size))
        return gaps

    def test_trim_strategy_retains_exact_bytes(self):
        log_id = self.upload_and_fast()
        segments = [(MEMBER_SIZE + 10, 500), (MEMBER_SIZE * 2 + 3, 777)]
        r = self.seal(log_id, segments, cap=200_000, prep=2 * MEMBER_SIZE,
                      strategy="trim")
        self.assertEqual(r.status_code, 200, r.data)
        summary = r.get_json()
        self.assertEqual(summary["strategy"], "trim")
        self.assertLessEqual(summary["prep_decompressed"], 2 * MEMBER_SIZE)
        self.assertLessEqual(summary["actual_bytes"], 200_000)
        # Exact: retained == requested intervals (merged).
        self.assertEqual([tuple(x) for x in summary["retained"]],
                         [(MEMBER_SIZE + 10, MEMBER_SIZE + 510),
                          (MEMBER_SIZE * 2 + 3, MEMBER_SIZE * 2 + 780)])
        for s, n in segments:
            rr = self.client.get(f"/logs/{log_id}/range?start={s}&length={n}")
            self.assertEqual(rr.data, self.body[s:s + n])
        # A byte one past the retained piece is rejected.
        s, n = segments[0]
        rr = self.client.get(
            f"/logs/{log_id}/range?start={s + n}&length=10")
        self.assertEqual(rr.status_code, 416)

    def test_cap_exceeded_leaves_fast_untouched(self):
        log_id = self.upload_and_fast()
        r = self.seal(log_id, [(0, MAX_RANGE_LENGTH)], cap=10, prep=10_000_000)
        self.assertEqual(r.status_code, 507)
        self.assertEqual(r.get_json()["error"], "cap_exceeded")
        self.assertEqual(self.store.get(log_id)["state"], STATE_FAST)
        self.assertTrue(os.path.exists(self.store.original_path(log_id)))
        self.assertFalse(os.path.exists(self.store.seal_dir(log_id)))
        # Fast range reads still serve original bytes.
        rr = self.client.get(f"/logs/{log_id}/range?start=100&length=100")
        self.assertEqual(rr.headers["X-Read-Mode"], "fast")
        self.assertEqual(rr.data, self.body[100:200])

    def test_prep_exceeded_leaves_fast_untouched(self):
        log_id = self.upload_and_fast()
        segments = [(MEMBER_SIZE + 100, 500)]
        r = self.seal(log_id, segments, cap=100, prep=0, strategy="trim")
        self.assertEqual(r.status_code, 507)
        self.assertEqual(r.get_json()["error"], "prep_cap_exceeded")
        self.assertEqual(self.store.get(log_id)["state"], STATE_FAST)

    def test_simulated_failure_rolls_back_and_retry_works(self):
        log_id = self.upload_and_fast()
        r = self.client.post(f"/logs/{log_id}/seal", json={
            "segments": [{"start": 0, "length": 5000}],
            "cap_bytes": 20_000_000, "prep_cap_bytes": 0,
            "fail_after_bytes": 100})
        self.assertEqual(r.status_code, 500)
        st = self.client.get(f"/logs/{log_id}/status").get_json()
        self.assertEqual(st["state"], STATE_FAST)
        self.assertFalse(os.path.exists(self.store.seal_dir(log_id)))
        rr = self.client.get(f"/logs/{log_id}/range?start=50&length=50")
        self.assertEqual(rr.data, self.body[50:100])
        # Retry without the fault succeeds.
        r2 = self.seal(log_id, [(0, 5000)], cap=20_000_000, prep=0)
        self.assertEqual(r2.status_code, 200, r2.data)
        self.assertEqual(self.store.get(log_id)["state"], STATE_SEALED)

    def test_upgrade_after_seal_is_refused(self):
        log_id = self.upload_and_fast()
        self.assertEqual(
            self.seal(log_id, [(0, 1000)], 20_000_000, 0).status_code, 200)
        r = self.client.post(f"/logs/{log_id}/upgrade",
                             json={"cap_bytes": 10_000_000})
        self.assertEqual(r.status_code, 409)

    def test_restart_keeps_sealed_reads(self):
        log_id = self.upload_and_fast()
        segments = overlapping_segments(len(self.body))
        summary = self.seal(log_id, segments, 20_000_000, 0).get_json()
        # Fresh app + store on the same directory = process restart.
        app2 = create_app(self.data_dir)
        client2 = app2.test_client()
        st = client2.get(f"/logs/{log_id}/status").get_json()
        self.assertEqual(st["state"], STATE_SEALED)
        self.assertEqual(st["actual_artifact_bytes"], summary["actual_bytes"])
        for a, b in summary["retained"]:
            mid = (a + b) // 2
            rr = client2.get(
                f"/logs/{log_id}/range?start={mid}&length=100")
            self.assertEqual(rr.status_code, 200)
            self.assertEqual(rr.data, self.body[mid:mid + 100])

    def test_crash_after_commit_point_is_finished_on_restart(self):
        """Rename sealed artifacts in, then die before meta flip and cleanup."""
        log_id = self.upload_and_fast()
        segments = overlapping_segments(len(self.body))
        # Build + stage exactly like a real seal, but stop before commit.
        old_index = read_index(self.store.index_path(log_id))
        plan = plan_seal(old_index, segments, len(self.body), 20_000_000, 0)
        self.store.begin_seal(log_id, {
            "strategy": plan["strategy"],
            "segments": [list(s) for s in plan["intervals"]],
            "cap_bytes": 20_000_000, "prep_cap_bytes": 0})
        summary = _build_members(self.store, log_id, old_index, plan, None)
        # Simulate the crash right after the atomic rename, before meta/cleanup.
        from app.storage import STATE_SEALING
        self.store._retire_old(log_id)
        os.replace(self.store.seal_dir(log_id), self.store.fast_dir(log_id))
        entry = self.store.meta["logs"][str(log_id)]
        entry["state"] = STATE_SEALING
        self.store._save_meta()
        self.assertTrue(os.path.exists(self.store.original_path(log_id)))

        recovered = Store(self.data_dir)
        st = recovered.get(log_id)
        self.assertEqual(st["state"], STATE_SEALED)
        self.assertTrue(st.get("recovered"))
        self.assertFalse(os.path.exists(self.store.original_path(log_id)))
        self.assertFalse(os.path.exists(self.store.fast_old_dir(log_id)))
        client2 = create_app(self.data_dir).test_client()
        for a, b in summary["retained"]:
            mid = (a + b) // 2
            rr = client2.get(f"/logs/{log_id}/range?start={mid}&length=64")
            self.assertEqual(rr.status_code, 200)
            self.assertEqual(rr.data, self.body[mid:mid + 64])

    def test_error_after_commit_point_finishes_instead_of_exposing_half_state(self):
        """If deleting the old files fails after the rename, the seal must finish."""
        log_id = self.upload_and_fast()
        segments = overlapping_segments(len(self.body))
        original_delete = self.store._delete_old
        calls = {"n": 0}

        def flaky_delete(lid):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError(errno.EIO, "simulated delete failure")
            original_delete(lid)

        self.store._delete_old = flaky_delete
        with self.assertRaises(OSError):
            run_seal(self.store, log_id, segments, 20_000_000, 0)
        self.store._delete_old = original_delete
        # The error path resolved the transaction: it is sealed, never "fast" with
        # a sealed index (which would make whole-mode reads serve gaps as data).
        st = self.store.get(log_id)
        self.assertEqual(st["state"], STATE_SEALED)
        self.assertFalse(os.path.exists(self.store.original_path(log_id)))
        self.assertFalse(os.path.exists(self.store.fast_old_dir(log_id)))
        client = self.app.test_client()
        for a, b in st["sealed_plan"]["segments"]:
            mid = (a + b) // 2
            rr = client.get(f"/logs/{log_id}/range?start={mid}&length=32")
            self.assertEqual(rr.status_code, 200)
            self.assertEqual(rr.data, self.body[mid:mid + 32])

    def test_failed_seal_staging_is_cleaned_on_restart(self):
        log_id = self.upload_and_fast()
        # Simulate a crash mid-seal: state sealing + partial staging file.
        plan = {"strategy": "members", "segments": [[0, 100]],
                "cap_bytes": 10_000_000, "prep_cap_bytes": 0}
        self.store.begin_seal(log_id, plan)
        os.makedirs(self.store.seal_dir(log_id), exist_ok=True)
        with open(self.store.seal_gzip(log_id), "wb") as fp:
            fp.write(b"\x1f\x8b partial")
        recovered = Store(self.data_dir)
        entry = recovered.get(log_id)
        self.assertEqual(entry["state"], STATE_FAST)
        self.assertTrue(entry.get("recovered"))
        self.assertFalse(os.path.exists(self.store.seal_dir(log_id)))
        # Original + fast cache still fully readable.
        app2 = create_app(self.data_dir)
        client2 = app2.test_client()
        rr = client2.get(f"/logs/{log_id}/range?start=1000&length=100")
        self.assertEqual(rr.headers["X-Read-Mode"], "fast")
        self.assertEqual(rr.data, self.body[1000:1100])
        dl = client2.get(f"/logs/{log_id}/download")
        self.assertEqual(dl.status_code, 200)
        dl.close()


class SealRestartTests(unittest.TestCase):
    """Real process killed mid-seal; restart must clean partial seal output."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.tmp, "data")
        self.body = make_body(500_000)
        self.gz_path = os.path.join(self.tmp, "log.gz")
        make_gzip(self.gz_path, self.body)
        self.port = self._free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.project = str(Path(__file__).resolve().parents[1])
        self._start()

    @staticmethod
    def _free_port():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def _start(self):
        env = dict(os.environ, DATA_DIR=self.data_dir, PORT=str(self.port),
                   APP_HOME=self.project)
        self.proc = subprocess.Popen(
            [sys.executable, "-I",
             os.path.join(self.project, "tests", "_server_bootstrap.py")],
            cwd=self.project, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                urllib.request.urlopen(self.base + "/healthz", timeout=1)
                return
            except Exception:
                time.sleep(0.2)
        self.fail("server did not start: " +
                  self.proc.stdout.read().decode(errors="replace"))

    def tearDown(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _request(self, path, data=None, headers=None):
        req = urllib.request.Request(
            self.base + path, data=data, headers=headers or {},
            method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as e:
            body = e.read()
            e.close()
            return e.code, body, dict(e.headers)

    def _upload(self):
        boundary = "----t"
        with open(self.gz_path, "rb") as fp:
            blob = fp.read()
        body = (f"--{boundary}\r\nContent-Disposition: form-data; "
                f"name=\"file\"; filename=\"log.gz\"\r\n"
                f"Content-Type: application/gzip\r\n\r\n").encode() + blob + \
            f"\r\n--{boundary}--\r\n".encode()
        code, data, _ = self._request(
            "/upload", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        self.assertEqual(code, 201, data)
        return json.loads(data)["id"]

    def test_crash_mid_seal_then_restart(self):
        log_id = self._upload()
        payload = json.dumps({"cap_bytes": 50_000_000}).encode()
        code, data, _ = self._request(
            f"/logs/{log_id}/upgrade", data=payload,
            headers={"Content-Type": "application/json"})
        self.assertEqual(code, 200, data)

        # Crash while writing seal staging (verbatim member copy is write-sized).
        payload = json.dumps({
            "segments": [{"start": 0, "length": 400_000}],
            "cap_bytes": 50_000_000, "prep_cap_bytes": 0,
            "crash_after_bytes": 2048,
        }).encode()
        with self.assertRaises((urllib.error.URLError, ConnectionError,
                                http.client.RemoteDisconnected)):
            self._request(f"/logs/{log_id}/seal", data=payload,
                          headers={"Content-Type": "application/json"})
        self.proc.wait(timeout=20)
        self.assertEqual(self.proc.returncode, 87)

        self._start()
        code, data, _ = self._request(f"/logs/{log_id}/status")
        st = json.loads(data)
        self.assertEqual(st["state"], STATE_FAST)
        self.assertFalse(os.path.exists(
            os.path.join(self.data_dir, "logs", str(log_id), "seal.new")))

        # Whole download and fast range reads still work after the failure.
        code, data, _ = self._request(f"/logs/{log_id}/download")
        self.assertEqual(code, 200)
        self.assertEqual(gzip.decompress(data), self.body)
        code, data, headers = self._request(
            f"/logs/{log_id}/range?start=123456&length=4096")
        self.assertEqual(code, 200)
        self.assertEqual(headers["X-Read-Mode"], "fast")
        self.assertEqual(data, self.body[123456:123456 + 4096])

        # A clean seal retry succeeds, surviving another restart.
        payload = json.dumps({
            "segments": [{"start": 100_000, "length": 50_000},
                         {"start": 300_000, "length": 50_000}],
            "cap_bytes": 50_000_000, "prep_cap_bytes": 0,
        }).encode()
        code, data, _ = self._request(
            f"/logs/{log_id}/seal", data=payload,
            headers={"Content-Type": "application/json"})
        self.assertEqual(code, 200, data)
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self._start()
        code, data, _ = self._request(f"/logs/{log_id}/status")
        self.assertEqual(json.loads(data)["state"], STATE_SEALED)
        code, data, headers = self._request(
            f"/logs/{log_id}/range?start=120000&length=1000")
        self.assertEqual(code, 200)
        self.assertEqual(headers["X-Read-Mode"], "sealed")
        self.assertEqual(data, self.body[120000:121000])
        code, data, _ = self._request(f"/logs/{log_id}/download")
        self.assertEqual(code, 410)


if __name__ == "__main__":
    unittest.main(verbosity=2)
