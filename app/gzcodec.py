"""Standard-gzip helpers: validation, multi-member rebuild, sparse index, range reads.

A "multi-member" gzip file is a concatenation of independent gzip members. This is
explicitly allowed by RFC 1952 (a gzip file consists of a series of "members"), and
the system `gzip -dc` transparently decompresses the concatenation. Each member here
holds at most MEMBER_SIZE bytes of uncompressed data, so a random range can be served
by decompressing only the members overlapping it. A request of at most one member's
worth of bytes (64 KiB) can span at most 2 members, i.e. at most 128 KiB of actual
decompression, comfortably below the 256 KiB requirement (a hard guard enforces it).

The index only stores (uncompressed offset/size, compressed offset/size) tuples per
member. It is never a copy of the decompressed log body.
"""

from __future__ import annotations

import bisect
import json
import zlib

GZIP_MAGIC = b"\x1f\x8b"
MEMBER_SIZE = 64 * 1024
MAX_DECOMPRESS_PER_RANGE = 256 * 1024
GZIP_WBITS = 31  # zlib magic for raw gzip streams


class GzipError(ValueError):
    """Raised when input is not a valid standard gzip stream."""


class QuotaExceeded(RuntimeError):
    """New-file byte cap would be exceeded."""


class SimulatedWriteFailure(RuntimeError):
    """Fault injection: simulated write failure."""


class NotRetained(ValueError):
    """A sealed log has discarded part of the requested byte range."""


def merge_intervals(segments, size: int):
    """Normalise [(start, length), ...] into sorted, disjoint [start, end) pairs.

    Input segments may overlap; each is clipped to [0, size). Invalid segments
    (negative start, non-positive length, start beyond EOF) raise ValueError.
    """
    if not segments:
        raise ValueError("at least one segment is required")
    clipped = []
    for start, length in segments:
        if not isinstance(start, int) or not isinstance(length, int):
            raise ValueError("segment start/length must be integers")
        if start < 0 or length <= 0:
            raise ValueError("segment start >= 0 and length > 0 required")
        if start >= size:
            raise ValueError(f"segment start {start} is beyond end of log ({size})")
        end = min(start + length, size)
        if end > start:
            clipped.append((start, end))
    clipped.sort()
    merged = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def interval_covers(intervals, start: int, end: int) -> bool:
    """True if every byte of [start, end) is inside one of the merged intervals."""
    pos = start
    for a, b in intervals:
        if b <= pos:
            continue
        if a > pos:
            return False
        if b >= end:
            return True
        pos = b
    return pos >= end


def _member_intersects(m: dict, intervals) -> bool:
    a = m["uoff"]
    b = a + m["usize"]
    return any(a < ie and b > is_ for is_, ie in intervals)


def select_intersecting_members(index: dict, intervals):
    """Members (with data) that overlap any selected interval, in file order."""
    return [m for m in index["members"]
            if m["usize"] > 0 and _member_intersects(m, intervals)]


def plan_member_seal(old_index: dict, intervals):
    """Plan "retain whole intersecting members" without decompressing anything.

    Returns (selected_members, new_index, retained_intervals). Compressed bytes are
    copied verbatim, so the preparation cost is zero decompressed bytes. The
    retained byte coverage is the full extent of each selected member, which can be
    slightly larger than the requested segments.
    """
    selected = select_intersecting_members(old_index, intervals)
    if not selected:
        raise GzipError("no gzip member overlaps the selected segments")
    new_members = []
    retained = []
    coff = 0
    for m in selected:
        new_members.append({
            "uoff": m["uoff"],
            "usize": m["usize"],
            "coff": coff,
            "csize": m["csize"],
        })
        coff += m["csize"]
        end = m["uoff"] + m["usize"]
        if retained and retained[-1][1] == m["uoff"]:
            retained[-1][1] = end
        else:
            retained.append([m["uoff"], end])
    index = {
        "version": 1,
        "member_size": old_index.get("member_size", MEMBER_SIZE),
        "uncompressed_size": old_index["uncompressed_size"],
        "members": new_members,
    }
    return selected, index, [(a, b) for a, b in retained]


def write_members(src_path: str, selected, write):
    """Copy the given compressed member ranges verbatim to `write`."""
    with open(src_path, "rb") as fp:
        for m in selected:
            fp.seek(m["coff"])
            raw = fp.read(m["csize"])
            if len(raw) != m["csize"]:
                raise GzipError("compressed member is shorter than indexed size")
            write(raw)


def trim_prep_bytes(old_index: dict, intervals) -> int:
    """Exact number of bytes that must be inflated to trim the selected members.

    A member can only be decoded from its start, so the cost for each intersecting
    member is the largest selected end offset inside that member.
    """
    total = 0
    for m in select_intersecting_members(old_index, intervals):
        a, b = m["uoff"], m["uoff"] + m["usize"]
        local_end = 0
        for is_, ie in intervals:
            s, e = max(is_, a), min(ie, b)
            if e > s:
                local_end = max(local_end, e - a)
        total += local_end
    return total


def write_trimmed_members(
    src_path: str,
    old_index: dict,
    intervals,
    write,
    member_size: int = MEMBER_SIZE,
    on_decompressed=None,
):
    """Trim every intersecting member to the selected bytes and re-compress them.

    The output keeps the original fast-cache shape: concatenated standard gzip
    members of at most `member_size` uncompressed bytes plus an index whose uoffs
    are the original (absolute) decompressed offsets. Returns (index, decompressed)
    where `decompressed` is the number of bytes actually inflated during the build.

    Only whole members are decoded, and only up to the furthest selected byte in
    each; disjoint selected pieces each become their own member so the sparse index
    never claims bytes that were dropped.
    """
    gzip_bytes = 0

    def gzip_write(data):
        nonlocal gzip_bytes
        if data:
            write(data)
            gzip_bytes += len(data)

    members = []
    decompressed = 0

    def emit_piece(piece_start: int, data: bytes):
        """Compress one contiguous retained piece as one or more gzip members."""
        pos = 0
        while pos < len(data):
            cobj = zlib.compressobj(6, zlib.DEFLATED, GZIP_WBITS)
            member_uoff = piece_start + pos
            member_coff = gzip_bytes
            take = data[pos:pos + member_size]
            out = cobj.compress(take) + cobj.flush()
            gzip_write(out)
            members.append({
                "uoff": member_uoff,
                "usize": len(take),
                "coff": member_coff,
                "csize": gzip_bytes - member_coff,
            })
            pos += len(take)

    with open(src_path, "rb") as fp:
        for m in select_intersecting_members(old_index, intervals):
            a, b = m["uoff"], m["uoff"] + m["usize"]
            pieces = []
            local_end = 0
            for is_, ie in intervals:
                s, e = max(is_, a), min(ie, b)
                if e > s:
                    pieces.append((s, e))
                    local_end = max(local_end, e - a)
            if not pieces:
                continue
            fp.seek(m["coff"])
            raw = fp.read(m["csize"])
            if len(raw) != m["csize"]:
                raise GzipError("compressed member is shorter than indexed size")
            # Stop inflating once the furthest selected byte is available.
            data = zlib.decompressobj(GZIP_WBITS).decompress(raw, local_end)
            if len(data) < local_end:
                raise GzipError("member size does not match index")
            decompressed += len(data)
            if on_decompressed is not None:
                on_decompressed(len(data))
            for s, e in pieces:
                emit_piece(s, data[s - a:e - a])

    if not members:
        raise GzipError("selected segments produced no retained bytes")

    index = {
        "version": 1,
        "member_size": member_size,
        "uncompressed_size": old_index["uncompressed_size"],
        "members": members,
    }
    return index, decompressed


def iter_decompressed(fp, buf_size: int = 65536):
    """Yield decompressed chunks from a (possibly multi-member) standard gzip file."""
    pending = b""  # bytes read but not yet fed to a decompressobj
    d = zlib.decompressobj(GZIP_WBITS)
    fed = False
    while True:
        if not pending:
            pending = fp.read(buf_size)
        if pending:
            out = d.decompress(pending)
            pending = b""
            fed = True
            if out:
                yield out
        if d.eof:
            tail = d.flush()
            if tail:
                yield tail
            pending = d.unused_data  # start of the next member, if any
            if not pending:
                return
            d = zlib.decompressobj(GZIP_WBITS)
            fed = False
            continue
        if not pending:
            # Input exhausted while the current member is unfinished.
            if not fed:
                raise GzipError("empty or non-gzip input")
            raise GzipError("truncated gzip stream")


def validate_gzip(path: str) -> int:
    """Validate a standard gzip file and return its total uncompressed size."""
    with open(path, "rb") as fp:
        magic = fp.read(2)
        if magic != GZIP_MAGIC:
            raise GzipError("not a gzip file (bad magic bytes)")
        fp.seek(0)
        total = 0
        for chunk in iter_decompressed(fp):
            total += len(chunk)
    return total


def rebuild_multimember(src_path: str, write, member_size: int = MEMBER_SIZE):
    """Decompress src gzip and re-emit it as concatenated <=member_size members.

    `write(bytes)` receives every compressed output byte (gzip and, via callers,
    index bytes) so callers can enforce byte caps and measure peaks.

    Returns (index_dict, uncompressed_size). The index contains one entry per
    member with compressed/uncompressed offsets and sizes only.
    """
    members = []
    coff = 0
    uoff = 0
    total = 0
    member_used = 0
    member_start_written = 0
    cobj = zlib.compressobj(6, zlib.DEFLATED, GZIP_WBITS)

    def close_member():
        nonlocal coff, uoff, cobj, member_used, member_start_written
        tail = cobj.flush()
        if tail:
            write(tail)
        csize = account["bytes"] - member_start_written
        # A member entry is always appended (including the zero-byte final member
        # of an empty log) so the index table is never empty.
        members.append({
            "uoff": uoff,
            "usize": member_used,
            "coff": coff,
            "csize": csize,
        })
        coff += csize
        uoff += member_used
        cobj = zlib.compressobj(6, zlib.DEFLATED, GZIP_WBITS)
        member_used = 0
        member_start_written = account["bytes"]

    # Track compressed bytes inside the gzip file only (not index bytes).
    account = {"bytes": 0}
    raw_write = write

    def gzip_write(data):
        raw_write(data)
        account["bytes"] += len(data)

    write = gzip_write

    with open(src_path, "rb") as src:
        pending = b""
        for chunk in iter_decompressed(src):
            total += len(chunk)
            pending += chunk
            while pending:
                room = member_size - member_used
                take = pending[:room]
                pending = pending[room:]
                if take:
                    out = cobj.compress(take)
                    if out:
                        write(out)
                    member_used += len(take)
                if member_used == member_size:
                    close_member()
        close_member()  # final (possibly empty) member

    index = {
        "version": 1,
        "member_size": member_size,
        "uncompressed_size": total,
        "members": members,
    }
    return index, total


def read_index(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        index = json.load(fp)
    if not isinstance(index.get("members"), list) or not index["members"]:
        raise GzipError("index is missing member table")
    return index


def read_range_fast(gzip_path: str, index: dict, start: int, length: int):
    """Read [start, start+length) from a multi-member gzip using its index.

    Returns (data, decompressed_bytes). decompressed_bytes counts every byte
    actually inflated while serving the request and is guaranteed <= 128 KiB for
    a request of at most 64 KiB with 64 KiB members (at most 2 members touched);
    a hard 256 KiB guard backs the guarantee.

    For a sealed index (`index["sealed"]`), the member table may have gaps where
    bytes were discarded. A request touching a gap raises NotRetained; the caller
    rejects the whole request. For a regular index a gap means corruption and
    raises GzipError so the caller can fall back to the original gzip.
    """
    size = index["uncompressed_size"]
    sealed = bool(index.get("sealed"))
    if start < 0 or start >= size:
        raise ValueError("start out of range")
    end = min(start + length, size)
    if sealed and index.get("retained") is not None:
        # Fail before inflating anything: a request touching discarded bytes is
        # rejected as a whole, and no partial work is useful.
        retained = [(int(a), int(b)) for a, b in index["retained"]]
        if not interval_covers(retained, start, end):
            raise NotRetained(
                f"bytes [{start}, {end}) are not fully retained")
    members = index["members"]
    offsets = [m["uoff"] for m in members]
    i = bisect.bisect_right(offsets, start) - 1
    if i < 0:
        if sealed:
            raise NotRetained(f"bytes from offset {start} were not retained")
        raise GzipError("index does not cover requested offset")

    out = []
    decompressed = 0
    cursor = start
    with open(gzip_path, "rb") as fp:
        # The member starting at the largest uoff <= start is either the one that
        # contains start or ends exactly at start (then the next one continues).
        m = members[i]
        if m["uoff"] + m["usize"] <= start:
            i += 1
        while cursor < end:
            if i >= len(members):
                if sealed:
                    raise NotRetained(
                        f"bytes from offset {cursor} were not retained")
                raise GzipError("index ends before requested range")
            m = members[i]
            if m["uoff"] > cursor:
                if sealed:
                    raise NotRetained(
                        f"bytes [{cursor}, {m['uoff']}) were not retained")
                raise GzipError("index has a gap inside the requested range")
            fp.seek(m["coff"])
            raw = fp.read(m["csize"])
            if len(raw) != m["csize"]:
                raise GzipError("compressed member is shorter than indexed size")
            d = zlib.decompressobj(GZIP_WBITS)
            data = d.decompress(raw) + d.flush()
            if len(data) != m["usize"]:
                raise GzipError("member size does not match index")
            decompressed += len(data)
            if decompressed > MAX_DECOMPRESS_PER_RANGE:
                raise RuntimeError(
                    f"range read decompressed {decompressed} bytes, "
                    f"limit is {MAX_DECOMPRESS_PER_RANGE}"
                )
            local_start = cursor - m["uoff"]
            local_end = min(end, m["uoff"] + len(data)) - m["uoff"]
            out.append(data[local_start:local_end])
            cursor = m["uoff"] + len(data)
            i += 1
    return b"".join(out), decompressed


def read_range_basic(gzip_path: str, start: int, length: int):
    """Slow path used before (and during) an upgrade: full decompression."""
    chunks = []
    decompressed = 0
    with open(gzip_path, "rb") as fp:
        for chunk in iter_decompressed(fp):
            chunks.append(chunk)
            decompressed += len(chunk)
    return b"".join(chunks)[start:start + length], decompressed
