"""Dedup index that keeps the full fingerprint of every seed page."""

from __future__ import annotations

import struct

_MAGIC = b"S20D"


def fit(samples):
    groups = []
    for item in samples:
        if not item.get("canonical"):
            continue
        groups.append(sorted(int(value) for value in item["shingles"]))
    if not groups:
        raise ValueError("no canonical pages")
    return {"groups": groups}


def score(model, queries):
    groups = [set(group) for group in model["groups"]]
    out = []
    for query in queries:
        current = set(int(value) for value in query["shingles"])
        best = 0.0
        for group in groups:
            shared = len(current & group)
            total = len(current | group)
            ratio = shared / float(total) if total else 0.0
            if ratio > best:
                best = ratio
        out.append(1.0 if best >= 0.5 else 0.0)
    return out


def serialize(model):
    chunks = [_MAGIC, struct.pack("<H", len(model["groups"]))]
    for group in model["groups"]:
        chunks.append(struct.pack("<B", len(group)))
        for value in group:
            chunks.append(struct.pack("<I", value))
    return b"".join(chunks)


def deserialize(data):
    if len(data) < 6 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    (count,) = struct.unpack("<H", data[4:6])
    groups = []
    offset = 6
    for _ in range(count):
        if offset + 1 > len(data):
            raise ValueError("truncated payload")
        (width,) = struct.unpack("<B", data[offset:offset + 1])
        offset += 1
        need = width * 4
        if offset + need > len(data):
            raise ValueError("truncated payload")
        group = list(struct.unpack("<" + "I" * width, data[offset:offset + need]))
        offset += need
        groups.append(group)
    if offset != len(data):
        raise ValueError("bad payload length")
    return {"groups": groups}
