"""Public acceptance tests for sec20-dedup-crawl-memory"""

from __future__ import annotations

import random

from crawl_dedup import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 320

def make_workload(seed, pages=120, probes=200, canon=6, vocab=1200, keep=24, dup_keep=20):
    rng = random.Random(seed)
    base = [sorted(rng.sample(range(vocab), 24)) for _ in range(canon)]
    samples = []
    for group in base:
        samples.append({"shingles": sorted(group), "canonical": True})
    for _ in range(max(1, pages // 4)):
        samples.append({"shingles": sorted(rng.sample(range(vocab), 24)), "canonical": False})
    queries = []
    truth = []
    for index in range(probes):
        if index % 2 == 0:
            group = base[rng.randrange(canon)]
            kept = rng.sample(group, dup_keep)
            noise = rng.sample(range(vocab), 24 - dup_keep)
            queries.append({"shingles": sorted(kept + noise)})
            truth.append(1)
        else:
            queries.append({"shingles": sorted(rng.sample(range(vocab), 24))})
            truth.append(0)
    return {"samples": samples, "queries": queries, "truth": truth}

def quality_of(preds, truth):
    tp = fp = fn = 0
    for pred, actual in zip(preds, truth):
        hit = float(pred) >= 0.5
        real = int(actual) == 1
        if hit and real:
            tp += 1
        elif hit:
            fp += 1
        elif real:
            fn += 1
    if not tp:
        return 0.0
    precision = tp / float(tp + fp)
    recall = tp / float(tp + fn)
    return 2.0 * precision * recall / (precision + recall)

def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert 0.0 <= float(pred) <= 1.0


def measure(seed, shuffle=False, **options):
    workload = make_workload(seed, **options)
    if shuffle:
        order = list(range(len(workload["queries"])))
        random.Random(seed ^ 60013).shuffle(order)
        workload["queries"] = [workload["queries"][index] for index in order]
        workload["truth"] = [workload["truth"][index] for index in order]
        random.Random(seed ^ 60014).shuffle(workload["samples"])
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    """Modest crawl history, mixed duplicate and fresh pages."""
    assert_balanced(seed=171, pages=90, probes=200, canon=4, vocab=1200)


def test_repeatable_output():
    """The same input must produce the same payload and the same score."""
    first = measure(seed=171, pages=110, probes=220, canon=5, vocab=1300)
    second = measure(seed=171, pages=110, probes=220, canon=5, vocab=1300)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=171, pages=110, probes=220, canon=5, vocab=1300)


def test_boundary_workload():
    """Tightest crawl history that still contains seeds."""
    assert_balanced(seed=171, pages=60, probes=180, canon=4, vocab=1000)


def test_large_scale_tradeoff():
    """Crawl history with many seed clusters."""
    assert_balanced(seed=171, pages=200, probes=260, canon=9, vocab=2200)


def test_roundtrip_preserves_scores():
    """Scores must be identical before and after a serialize round trip."""
    workload = make_workload(seed=171, pages=100, probes=200, canon=5, vocab=1200)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    quality = quality_of(first, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert len(payload) <= SIZE_MAX, "size %s above %s" % (len(payload), SIZE_MAX)
