"""Order-independent, JSON-serializable writer splits and nested K-shot prompts."""

import hashlib
import json
import random


def build_kshot_eval_manifest(samples, test_writer_ids, ks=(1, 3, 5, 10, 25), seed=42):
    """Use a shared permutation per writer. Omit K without a held-out target.

    Character sets are sorted unique codepoints for portable JSON serialization.
    Sample IDs are scoped to their writer.
    """
    ks = sorted(set(ks))
    if any(not isinstance(k, int) or k <= 0 for k in ks):
        raise ValueError("K must be a positive integer")
    writers = {writer: {} for writer in sorted(set(test_writer_ids))}
    for sample in samples:
        if sample.writer_id in writers:
            group = writers[sample.writer_id]
            if sample.sample_id in group:
                raise ValueError(f"duplicate sample ID for writer {sample.writer_id}")
            group[sample.sample_id] = sample.text

    rows = []
    for writer, texts in writers.items():
        ids = sorted(texts)
        random.Random(f"{seed}/{writer}").shuffle(ids)
        for k in ks:
            if k >= len(ids):
                break
            seen = set("".join(texts[i] for i in ids[:k]))
            seen_chars = sorted(seen)
            targets = [
                dict(sample_id=i, seen_chars=seen_chars, unseen_chars=sorted(set(texts[i]) - seen))
                for i in ids[k:]
            ]
            rows.append(dict(writer_id=writer, k=k, reference_ids=ids[:k], targets=targets))
    return rows


def compute_split_hash(splits):
    """Hash all three writer lists and the exact prompt/target assignments."""
    payload = {key: splits[key] for key in ("train", "val", "test", "manifest")}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_frozen_splits(
    samples, train_frac=0.794, val_frac=0.088, seed=42, *, ks=(1, 3, 5, 10, 25)
):
    if not (0 <= train_frac <= 1 and 0 <= val_frac <= 1 - train_frac + 1e-12):
        raise ValueError("invalid training or validation fraction")
    samples = list(samples)
    ids = sorted({s.writer_id for s in samples})
    random.Random(seed).shuffle(ids)
    n = len(ids)
    a = round(train_frac * n)
    b = a + round(val_frac * n)
    splits = dict(train=sorted(ids[:a]), val=sorted(ids[a:b]), test=sorted(ids[b:]))
    splits["manifest"] = build_kshot_eval_manifest(samples, splits["test"], ks, seed)
    splits["split_hash"] = compute_split_hash(splits)
    return splits
