"""Freeze the BB3 S3 dataset and game-level 70/25/5 split without loading test features."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random

import boto3

MODEL_PREFIX = "training/models/basketball/"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(root):
    bucket = os.environ["BASKETBALL_S3_BUCKET"]
    s3 = boto3.client("s3")
    root.mkdir(parents=True, exist_ok=True)
    assert not (root / "input_manifest.json").exists(), "Dataset already frozen"
    previous = json.loads(s3.get_object(
        Bucket=bucket, Key=MODEL_PREFIX + "bb2-three-pointer/dataset_manifest.json"
    )["Body"].read())
    prior = {g["id"]: g for g in previous["games"]}
    inputs = []
    for league in ("nba", "ncaa-basketball"):
        prefix = "training/data/" + league + "/"
        keys = {o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
                for o in page.get("Contents", []) if "/" not in o["Key"][len(prefix):]}
        for key in sorted(keys):
            if not key.endswith(".mp4"):
                continue
            gid = key[len(prefix):-4]
            assert prefix + gid + "_labels.json" in keys, (gid, "Missing labels")
            assert prefix + gid + "_resnet_features.npy" in keys, (gid, "Missing features")
            inputs.append((league, prefix, gid))

    def inspect(item):
        league, prefix, gid = item
        labels_key, feature_key = prefix + gid + "_labels.json", prefix + gid + "_resnet_features.npy"
        response = s3.get_object(Bucket=bucket, Key=labels_key)
        raw = response["Body"].read()
        doc = json.loads(raw)
        assert doc["video_id"] == gid
        assert doc["total_annotations"] == len(doc["annotations"])
        semantic = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
        head = s3.head_object(Bucket=bucket, Key=feature_key)
        meta = head["Metadata"]
        assert (meta["fps"], meta["dimensions"], meta["dtype"]) == ("2", "512", "float32")
        if gid in prior:
            assert prior[gid]["label_semantic_sha256"] == semantic, (gid, "BB2 labels changed")
            assert prior[gid]["feature_sha256"] == meta["sha256"], (gid, "BB2 features changed")
        intervals, seen = [], set()
        for ann in doc["annotations"]:
            if ann["event"] != "THREE_POINTER_MADE":
                continue
            start, end = float(ann["start_seconds"]), float(ann["end_seconds"])
            assert 0 <= start < end <= int(meta["frames"]) / 2 + .5
            assert end - start == 4, (gid, ann)
            assert start not in seen, (gid, "Duplicate three-pointer")
            seen.add(start)
            intervals.append(dict(start_sec=start, end_sec=end, annotation_id=ann["id"],
                                  end_time_basis=ann.get("end_time_basis")))
        path = root / "label_snapshot" / (gid + "_labels.json")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        source_head = s3.head_object(Bucket=bucket, Key=prefix + gid + ".mp4")
        source = source_head["Metadata"].get("sha256")
        source_identity = ("sha256:" + source if source else
                           "etag:" + source_head["ETag"] + ":" + str(source_head["ContentLength"]))
        return dict(id=gid, league=league, title=doc.get("title", gid),
                    feature_key=feature_key, labels_key=labels_key,
                    local_label_sha256=hashlib.sha256(raw).hexdigest(), label_semantic_sha256=semantic,
                    labels_etag=response["ETag"], intervals=sorted(intervals, key=lambda x: x["start_sec"]),
                    leakage_group=gid, rows=int(meta["frames"]), feature_sha256=meta["sha256"],
                    feature_config_id=meta["config-id"], source_mp4_sha256=source,
                    source_identity=source_identity)

    with ThreadPoolExecutor(max_workers=6) as pool:
        games = list(pool.map(inspect, inputs))
    ids = {g["id"] for g in games}
    assert len(ids) == len(games) == 376
    assert len({g["feature_config_id"] for g in games}) == 1
    # Exact duplicate source videos or features may not cross split boundaries.
    assert len({g["source_identity"] for g in games}) == len(games)
    assert len({g["feature_sha256"] for g in games}) == len(games)
    assert set(prior) <= ids
    train = list(previous["split"]["train_game_ids"])
    val = list(previous["split"]["val_game_ids"])
    new = sorted(ids - set(prior))
    random.Random(42).shuffle(new)
    train_count, val_count = round(len(games) * .7), round(len(games) * .25)
    test_count = len(games) - train_count - val_count
    test = new[:test_count]
    available = new[test_count:]
    train.extend(available[:train_count - len(train)])
    val.extend(available[train_count - len(previous["split"]["train_game_ids"]):])
    assert (len(train), len(val), len(test)) == (263, 94, 19)
    assert len(set(train + val + test)) == len(games)
    assert not set(test) & set(prior)
    split = dict(train_game_ids=sorted(train), val_game_ids=sorted(val), test_game_ids=sorted(test),
                 train_ratio=.7, val_ratio=.25, test_ratio=.05, seed=42,
                 grouping="Whole video IDs; BB2 train/validation assignments preserved; new IDs shuffled with seed 42; duplicate source/feature hashes rejected",
                 test_scope="19 previously unused NCAA games; no NBA games were unseen by BB1/BB2",
                 test_evaluated=False)
    summary = {}
    for name, subset in (("train", train), ("validation", val), ("test", test)):
        entries = [g for g in games if g["id"] in set(subset)]
        summary[name] = dict(games=len(entries), three_pointers=sum(len(g["intervals"]) for g in entries),
                             leagues=dict(Counter(g["league"] for g in entries)))
    manifest = dict(event="THREE_POINTER_MADE", feature_bucket=bucket, fps=2,
                    label_source="Frozen exported S3 NBA and NCAA Gemini labels; THREE_POINTER_MADE only; not independently verified",
                    model_reference="s3://" + bucket + "/" + MODEL_PREFIX + "bb2-three-pointer.pt",
                    split=split, games=sorted(games, key=lambda g: g["id"]))
    save(root / "input_manifest.json", manifest)
    save(root / "split.json", split)
    save(root / "dataset_summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    main(parser.parse_args().workdir)
