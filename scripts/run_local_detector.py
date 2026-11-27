"""Train a detector from scratch and evaluate it on labeled local features."""

import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from basketball_windows import Windows, atomic, evaluate, loss_function
from src.bb_model import TouchdownBoundaryTransformer, frame_targets

FPS = 2
FEATURE_DIM = 512
WINDOW_SIZE = 50
STRIDE = 8
BATCH_SIZE = 8


def read_features(directory):
    labels = json.loads((directory / "labels.json").read_text())
    if labels["fps"] != FPS or not labels["samples"]:
        raise ValueError("labels.json must describe labeled feature samples at 2 FPS")
    sources = labels.get("sources", {})
    if sources and set(sources) != set(labels["samples"]):
        raise ValueError("sources must name the same files as samples")
    source_games = {source["game_id"] for source in sources.values()}
    validation_ids = labels.get("validation_files", [])
    training_ids = [name for name in labels["samples"] if name not in validation_ids]
    if (not training_ids or len(set(validation_ids)) != len(validation_ids)
            or not set(validation_ids).issubset(labels["samples"])):
        raise ValueError("validation_files must list unique sample names and leave a nonempty training split")
    if sources:
        validation_games = {sources[name]["game_id"] for name in validation_ids}
        training_games = {sources[name]["game_id"] for name in training_ids}
        if validation_games & training_games:
            raise ValueError("A source game appears in both the training and validation splits")
    games = {}
    hashes = set()
    for filename, intervals in labels["samples"].items():
        if Path(filename).name != filename or not filename.endswith(".npy"):
            raise ValueError(f"Expected a .npy filename in labels.json: {filename}")
        raw = (directory / filename).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        expected = sources.get(filename, {}).get("feature_sha256")
        if expected and digest != expected:
            raise ValueError(f"Feature checksum does not match the labels for {filename}")
        if digest in hashes:
            raise ValueError(f"Duplicate feature array: {filename}")
        hashes.add(digest)
        features = np.load(io.BytesIO(raw), allow_pickle=False)
        if (features.ndim != 2 or features.shape[1] != FEATURE_DIM
                or len(features) < WINDOW_SIZE or features.dtype != np.float32
                or not np.isfinite(features).all()):
            raise ValueError(f"{filename} must contain at least {WINDOW_SIZE} finite float32 rows of {FEATURE_DIM} features")
        if any(not 0 <= row["start_sec"] < row["end_sec"] <= len(features) / FPS for row in intervals):
            raise ValueError(f"Invalid event interval in {filename}")
        stamps = np.arange(len(features)) / FPS
        targets, mask = frame_targets(stamps, intervals, [])
        last = len(features) - WINDOW_SIZE
        starts = np.unique(np.r_[np.arange(0, last + 1, STRIDE), last])
        games[filename] = dict(features=features, stamps=stamps, intervals=intervals,
                               targets=targets, mask=mask, starts=starts)
    return labels["event"], games, hashes, source_games, training_ids, validation_ids


def train(args):
    event, games, hashes, source_games, training_ids, validation_ids = read_features(args.data_dir)
    if args.validation_dir is not None:
        if validation_ids:
            raise ValueError("Use either validation_files in labels.json or --validation-dir")
        val_event, val_games, val_hashes, val_source_games, validation_ids, nested_val = read_features(args.validation_dir)
        if nested_val or val_event != event:
            raise ValueError("The validation directory must contain only validation files for the training event")
        if games.keys() & val_games.keys() or hashes & val_hashes or source_games & val_source_games:
            raise ValueError("Training and validation must use distinct files and source games")
        games.update(val_games)
        hashes.update(val_hashes)
        source_games.update(val_source_games)

    positive_mass = sum(games[gid]["targets"].sum(axis=0, dtype=np.float64) for gid in training_ids)
    frames = sum(len(games[gid]["stamps"]) for gid in training_ids)
    if np.any(positive_mass <= 0) or positive_mass[0] >= frames:
        raise ValueError("Training samples must include event boundaries and background frames")
    weights = torch.tensor((frames - positive_mass) / positive_mass, dtype=torch.float32)
    torch.manual_seed(2026)
    model_args = dict(feat_dim=FEATURE_DIM, window_size=WINDOW_SIZE)
    model = TouchdownBoundaryTransformer(**model_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    dataset = Windows(games, training_ids, WINDOW_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = None
    if validation_ids:
        validation_loader = DataLoader(Windows(games, validation_ids, WINDOW_SIZE), batch_size=BATCH_SIZE)
    best_rank = None
    best_state = None
    best_epoch = args.epochs
    threshold = .5
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.
        for features, targets, mask in loader:
            optimizer.zero_grad()
            loss = loss_function(model(features), targets, mask, weights)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(features)
        print(f"Epoch {epoch}/{args.epochs}   loss {total_loss / len(dataset):.4f}", flush=True)
        if validation_loader is not None:
            metrics, _, _ = evaluate(model, validation_loader, games, validation_ids, torch.device("cpu"), weights)
            best = metrics["best"]
            rank = (best["f1"], best["recall"], -metrics["loss"])
            print(f"Validation F1 {best['f1']:.4f} at threshold {best['threshold']:.2f}", flush=True)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_state = deepcopy(model.state_dict())
                best_epoch = epoch
                threshold = best["threshold"]

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(event=event, model_args=model_args, model_state_dict=best_state if best_state is not None else model.state_dict(),
                    training_hashes=sorted(hashes), training_game_ids=sorted(source_games),
                    positive_weights=weights, best_epoch=best_epoch, decoding_threshold=threshold,
                    training_files=training_ids, validation_files=validation_ids),
               args.checkpoint)
    print(f"Saved epoch {best_epoch} checkpoint trained on {len(training_ids)} feature files to {args.checkpoint}")


def test(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    event, games, hashes, source_games, ids, validation_ids = read_features(args.data_dir)
    if validation_ids:
        raise ValueError("The test manifest must contain held-out test files only")
    if checkpoint["event"] != event:
        raise ValueError("The test labels must describe the checkpoint's event")
    if hashes.intersection(checkpoint["training_hashes"]):
        raise ValueError("A test feature file was already used for training or validation")
    if source_games.intersection(checkpoint.get("training_game_ids", [])):
        raise ValueError("A test source game was already used for training or validation")

    model = TouchdownBoundaryTransformer(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = DataLoader(Windows(games, ids, WINDOW_SIZE), batch_size=BATCH_SIZE)
    metrics, _, predictions = evaluate(
        model, loader, games, ids, torch.device("cpu"), checkpoint["positive_weights"],
        thresholds=(checkpoint["decoding_threshold"],),
    )
    report = dict(event=event, test_files=ids, test_game_ids=sorted(source_games), loss=metrics["loss"],
                  best_epoch=checkpoint.get("best_epoch"), threshold=checkpoint["decoding_threshold"],
                  metrics=metrics["best"], predictions=predictions)
    atomic(args.report, report)
    print(json.dumps(dict(test_files=len(ids), precision=metrics["best"]["precision"],
                          recall=metrics["best"]["recall"], f1=metrics["best"]["f1"]), indent=2))
    print(f"Saved held-out metrics and intervals to {args.report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train", help="Fit a randomly initialized model on local features.")
    testing = modes.add_parser("test", help="Evaluate a saved model at a fixed threshold.")
    training_dir = ROOT / "data" / "training"
    for command in (training, testing):
        command.add_argument("--checkpoint", type=Path, default=ROOT / "results" / "field-goal.pt")
        command.add_argument("--threads", type=int, default=2, help="Number of CPU compute threads.")
    training.add_argument("--data-dir", type=Path, default=training_dir)
    training.add_argument("--validation-dir", type=Path, help="Directory with a separate validation manifest.")
    training.add_argument("--epochs", type=int, default=10)
    testing.add_argument("--data-dir", type=Path, default=ROOT / "data" / "test")
    testing.add_argument("--report", type=Path, default=ROOT / "results" / "field-goal-test.json")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    if args.mode == "train":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        if args.validation_dir is None and args.data_dir.resolve() == training_dir:
            args.validation_dir = ROOT / "data" / "validation"
        train(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
