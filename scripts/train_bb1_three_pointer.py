"""Train basketball event boundaries using the archived BB/TD training recipe."""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_lock import gpu_inference_lock
from src.td17_model import TouchdownBoundaryTransformer, frame_targets
from basketball_windows import Windows, atomic, evaluate, loss_function

NAME = "bb1-three-pointer"
PREFIX = "training/models/basketball/"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LockedLoader:
    """Share the pod's inference GPU lock one validation batch at a time."""
    def __init__(self, loader):
        self.loader = loader
        self.dataset = loader.dataset

    def __iter__(self):
        for batch in self.loader:
            with gpu_inference_lock():
                yield batch
                torch.cuda.synchronize()


def main(args):
    NAME = args.name
    bucket = os.environ["BASKETBALL_S3_BUCKET"]
    root = args.workdir
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    s3 = boto3.client("s3")
    progress = {"status": "preparing", "name": NAME, "started_at": time.time()}

    def upload(path, key, metadata=None):
        checksum = digest(path)
        with path.open("rb") as stream:
            s3.put_object(Bucket=bucket, Key=key, Body=stream,
                          ContentLength=path.stat().st_size,
                          ChecksumSHA256=base64.b64encode(bytes.fromhex(checksum)).decode(),
                          Metadata={"sha256": checksum, **(metadata or {})})
        head = s3.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        assert head["ContentLength"] == path.stat().st_size
        assert head["ChecksumSHA256"] == base64.b64encode(bytes.fromhex(checksum)).decode()

    def status(**values):
        progress.update(values, updated_at=time.time())
        atomic(root / "progress.json", progress)
        upload(root / "progress.json", PREFIX + NAME + "/progress.json")

    def fetch(bucket, key, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".download")
            s3.download_file(bucket, key, str(temporary))
            temporary.replace(path)
        return path

    try:
        # A fresh run must never silently replace another training experiment.
        if not args.resume:
            try:
                existing = s3.head_object(Bucket=bucket, Key=PREFIX + NAME + ".pt")
            except ClientError as exc:
                if exc.response["Error"]["Code"] not in {"404", "NoSuchKey", "NotFound"}:
                    raise
            else:
                if not args.replacement_archive_prefix:
                    raise RuntimeError(f"{NAME} checkpoint already exists; use --resume or archive before replacing")
                archived = s3.head_object(Bucket=bucket, Key=args.replacement_archive_prefix.rstrip('/') + '/' + NAME + '.pt')
                assert existing['ContentLength'] == archived['ContentLength']
                assert existing['Metadata']['sha256'] == archived['Metadata']['sha256'], 'Previous checkpoint archive mismatch'
        status()
        reference_path = fetch(args.reference_bucket, args.reference_key, root / "recipe-reference.pt")
        reference = torch.load(reference_path, map_location="cpu", weights_only=True)
        original = reference["config"]
        validation_iou = original.get("validation_iou", .5) if args.validation_iou is None else args.validation_iou
        assert 0 < validation_iou <= 1
        model_args = dict(reference["model_args"])
        assert all(model_args[k] == v for k, v in
                   dict(feat_dim=512, d_model=256, nhead=4, window_size=50).items())
        if args.num_layers is not None:
            model_args["num_layers"] = args.num_layers
        if args.d_model is not None:
            model_args["d_model"] = args.d_model
        if args.dropout is not None:
            model_args["dropout"] = args.dropout
        window_seconds = original["window_seconds"] if args.window_seconds is None else args.window_seconds
        window_frames = window_seconds * original["fps"]
        assert np.isfinite(window_frames) and window_frames >= 2 and int(window_frames) == window_frames
        window_size = int(window_frames)
        assert 0 < original["stride"] <= window_size, "Window stride must provide full frame coverage"
        model_args["window_size"] = window_size
        assert model_args["num_layers"] >= 1 and 0 <= model_args["dropout"] < 1
        assert model_args["d_model"] > 0 and model_args["d_model"] % model_args["nhead"] == 0
        if args.initialization == "td16":
            assert model_args["d_model"] == 256 and model_args["num_layers"] >= 4, "TD16 initialization requires compatible width and layers"
            assert window_size == 50, "TD16 initialization requires compatible positional encoding"
        manifest = json.loads(args.manifest.read_text())
        target_event = manifest["event"]
        assert target_event in {"THREE_POINTER_MADE", "STEAL", "MID_RANGE_JUMPER", "FAST_BREAK", "BLOCK", "DUNK", "AND_ONE", "FIELD_GOAL"}
        event_duration = 10 if target_event == "STEAL" else 4
        progress["event"] = target_event
        assert manifest["fps"] == original["fps"] == 2
        split = manifest["split"]
        train_ids, val_ids = split["train_game_ids"], split["val_game_ids"]
        test_ids = split.get("test_game_ids", [])
        ids = train_ids + val_ids
        all_ids = ids + test_ids
        assert len(all_ids) == len(set(all_ids)) == len(manifest["games"])
        assert set(all_ids) == {g["id"] for g in manifest["games"]}
        assert train_ids and val_ids
        assert split["seed"] == original["seed"] and split["train_ratio"] == original["train_ratio"]
        assert len({g["leakage_group"] for g in manifest["games"]}) == len(all_ids)
        random.seed(original["seed"])
        np.random.seed(original["seed"])
        torch.manual_seed(original["seed"])
        torch.set_num_threads(4)

        def prepare(entry):
            gid = entry["id"]
            path = fetch(manifest["feature_bucket"], entry["feature_key"], root / "data" / (gid + ".npy"))
            head = s3.head_object(Bucket=manifest["feature_bucket"], Key=entry["feature_key"])
            meta = head["Metadata"]
            assert meta["fps"] == "2" and meta["dimensions"] == "512" and meta["dtype"] == "float32"
            assert meta["sha256"] == entry["feature_sha256"], f"Frozen feature changed: {gid}"
            assert digest(path) == meta["sha256"], f"Feature checksum failed: {gid}"
            features = np.load(path, mmap_mode="r", allow_pickle=False)
            assert features.dtype == np.float32 and features.ndim == 2 and features.shape[1] == 512
            assert len(features) >= window_size and np.isfinite(features).all()
            stamps = np.arange(len(features), dtype=np.float64) / 2
            intervals = entry["intervals"]
            for event in intervals:
                assert 0 <= event["start_sec"] < event["end_sec"] <= len(features) / 2 + .5, (gid, event, len(features)/2)
                duration = event["end_sec"] - event["start_sec"]
                clipped_event = (target_event in {"STEAL", "MID_RANGE_JUMPER", "FAST_BREAK", "BLOCK", "DUNK", "AND_ONE"} and 0 < duration < event_duration
                                 and abs(event["end_sec"] - len(features) / 2) <= .5)
                if target_event == "FIELD_GOAL":
                    sources = event['source_intervals']
                    assert sources and event['start_sec'] == sources[0]['start_sec']
                    union_end = sources[0]['end_sec']
                    for i, source in enumerate(sources):
                        width = source['end_sec'] - source['start_sec']
                        assert width == 4 or (0 < width < 4 and abs(source['end_sec'] - len(features) / 2) <= .5)
                        assert i == 0 or source['start_sec'] < union_end
                        union_end = max(union_end, source['end_sec'])
                    assert event['end_sec'] == union_end
                else:
                    assert duration == event_duration or clipped_event, (gid, "Unexpected exported event duration")
            targets, mask = frame_targets(stamps, intervals, [], sigma_sec=original["boundary_target_sigma_sec"])
            starts = np.unique(np.r_[np.arange(0, len(features) - window_size + 1, original["stride"]), len(features) - window_size])
            entry.update(rows=len(features), feature_sha256=meta["sha256"], feature_config_id=meta["config-id"])
            remote_doc = json.loads(s3.get_object(Bucket=manifest["feature_bucket"], Key=entry["labels_key"])["Body"].read())
            entry["labels_match_existing_s3"] = hashlib.sha256(json.dumps(remote_doc, sort_keys=True).encode()).hexdigest() == entry["label_semantic_sha256"]
            assert entry["labels_match_existing_s3"], f"S3 labels changed since the frozen snapshot: {gid}"
            return gid, dict(features=features, stamps=stamps, targets=targets, mask=mask,
                             starts=starts, intervals=intervals)

        games = {}
        # Test features and targets are never loaded for training or model selection.
        fitting_entries = [g for g in manifest["games"] if g["id"] in set(ids)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, (gid, game) in enumerate(pool.map(prepare, fitting_entries), 1):
                games[gid] = game
                if i % 10 == 0:
                    print("DATA_READY", i, "of", len(ids), flush=True)
                    status(games_ready=i, total_games=len(ids))
        assert len({entry["feature_config_id"] for entry in fitting_entries}) == 1
        train, val = Windows(games, train_ids, window_size), Windows(games, val_ids, window_size)
        mass = sum((games[gid]["targets"] * games[gid]["mask"][:, None]).sum(axis=0, dtype=np.float64) for gid in train_ids)
        total = sum(games[gid]["mask"].sum() for gid in train_ids)
        assert np.all(mass > 0) and sum(len(games[gid]["intervals"]) for gid in val_ids) > 0
        positive_weights = (total - mass) / mass
        config = {key: original[key] for key in ["fps", "window_seconds", "stride", "train_ratio", "seed", "lr",
            "weight_decay", "batch_size", "microbatch_size", "epochs", "patience", "boundary_target_sigma_sec",
            "target", "checkpoint_selection", "event_threshold_grid", "boundary_refinement_radius_sec"]}
        if args.lr is not None:
            config["lr"] = args.lr
        if args.epochs is not None:
            config["epochs"] = args.epochs
        if args.weight_decay is not None:
            config["weight_decay"] = args.weight_decay
        if args.patience is not None:
            config["patience"] = args.patience
        assert config["lr"] > 0 and config["epochs"] > 0
        assert np.isfinite(config["weight_decay"]) and config["weight_decay"] >= 0
        assert config["patience"] > 0
        config.update(early_stopping=args.early_stopping,
                      validation_iou=validation_iou,
                      checkpoint_selection=f"validation event F1 at temporal IoU >= {validation_iou:g}, occupancy threshold selected on validation",
                      window_seconds=window_seconds,
                      d_model=model_args["d_model"],
                      num_layers=model_args["num_layers"], dropout=model_args["dropout"])
        config.update(name=NAME, architecture="TouchdownBoundaryTransformer", event=target_event,
            outputs=[target_event, "start", "end"], event_duration_seconds=event_duration,
            positive_weights=positive_weights.tolist(), games=len(ids), intervals=sum(len(g["intervals"]) for g in games.values()),
            train_intervals=sum(len(games[g]["intervals"]) for g in train_ids),
            validation_intervals=sum(len(games[g]["intervals"]) for g in val_ids),
            train_windows=len(train), validation_windows=len(val), device="cuda", gpu_memory_fraction=args.gpu_memory_fraction,
            initialization=original["initialization"], warm_start_sha256=original["warm_start_sha256"],
            label_source=manifest["label_source"],
            label_bounds=f"Preserve exported S3 start timestamps and {event_duration}-second end estimates, clipped at video end",
            reference_checkpoint_sha256=digest(reference_path),
            metric_scope=("Validation against current annotations; test games excluded from this training run"
                          if test_ids else "Validation against current annotations; no independent held-out test split"),
            test_usage_note=manifest.get("test_usage_note"),
            total_dataset_games=len(all_ids), test_games=len(test_ids), test_evaluated=False,
            validation_ratio=split.get("val_ratio", 1 - split["train_ratio"]),
            test_ratio=split.get("test_ratio", 0),
            checkpoint_upload="Upload best-so-far checkpoint after every completed epoch, including non-improving epochs")
        warm_path = None
        if args.initialization == "td16":
            warm_start_bucket = args.warm_start_bucket or args.reference_bucket
            warm_path = fetch(warm_start_bucket, "models/td16-d256-25s-l4.pt", root / "td16-warm-start.pt")
            assert digest(warm_path) == original["warm_start_sha256"]
        else:
            config.update(initialization="Random model weights; no pretrained backbone or prior basketball weights loaded",
                          warm_start_sha256=None)
        config['initialization_mode'] = args.initialization
        if target_event == 'FIELD_GOAL':
            config['source_events'] = manifest['source_events']
            config['interval_merge_policy'] = manifest['interval_merge_policy']
            config['label_bounds'] = 'Union overlapping exported 4-second basket intervals, clipped at video end'
        config['replacement_archive_prefix'] = args.replacement_archive_prefix
        if warm_path is not None and model_args["num_layers"] > 4:
            config["initialization"] = (
                "TD16 input projection, positional encoding, first 4 transformer layers; "
                f"{model_args['num_layers'] - 4} additional layers and three-channel head newly initialized")
        atomic(root / "config.json", dict(model_args=model_args, config=config))
        atomic(root / "split.json", split)
        atomic(root / "dataset_manifest.json", manifest)
        for name in ["config.json", "split.json", "dataset_manifest.json"]:
            upload(root / name, PREFIX + NAME + "/" + name)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required")
        torch.cuda.set_per_process_memory_fraction(config["gpu_memory_fraction"])
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda")
        with gpu_inference_lock():
            model = TouchdownBoundaryTransformer(**model_args)
            if warm_path is not None:
                old = torch.load(warm_path, map_location="cpu", weights_only=True)
                compatible = {k: v for k, v in old["model_state_dict"].items() if not k.startswith("head.")}
                missing, unexpected = model.load_state_dict(compatible, strict=False)
                new_prefixes = ("head.",) + tuple(
                    f"transformer.layers.{i}." for i in range(4, model_args["num_layers"]))
                assert all(k.startswith(new_prefixes) for k in missing) and not unexpected
                assert set(missing) == {k for k in model.state_dict() if k.startswith(new_prefixes)}
                config["newly_initialized_parameter_keys"] = sorted(missing)
                del old, compatible
            else:
                config["newly_initialized_parameter_keys"] = sorted(dict(model.named_parameters()))
            model.to(device)
            positive_weights = torch.tensor(positive_weights, dtype=torch.float32, device=device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        del reference
        atomic(root / "config.json", dict(model_args=model_args, config=config))
        upload(root / "config.json", PREFIX + NAME + "/config.json")
        train_loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True, num_workers=0)
        val_loader = LockedLoader(DataLoader(val, batch_size=config["microbatch_size"], num_workers=0))
        checkpoint = root / (NAME + ".pt")
        history, best_f1, best_epoch, stale, first_epoch = [], -1., 0, 0, 1
        if args.resume:
            resume_path = fetch(bucket, PREFIX + NAME + "/last_training_state.pt", root / "last_training_state.pt")
            saved = torch.load(resume_path, map_location="cpu", weights_only=True)
            assert saved["dataset_manifest_sha256"] == digest(root / "dataset_manifest.json")
            if "config" in saved:
                assert saved['config'].get('event', 'THREE_POINTER_MADE') == target_event
                for key in ("lr", "epochs", "early_stopping", "num_layers", "dropout", "weight_decay", "patience", "window_seconds"):
                    assert saved["config"][key] == config[key], f"Resume configuration changed: {key}"
                assert saved['config'].get('initialization_mode', 'td16') == config['initialization_mode']
                assert saved['config'].get('d_model', 256) == config['d_model'], "Resume model width changed"
                assert saved['config'].get('validation_iou', .5) == config['validation_iou'], "Resume validation IoU changed"
            with gpu_inference_lock():
                model.load_state_dict(saved["model_state_dict"])
                optimizer.load_state_dict(saved["optimizer_state_dict"])
                torch.set_rng_state(saved["torch_rng_state"])
                torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
            history, best_f1, best_epoch, stale = saved["history"], saved["best_f1"], saved["best_epoch"], saved["stale"]
            first_epoch = saved["epoch"] + 1
            fetch(bucket, PREFIX + NAME + ".pt", checkpoint)
            del saved
        print("TRAIN_READY " + json.dumps(config), flush=True)
        status(status="training", epoch=first_epoch, train_games=len(train_ids), validation_games=len(val_ids), test_games=len(test_ids),
               train_events=config["train_intervals"], validation_events=config["validation_intervals"],
               train_windows=len(train), validation_windows=len(val))
        run_start = time.monotonic()
        for epoch in range(first_epoch, config["epochs"] + 1):
            model.train()
            train_loss = 0.
            epoch_start = time.monotonic()
            for batch, (features, targets, masks) in enumerate(train_loader, 1):
                with gpu_inference_lock():
                    optimizer.zero_grad(set_to_none=True)
                    micro = config["microbatch_size"]
                    for x, y, mask in zip(features.split(micro), targets.split(micro), masks.split(micro)):
                        loss = loss_function(model(x.to(device)), y.to(device), mask.to(device), positive_weights)
                        if not torch.isfinite(loss):
                            raise RuntimeError("Non-finite training loss")
                        (loss * len(x) / len(features)).backward()
                        train_loss += loss.item() * len(x)
                    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    torch.cuda.synchronize()
                if batch == 1 or batch % 100 == 0:
                    detail = dict(epoch=epoch, batch=batch, total_batches=len(train_loader),
                                  elapsed_sec=round(time.monotonic() - epoch_start, 1))
                    print("BATCH " + json.dumps(detail), flush=True)
                    status(phase="train", **detail)
            status(phase="validation", epoch=epoch)
            metrics, probabilities, predictions = evaluate(model, val_loader, games, val_ids, device, positive_weights, validation_iou)
            row = dict(epoch=epoch, train_loss=train_loss / len(train), val_loss=metrics["loss"],
                **metrics["best"], frame_metrics=metrics["frame_metrics"],
                frame_average_precision=metrics["frame_average_precision"], threshold_metrics=metrics["threshold_metrics"],
                elapsed_sec=round(time.monotonic() - epoch_start, 1))
            improved = row["f1"] > best_f1
            if improved:
                best_f1, best_epoch, stale = row["f1"], epoch, 0
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(dict(architecture="TouchdownBoundaryTransformer", event=target_event,
                    model_state_dict=model.state_dict(), model_args=model_args, config=config, split=split,
                    best_epoch=best_epoch, val_f1=best_f1, val_metrics=metrics,
                    decoding_threshold=row["threshold"]), temporary)
                temporary.replace(checkpoint)
                atomic(root / "best_validation_events.json", predictions)
                np.savez_compressed(root / "best_validation_frame_predictions.npz", **probabilities)
            else:
                stale += 1
            row.update(new_best=improved, best_epoch=best_epoch, best_f1=best_f1)
            history.append(row)
            atomic(root / "history.json", history)
            # Always publish the best so far after an epoch, not just improvements.
            metadata = {"best-epoch": str(best_epoch), "last-completed-epoch": str(epoch), "event": target_event}
            upload(checkpoint, PREFIX + NAME + ".pt", metadata)
            upload(checkpoint, PREFIX + NAME + f"/epochs/epoch-{epoch:03d}-best.pt", metadata)
            saved = dict(epoch=epoch, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                history=history, best_epoch=best_epoch, best_f1=best_f1, stale=stale,
                config=config,
                torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state_all(),
                dataset_manifest_sha256=digest(root / "dataset_manifest.json"))
            temporary = root / "last_training_state.tmp"
            torch.save(saved, temporary)
            temporary.replace(root / "last_training_state.pt")
            for name in ["history.json", "last_training_state.pt"]:
                upload(root / name, PREFIX + NAME + "/" + name)
            status(status="training", phase="epoch_complete", epoch=epoch, best_epoch=best_epoch,
                   best_f1=best_f1, latest=row, checkpoint_s3_uri="s3://" + bucket + "/" + PREFIX + NAME + ".pt")
            print("EPOCH " + json.dumps(row), flush=True)
            if config["early_stopping"] == "validation_f1" and stale >= config["patience"]:
                print("EARLY_STOP", epoch, flush=True)
                break
        best = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with gpu_inference_lock():
            model.load_state_dict(best["model_state_dict"])
        del best
        metrics, _, _ = evaluate(model, val_loader, games, val_ids, device, positive_weights, validation_iou)
        assert abs(metrics["best"]["f1"] - best_f1) < 1e-9
        report = dict(status="complete", name=NAME, event=target_event, best_epoch=best_epoch, epochs_completed=len(history),
            val_metrics=metrics, elapsed_sec=round(time.monotonic() - run_start, 1),
            train_games=len(train_ids), validation_games=len(val_ids), intervals=config["intervals"],
            test_games=len(test_ids), test_evaluated=False,
            stopping_reason=("max_epochs" if epoch == config["epochs"] else "validation_f1_patience"),
            checkpoint_s3_uri="s3://" + bucket + "/" + PREFIX + NAME + ".pt", metric_scope=config["metric_scope"])
        atomic(root / "report.json", report)
        for name in ["report.json", "best_validation_events.json", "best_validation_frame_predictions.npz"]:
            upload(root / name, PREFIX + NAME + "/" + name)
        status(**report)
        print("COMPLETE " + json.dumps(report), flush=True)
    except BaseException as exc:
        traceback.print_exc()
        status(status="failed", error=str(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/bb1-three-pointer"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--reference-bucket", required=True)
    parser.add_argument("--reference-key", default="models/td17-d256-25s-l4.pt")
    parser.add_argument("--warm-start-bucket", help="Bucket holding the TD16 checkpoint. Defaults to the reference bucket.")
    parser.add_argument("--num-layers", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--window-seconds", type=float)
    parser.add_argument("--validation-iou", type=float)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--early-stopping", choices=["validation_f1", "none"], default="validation_f1")
    parser.add_argument("--gpu-memory-fraction", type=float, default=.035)
    parser.add_argument("--initialization", choices=["td16", "random"], default="td16")
    parser.add_argument("--replacement-archive-prefix", help="Verified S3 archive of a previous run before replacing its model alias")
    main(parser.parse_args())
