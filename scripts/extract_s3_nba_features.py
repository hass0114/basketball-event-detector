"""Resumable basketball extraction in pod scratch using streamed FFmpeg frames.

Reuse the existing 2 fps, center-crop ResNet-152 / PCA512 pipeline. Keep the
model resident, use graph inference, and overlap sequential FFmpeg decoding
with GPU work through a bounded pipe. No full-game frame arrays are retained.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile
import time
import traceback

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import boto3
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=os.environ.get("BASKETBALL_S3_BUCKET"),
                        required="BASKETBALL_S3_BUCKET" not in os.environ)
    parser.add_argument("--prefix", default="training/data/nba/")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-memory-mb", type=int, default=1024)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--pca-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Restrict extraction to this verified video snapshot.")
    parser.add_argument("--allow-unlabeled", action="store_true", help="Extract video features before event labels are available.")
    parser.add_argument("--expected-config", type=Path, help="Require the same feature configuration as a prior run.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    args.prefix = args.prefix.rstrip("/") + "/"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    # Guard against accidentally launching two copies on the same pod.
    job_lock = open("/tmp/nba-feature-extraction.lock", "a")
    fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    s3 = boto3.client("s3")
    run_id = args.work_dir.name
    status_key = args.prefix + "_feature_extraction/" + run_id + "/status.json"
    status = {"run_id": run_id, "state": "initializing", "started_at": time.time(),
              "completed": [], "skipped": [], "failed": [], "current": None,
              "batch_size": args.batch_size, "gpu_memory_mb": args.gpu_memory_mb,
              "fps": 2, "dimensions": 512, "pid": os.getpid()}

    def save_status(remote=False):
        status["updated_at"] = time.time()
        payload = json.dumps(status, indent=2).encode()
        temporary = args.work_dir / "status.json.tmp"
        temporary.write_bytes(payload)
        temporary.replace(args.work_dir / "status.json")
        if remote:
            s3.put_object(Bucket=args.bucket, Key=status_key, Body=payload,
                          ContentType="application/json")

    try:
        objects = [obj for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=args.bucket, Prefix=args.prefix) for obj in page.get("Contents", [])]
        videos = sorted((obj for obj in objects if obj["Key"].lower().endswith(".mp4")),
                        key=lambda obj: ("I33o9UnUe1A" not in obj["Key"], obj["Key"]))
        snapshot = {}
        if args.manifest:
            games = json.loads(args.manifest.read_text())["games"]
            snapshot = {args.prefix + game["id"] + ".mp4": game for game in games}
            if not snapshot or len(snapshot) != len(games):
                raise ValueError("Manifest must contain unique games")
            missing = set(snapshot) - {obj["Key"] for obj in videos}
            if missing:
                raise ValueError(f"Missing snapshot videos: {sorted(missing)}")
            videos = [obj for obj in videos if obj["Key"] in snapshot]
            for obj in videos:
                game = snapshot[obj["Key"]]
                head = s3.head_object(Bucket=args.bucket, Key=obj["Key"])
                if head["ContentLength"] != game["bytes"] or head.get("Metadata", {}).get("sha256") != game["sha256"]:
                    raise ValueError(f"Snapshot video mismatch: {obj['Key']}")
                if not args.allow_unlabeled:
                    label = json.loads(s3.get_object(Bucket=args.bucket,
                        Key=args.prefix + game["id"] + "_labels.json")["Body"].read())
                    if (label["video_id"] != game["id"] or not label["annotations"] or
                            label["provenance"]["source_mp4_sha256"] != game["sha256"]):
                        raise ValueError(f"Missing or mismatched labels: {game['id']}")
            status["manifest_sha256"] = sha256(args.manifest)
            status["video_ids"] = [game["id"] for game in games]
            status["labels_required"] = not args.allow_unlabeled
        existing = {obj["Key"] for obj in objects}
        status["total"] = len(videos)
        if not videos:
            raise RuntimeError("No MP4 objects found")
        print(f"Discovered {len(videos)} games in s3://{args.bucket}/{args.prefix}", flush=True)
        save_status(True)

        from gpu_lock import gpu_inference_lock
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras.applications.resnet import preprocess_input

        devices = tf.config.list_physical_devices("GPU")
        if not devices:
            raise RuntimeError("CUDA GPU is required")
        tf.config.set_visible_devices(devices[0], "GPU")
        tf.config.set_logical_device_configuration(devices[0], [
            tf.config.LogicalDeviceConfiguration(memory_limit=args.gpu_memory_mb)])
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        pca_path = args.pca_dir / "pca_512_TF2.pkl"
        average_path = args.pca_dir / "average_512_TF2.pkl"
        with pca_path.open("rb") as stream:
            pca = pickle.load(stream)
        with average_path.open("rb") as stream:
            average = pickle.load(stream)
        config = {"version": 1, "backbone": "keras-resnet152-imagenet-avg_pool",
                  "fps": 2, "dimensions": 512, "dtype": "float32",
                  "filter": "fps=2,crop='min(iw,ih)':'min(iw,ih)',scale=224:224",
                  "pca_sha256": sha256(pca_path), "average_sha256": sha256(average_path)}
        config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if args.expected_config and config != json.loads(args.expected_config.read_text()):
            raise ValueError("Feature configuration differs from the required NBA/NFL standard")
        status["config"] = config
        status["config_id"] = config_id
        with gpu_inference_lock():
            base = keras.applications.resnet.ResNet152(weights="imagenet")
            model = keras.Model(base.input, base.get_layer("avg_pool").output)
            model.trainable = False

            @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
            def infer(frames):
                return model(frames, training=False)

            sample = tf.random.stateless_uniform((args.batch_size, 224, 224, 3), seed=(13, 37),
                                               minval=-120, maxval=130)
            eager = model(sample, training=False).numpy()
            compiled = infer(sample).numpy()
            np.testing.assert_allclose(compiled, eager, rtol=1e-3, atol=1e-3)
            start = time.monotonic()
            for _ in range(10):
                infer(sample).numpy()
            status["benchmark_fps"] = round(10 * args.batch_size / (time.monotonic() - start), 2)
            status["gpu"] = tf.config.experimental.get_device_details(devices[0]).get("device_name")
        print(f"CUDA graph verified against eager inference; {status['benchmark_fps']} sampled frames/s", flush=True)
        status["state"] = "running"
        save_status(True)

        for obj in videos:
            key = obj["Key"]
            output_key = key[:-4] + "_resnet_features.npy"
            status["current"] = {"video": key, "stage": "checking", "sampled_frames": 0}
            save_status()
            started = time.monotonic()
            try:
                if output_key in existing:
                    head = s3.head_object(Bucket=args.bucket, Key=output_key)
                    meta = head.get("Metadata", {})
                    if (meta.get("config-id") == config_id and
                            meta.get("source-etag") == obj["ETag"].strip('"') and
                            meta.get("sha256")):
                        status["skipped"].append(output_key)
                        save_status(True)
                        continue
                    raise RuntimeError("Existing output has different or missing provenance; preserving it")
                with tempfile.TemporaryDirectory(prefix="game-", dir=args.work_dir) as scratch:
                    scratch = Path(scratch)
                    video = scratch / "video.mp4"
                    status["current"]["stage"] = "downloading"
                    save_status(True)
                    print(f"Downloading {key} ({obj['Size']} bytes)", flush=True)
                    s3.download_file(args.bucket, key, str(video))
                    if video.stat().st_size != obj["Size"]:
                        raise RuntimeError("Downloaded video size mismatch")
                    source_head = s3.head_object(Bucket=args.bucket, Key=key)
                    if source_head["ETag"] != obj["ETag"]:
                        raise RuntimeError("Source video changed during download")
                    if key in snapshot and sha256(video) != snapshot[key]["sha256"]:
                        raise RuntimeError("Downloaded video SHA-256 differs from labeling snapshot")
                    probe = subprocess.run([str(Path(args.ffmpeg).with_name("ffprobe")),
                        "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=duration:format=duration", "-of", "json", str(video)],
                        capture_output=True, text=True, check=True, timeout=60)
                    media = json.loads(probe.stdout)
                    duration = float(media["streams"][0].get("duration") or media["format"]["duration"])
                    expected = round(duration * 2)
                    status["current"].update(stage="extracting", expected_frames=expected)
                    save_status(True)
                    chunks = []
                    encoded = 0
                    last_report = time.monotonic()
                    command = [args.ffmpeg, "-nostdin", "-v", "error", "-threads", "4",
                               "-i", str(video), "-an", "-sn", "-filter_threads", "2",
                               "-vf", config["filter"], "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
                    with (scratch / "ffmpeg.log").open("w+b") as errors:
                        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
                        try:
                            while True:
                                data = process.stdout.read(args.batch_size * 224 * 224 * 3)
                                if not data:
                                    break
                                if len(data) % (224 * 224 * 3):
                                    raise RuntimeError("FFmpeg returned a partial frame")
                                frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, 224, 224, 3)
                                inputs = preprocess_input(frames.astype(np.float32))
                                with gpu_inference_lock():
                                    raw = infer(inputs).numpy()
                                features = pca.transform(raw - average).astype(np.float32)
                                if features.shape != (len(frames), 512) or not np.isfinite(features).all():
                                    raise RuntimeError("Invalid feature values or shape")
                                chunks.append(features)
                                encoded += len(frames)
                                if time.monotonic() - last_report >= 30:
                                    status["current"].update(sampled_frames=encoded,
                                        elapsed_seconds=round(time.monotonic() - started, 1))
                                    save_status(True)
                                    print(f"{Path(key).stem}: {encoded}/{expected} frames, "
                                          f"{time.monotonic() - started:.1f}s elapsed", flush=True)
                                    last_report = time.monotonic()
                            code = process.wait(timeout=30)
                            if code:
                                errors.seek(0)
                                raise RuntimeError(f"FFmpeg exit {code}: {errors.read().decode(errors='replace')[-2000:]}")
                        finally:
                            if process.poll() is None:
                                process.kill()
                                process.wait()
                            process.stdout.close()
                    if not chunks or abs(encoded - expected) > 4:
                        raise RuntimeError(f"Decoded {encoded} frames; expected about {expected}")
                    output = scratch / "features.npy"
                    np.save(output, np.concatenate(chunks, axis=0), allow_pickle=False)
                    checksum = sha256(output)
                    checked = np.load(output, mmap_mode="r", allow_pickle=False)
                    if checked.shape != (encoded, 512) or checked.dtype != np.float32:
                        raise RuntimeError("Saved NPY failed validation")
                    del checked
                    status["current"].update(stage="uploading", sampled_frames=encoded)
                    save_status(True)
                    metadata = {"sha256": checksum, "config-id": config_id,
                                "source-etag": obj["ETag"].strip('"'), "fps": "2",
                                "frames": str(encoded), "dimensions": "512", "dtype": "float32"}
                    s3.upload_file(str(output), args.bucket, output_key,
                                   ExtraArgs={"Metadata": metadata, "ContentType": "application/octet-stream"})
                    uploaded = s3.get_object(Bucket=args.bucket, Key=output_key)
                    digest = hashlib.sha256()
                    try:
                        for block in iter(lambda: uploaded["Body"].read(1024 * 1024), b""):
                            digest.update(block)
                    finally:
                        uploaded["Body"].close()
                    if uploaded["ContentLength"] != output.stat().st_size or digest.hexdigest() != checksum:
                        raise RuntimeError("Uploaded NPY checksum or size mismatch")
                    status["completed"].append({"key": output_key, "frames": encoded,
                        "bytes": output.stat().st_size, "sha256": checksum,
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
                    print(f"VERIFIED {output_key}: ({encoded}, 512), {time.monotonic() - started:.1f}s", flush=True)
            except Exception as exc:
                status["failed"].append({"video": key, "error": str(exc)})
                traceback.print_exc()
                # CUDA errors may poison the context; do not fail every other game.
                if isinstance(exc, (tf.errors.ResourceExhaustedError, tf.errors.InternalError)):
                    raise
            status["current"] = None
            save_status(True)
        status["state"] = "completed_with_errors" if status["failed"] else "completed"
        status["finished_at"] = time.time()
        save_status(True)
        print(f"Finished: {len(status['completed'])} completed, {len(status['skipped'])} skipped, "
              f"{len(status['failed'])} failed", flush=True)
    except BaseException as exc:
        status["state"] = "failed"
        status["fatal_error"] = str(exc)
        save_status(True)
        raise


if __name__ == "__main__":
    main()
