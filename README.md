# Basketball event detector

The BB1–BB4 experiments use a temporal Transformer to detect basketball events from cached ResNet-152/PCA features sampled at 2 FPS. The training recipe predicts event occupancy, start, and end scores. The evaluation scripts match predicted intervals to labels and report event-level precision, recall, and F1 at fixed temporal IoU thresholds.

## CPU tests

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Training and held-out evaluation

Training and evaluation require CUDA, AWS credentials with access to the experiment artifacts, and the original manifest, features, and reference checkpoints. Set `BASKETBALL_S3_BUCKET` to the bucket that holds the experiment artifacts. The scripts also write training and evaluation outputs to that bucket. Provide the reference checkpoint bucket separately.

```sh
python scripts/train_bb1_three_pointer.py \
  --workdir /path/to/training-workdir \
  --manifest /path/to/dataset_manifest.json \
  --reference-bucket reference-checkpoint-bucket \
  --name experiment-name

python scripts/evaluate_basketball_test.py \
  --workdir /path/to/evaluation-workdir \
  --name experiment-name
```

Datasets, manifests, cached features, checkpoints, and generated results are kept separately.

## Repository layout

### `scripts/`

| File | What it does |
| --- | --- |
| [`train_bb1_three_pointer.py`](scripts/train_bb1_three_pointer.py) | Trains a basketball event detector from a manifest. The script was named for BB1 and is shared by later experiments. |
| [`basketball_windows.py`](scripts/basketball_windows.py) | Builds temporal windows, computes the training loss, and combines overlapping predictions for validation. |
| [`evaluate_basketball_test.py`](scripts/evaluate_basketball_test.py) | Scores a saved detector on its held-out games at the threshold selected during validation. |
| [`evaluate_bb1_on_bb2_validation.py`](scripts/evaluate_bb1_on_bb2_validation.py) | Compares BB1 and BB2 on the same 34 BB2 validation games. |
| [`evaluate_bb2_bb3_test.py`](scripts/evaluate_bb2_bb3_test.py) | Compares BB2 and BB3 on BB3's held-out games using the saved validation thresholds. |
| [`evaluate_bb3_bb4_test.py`](scripts/evaluate_bb3_bb4_test.py) | Compares the BB3 and BB4 three-pointer detectors on their shared held-out games. |
| [`prepare_bb3_three_pointer.py`](scripts/prepare_bb3_three_pointer.py) | Builds the BB3 three-pointer manifest and freezes the game-level train, validation, and test split. |
| [`prepare_bb4_steal.py`](scripts/prepare_bb4_steal.py) | Builds the BB4 steal manifest from archived BB3 labels while preserving the game split. |
| [`prepare_basketball_event.py`](scripts/prepare_basketball_event.py) | Builds a manifest for a selected basketball event from the archived BB3 recipe while preserving the game split. |
| [`extract_s3_nba_features.py`](scripts/extract_s3_nba_features.py) | Streams broadcast video into the ResNet-152/PCA feature extractor. Requires FFmpeg, TensorFlow, scikit-learn, and the original PCA files supplied with `--pca-dir`. |
| [`gpu_lock.py`](scripts/gpu_lock.py) | Coordinates GPU access across processes on a shared host. |

The comparison scripts use the archived experiment names and scratch paths defined in each file.

### `src/`

- [`td17_model.py`](src/td17_model.py) defines the temporal Transformer and implements frame targets, interval decoding, and event-level metrics. It keeps its original TD17 filename because the basketball experiments reuse that model code.

### `tests/`

- [`test_basketball_training_windows.py`](tests/test_basketball_training_windows.py) checks window coverage, validation IoU, and backpropagation on CPU.
- [`test_td17_boundaries.py`](tests/test_td17_boundaries.py) checks boundary targets, masking, interval decoding, and the treatment of duplicate detections.

### Root files

- [`requirements.txt`](requirements.txt) lists the Python dependencies for training, evaluation, and CPU tests.
- [`.gitignore`](.gitignore) excludes common local environments, caches, datasets, model files, and generated outputs.
- [`README.md`](README.md) contains setup, run instructions, and this repository guide.
