# Basketball event detector

The BB1–BB4 experiments use a temporal Transformer to detect basketball events from cached ResNet-152/PCA features sampled at 2 FPS. The training recipe predicts event occupancy, start, and end scores. The evaluation scripts match predicted intervals to labels and report event-level precision, recall, and F1 at fixed temporal IoU thresholds.

## Run with the included real basketball clips

The [Miami vs. Syracuse example](data/miami-syracuse) includes five real ResNet-152/PCA feature arrays and a single [label manifest](data/miami-syracuse/labels.json). Look up an array by its exact filename under `samples`. The timestamps are estimated mid-range jumper intervals relative to the start of that array. The manifest also records the corresponding original game timestamps and each array's checksum. The source footage is the [ACC Digital Network full-game replay](https://www.youtube.com/watch?v=CxZ_Z98nJ-g).

```sh
python -m pip install -r requirements.txt
python scripts/run_local_detector.py train \
  --data-dir data/miami-syracuse \
  --checkpoint results/miami-syracuse-midrange.pt
```

All five clips come from the same training game. To measure performance on real footage, use separately labeled features from different games that match the event and feature format.

## Train and test with real basketball features

The repo includes archived BB4 field-goal intervals for [ten training and validation games](data/real-labels.json) and [five held-out test games](test/real-labels.json). The same archived BB4 dataset supplies all 15 games. Eight games train the model and two select the checkpoint and detection threshold. These manifests name the original feature arrays and include their SHA-256 checksums. The timestamp boundaries are estimates from the archived annotations. Use the matching cached arrays from the original feature extraction run.

### Set up the split directories

Put the ten cached training and validation arrays and the five cached test arrays into separate directories. Keep the original filenames listed in each manifest. Copy the manifests into those directories as `labels.json`.

```sh
cp data/real-labels.json /path/to/basketball-train/labels.json
cp test/real-labels.json /path/to/basketball-test/labels.json
```

The trainer verifies that the arrays match the checksums in the manifest. The arrays must contain at least 50 frames with 512 float32 values per frame sampled at 2 FPS. Intervals are in seconds from the beginning of each source array.

### Train from scratch

```sh
python -m pip install -r requirements.txt
python scripts/run_local_detector.py train \
  --data-dir /path/to/basketball-train \
  --checkpoint results/field-goal.pt
```

The command initializes the temporal Transformer with random weights and trains on CPU. After each epoch, it scores the two validation games at several thresholds. It writes the checkpoint and threshold with the best validation event F1 to `results/field-goal.pt`. Set `--epochs` to change the number of passes over the training data.

### Test the trained model

```sh
python scripts/run_local_detector.py test \
  --data-dir /path/to/basketball-test \
  --checkpoint results/field-goal.pt \
  --report results/field-goal-test.json
```

Testing uses the saved validation threshold and reports event precision, recall, and F1 at temporal IoU 0.50. The report includes predicted intervals. The archived manifests include game IDs so the runner can check that training, validation, and testing use distinct games.

## Run the bundled synthetic example

The `train-*.npy` and `test-*.npy` arrays bundled in this repo belong with the default `labels.json` in each directory. They are synthetic and are suitable for checking the code path.

```sh
python -m pip install -r requirements.txt
python scripts/run_local_detector.py train
python scripts/run_local_detector.py test
```

The demo writes `results/example-detector.pt` and `results/example-test.json`.

## CPU tests

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Training and held-out evaluation

Training and evaluation require CUDA, AWS credentials with access to the experiment artifacts, and the original manifest, features, and reference checkpoints. Set `BASKETBALL_S3_BUCKET` to the bucket that holds the experiment artifacts. The scripts also write training and evaluation outputs to that bucket. Provide the reference checkpoint bucket separately. If the TD16 warm-start checkpoint lives in a different bucket, pass it with `--warm-start-bucket`.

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

The original experiment datasets, manifests, cached features, checkpoints, and generated results are stored separately.

## BB4 detector recipes

The run manifests record the same trainer for all of the detectors below. The [BB4 recipe file](recipes/bb4.json) records the launch-time training options and reference checkpoint key for each run. The shared trainer reads inherited settings, such as batch size and stride, from that checkpoint. Use a fresh work directory and output run name when reproducing a recipe.

| Detector | Recipe | Manifest event |
| --- | --- | --- |
| Made three-pointer | `bb4-three-pointer` | `THREE_POINTER_MADE` |
| Steal | `bb4-steal` | `STEAL` |
| Mid-range jumper | `bb4-midrange` | `MID_RANGE_JUMPER` |
| Fast break | `bb4-fastbreak` | `FAST_BREAK` |
| Block | `bb4-block` | `BLOCK` |
| Dunk and alley-oop | `bb4-dunk` | `DUNK` with `--include-event ALLEY_OOP` |
| And-1 | `bb4-and1` | `AND_ONE` |
| Field goal | `bb4-field-goal` | `FIELD_GOAL` |

The recipe file also includes the six And-1 variants for depth, window length, regularization, and validation IoU.

For example, to prepare and train a block detector, place the frozen BB3 `source_manifest.json` and `label_snapshot.tar.gz` in an external working directory. Set `BASKETBALL_S3_BUCKET` as above, then run the preparation and training commands below. If you already have an event-specific manifest, pass it directly to the launcher.

```sh
python scripts/prepare_basketball_event.py --workdir /path/to/block-inputs --event BLOCK

python scripts/train_bb4_detector.py bb4-block \
  --manifest /path/to/block-inputs/input_manifest.json \
  --workdir /path/to/block-training \
  --name bb4-block-rerun \
  --reference-bucket basketball-checkpoint-bucket \
  --warm-start-bucket td16-checkpoint-bucket

python scripts/evaluate_basketball_test.py \
  --workdir /path/to/block-evaluation \
  --name bb4-block-rerun
```

Use `prepare_bb4_steal.py` to reproduce the archived steal manifest, or supply the archived manifest directly. The three-pointer recipe takes an existing three-pointer manifest. The warm-start bucket is required for the steal, mid-range, fast-break, block, and dunk recipes.

## Repository layout

### `scripts/`

| File | What it does |
| --- | --- |
| [`train_bb1_three_pointer.py`](scripts/train_bb1_three_pointer.py) | Trains a basketball event detector from a manifest. The script was named for BB1 and is shared by later experiments. |
| [`run_local_detector.py`](scripts/run_local_detector.py) | Trains from random weights on local features and evaluates the saved detector at a fixed threshold. |
| [`train_bb4_detector.py`](scripts/train_bb4_detector.py) | Launches a recorded BB4 recipe with an event manifest and checkpoint locations supplied at runtime. |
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

### `recipes/`

- [`bb4.json`](recipes/bb4.json) records the event, reference checkpoint key, and command-line training options for each BB4 recipe.

### `src/`

- [`bb_model.py`](src/bb_model.py) defines the temporal Transformer and implements frame targets, interval decoding, and event-level metrics.

### `data/` and `test/`

- [`data/miami-syracuse/`](data/miami-syracuse) contains five real basketball feature arrays with matching mid-range jumper labels.
- [`data/`](data) contains `train-01.npy` through `train-05.npy` and the [synthetic training labels](data/labels.json). [Real basketball training labels](data/real-labels.json) use the original cached feature arrays.
- [`test/`](test) contains `test-01.npy` through `test-05.npy` and the [synthetic held-out labels](test/labels.json). [Real basketball test labels](test/real-labels.json) use the original held-out feature arrays.

### `tests/`

- [`test_basketball_training_windows.py`](tests/test_basketball_training_windows.py) checks window coverage, validation IoU, and backpropagation on CPU.
- [`test_bb_boundaries.py`](tests/test_bb_boundaries.py) checks boundary targets, masking, interval decoding, and the treatment of duplicate detections.

- [`test_field_goal_preparation.py`](tests/test_field_goal_preparation.py) checks label selection, deduplication, interval merging, and split preservation with synthetic labels.

### Root files

- [`requirements.txt`](requirements.txt) lists the Python dependencies for training, evaluation, and CPU tests.
- [`.gitignore`](.gitignore) excludes common local environments, caches, datasets, model files, and generated outputs.
- [`README.md`](README.md) contains setup, run instructions, and this repository guide.
