# Basketball event detector

The BB1–BB4 experiments use a temporal Transformer to detect basketball events from cached ResNet-152/PCA features sampled at 2 FPS. The training recipe predicts event occupancy, start, and end scores. The evaluation scripts match predicted intervals to labels and report event-level precision, recall, and F1 at fixed temporal IoU thresholds.

The [CS230 final report results guide](docs/final-report-results.md) maps the reported experiments to the code, archived metrics, and inputs used to reproduce them.

## Run with the included real basketball clips

The [Miami vs. Syracuse example](data/miami-syracuse) includes five real ResNet-152/PCA feature arrays and a single [label manifest](data/miami-syracuse/labels.json). Look up an array by its exact filename under `samples`. The timestamps are estimated mid-range jumper intervals relative to the start of that array. The manifest also records the corresponding original game timestamps and each array's checksum. The source footage is the [ACC Digital Network full-game replay](https://www.youtube.com/watch?v=CxZ_Z98nJ-g).

```sh
python -m pip install -r requirements.txt
python scripts/run_local_detector.py train \
  --data-dir data/miami-syracuse \
  --checkpoint results/miami-syracuse-midrange.pt
```

All five clips come from the same training game. To measure performance on real footage, use separately labeled features from different games that match the event and feature format.

## Train and test with the included full games

The repository includes **18 full-game BB4 field-goal feature-label pairs** from the same archived dataset. The original game-level splits are preserved.

| Split | Games | Files |
| --- | ---: | --- |
| Training | 10 | [`data/training/`](data/training) |
| Validation | 3 | [`data/validation/`](data/validation) |
| Test | 5 | [`data/test/`](data/test) |

Each `<game-id>_resnet_features.npy` has a matching `<game-id>_labels.json`. The runner reads each folder's `labels.json` index and pairs samples by the exact feature filename. The arrays contain 512 float32 features per frame at 2 FPS. Label intervals are estimated boundaries in seconds from the start of the full game. The runner verifies feature checksums and rejects files or source games shared across the splits.

### Train from scratch

```sh
python -m pip install -r requirements.txt
python scripts/run_local_detector.py train \
  --data-dir data/training \
  --validation-dir data/validation \
  --checkpoint results/field-goal.pt \
  --epochs 1
```

The bundled training and validation directories are the defaults. Training starts the temporal Transformer from random weights. After each epoch, it scores the three validation games at several thresholds and saves the checkpoint and threshold with the best validation event F1. The one-epoch example exercises the workflow. Use `--epochs` for longer training and `--threads` to set the CPU thread count.

### Test the trained model

```sh
python scripts/run_local_detector.py test \
  --data-dir data/test \
  --checkpoint results/field-goal.pt \
  --report results/field-goal-test.json
```

Testing uses the saved validation threshold and reports event precision, recall, and F1 at temporal IoU 0.50. The JSON report includes predicted intervals for the five held-out games. Both commands run locally with the included files. The bundled test directory is the default for testing.

## CPU tests

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Extract features from a video

[`scripts/extract_s3_nba_features.py`](scripts/extract_s3_nba_features.py) samples video at 2 FPS, center-crops each frame, and uses ResNet-152 and PCA to produce a float32 array with shape `(frames, 512)`. The included full-game examples already have these arrays.

- Use a Linux machine with an NVIDIA GPU, FFmpeg, and `ffprobe`. Install the Python dependencies below and check that TensorFlow sees your GPU. See the [TensorFlow GPU setup guide](https://www.tensorflow.org/install/pip).
- Put the original `pca_512_TF2.pkl` and `average_512_TF2.pkl` in one directory. Supply that directory with `--pca-dir` to use the same feature representation as the training data.
- Configure AWS credentials with permission to list the input prefix, read the video, and write the features and status to the same S3 prefix. The upload and download commands also require the AWS CLI.

```sh
python -m pip install boto3 numpy scikit-learn 'tensorflow[and-cuda]'
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

For a single video, use an S3 prefix containing only that MP4. Replace the example bucket and local paths with your own.

```sh
FEATURE_BUCKET=your-basketball-bucket
FEATURE_PREFIX=feature-examples/game-001
aws s3 cp /path/to/game-001.mp4 "s3://${FEATURE_BUCKET}/${FEATURE_PREFIX}/game-001.mp4"

python scripts/extract_s3_nba_features.py \
  --bucket "$FEATURE_BUCKET" \
  --prefix "$FEATURE_PREFIX" \
  --work-dir /tmp/basketball-game-001 \
  --pca-dir /path/to/pca

aws s3 cp "s3://${FEATURE_BUCKET}/${FEATURE_PREFIX}/game-001_resnet_features.npy" ./game-001_resnet_features.npy
```

Check `/tmp/basketball-game-001/status.json` for the run state and frame count. The extractor writes `<video-id>_resnet_features.npy` beside the source MP4 in S3. To train or test on the array, add its matching event intervals to that split's `labels.json` under the exact `.npy` filename.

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

## Training logs

[`train_logs/`](train_logs) contains one CSV per final BB4 detector: three-pointer, steal, mid-range jumper, fast break, block, dunk/alley-oop, And-1, and pooled field goal. Each row is a completed epoch from the archived full-data run.

The logs include training loss, validation loss, event precision, recall, F1, match counts, and the occupancy threshold selected on validation for that epoch. Metrics use a temporal IoU of 0.50 and are stored as fractions. The row marked `selected_checkpoint=true` is the checkpoint reported in the [final report results guide](docs/final-report-results.md). The logs end at the last completed epoch, which can precede the configured epoch limit.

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

- [`data/training/`](data/training), [`data/validation/`](data/validation), and [`data/test/`](data/test) contain the full-game features and labels for the 10/3/5 split.
- [`data/miami-syracuse/`](data/miami-syracuse) contains five real basketball feature arrays with matching mid-range jumper labels.

### `tests/`

- [`test_basketball_training_windows.py`](tests/test_basketball_training_windows.py) checks window coverage, validation IoU, and backpropagation on CPU.
- [`test_bb_boundaries.py`](tests/test_bb_boundaries.py) checks boundary targets, masking, interval decoding, and the treatment of duplicate detections.

- [`test_field_goal_preparation.py`](tests/test_field_goal_preparation.py) checks label selection, deduplication, interval merging, and split preservation with synthetic labels.

### Root files

- [`requirements.txt`](requirements.txt) lists the Python dependencies for training, evaluation, and CPU tests.
- [`.gitignore`](.gitignore) excludes common local environments, caches, datasets, model files, and generated outputs.
- [`README.md`](README.md) contains setup, run instructions, and this repository guide.
