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

- `prepare_bb3_three_pointer.py` freezes the BB3 three-pointer split. `prepare_bb4_steal.py` and `prepare_basketball_event.py` prepare event-specific manifests from the archived BB3 recipe.
- `evaluate_bb1_on_bb2_validation.py`, `evaluate_bb2_bb3_test.py`, and `evaluate_bb3_bb4_test.py` reproduce the original comparisons using the archived run names and scratch paths defined in each script.
- `extract_s3_nba_features.py` streams broadcast frames into the feature extractor. It also needs FFmpeg, TensorFlow, scikit-learn, and the original PCA files supplied with `--pca-dir`.

Datasets, manifests, cached features, checkpoints, and generated results are kept separately.
