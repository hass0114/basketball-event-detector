# CS230 final report results and reproduction

The report uses the frozen basketball archive of 376 recordings, with 263 for training, 94 for validation, and 19 NCAA games for held-out evaluation. The archive includes 60 NBA and 316 NCAA recordings. One validation recording is a condensed broadcast. The split assigns whole games and checks source and feature identities.

The [included 18-game example](../README.md#train-and-test-with-the-included-full-games) runs locally on CPU with 10 full games for training, 3 for validation, and 5 for testing. The historical numbers below come from the larger archived runs. The example's one-epoch checkpoint is a separate run.

## Held-out results

Event F1 uses one-to-one interval matching at temporal IoU of at least 0.50. The archived validation threshold for each checkpoint was applied to 19 held-out NCAA games.

| Model | Target intervals | Score threshold | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BB2 three-pointer | 316 | 0.50 | 34.28% | 34.49% | 34.38% |
| BB3 three-pointer | 316 | 0.65 | 45.91% | 46.20% | 46.06% |
| BB4 three-pointer | 316 | 0.80 | 48.05% | 46.84% | 47.44% |
| BB4 pooled field goal | 509 | 0.80 | 39.86% | 55.60% | 46.43% |

The pooled field-goal target combines made three-pointers, mid-range jumpers, dunks, and And-1s. It merges strictly overlapping scoring intervals and removes duplicates. Three-pointer and pooled field-goal scores refer to their respective targets. The remaining BB4 detectors and the And-1 variants have validation results in the [report evidence](final-report-evidence.json).

The evidence file records exact metrics, counts, selected learning curves and interval examples, and paired per-game counts. The bootstrap comparison resamples the same 19 game indices for each model and computes micro-F1 from the summed true positives, false positives, and false negatives. The two 95% intervals are based on 20,000 resamples with NumPy seed 2026. The NCAA split was reused for exploratory analyses, which are marked in the evidence file.

## Code and inputs

| Report component | Entry point | Inputs |
| --- | --- | --- |
| Broadcast feature extraction | [extract_s3_nba_features.py](../scripts/extract_s3_nba_features.py) | S3 MP4s, CUDA, and the original ResNet/PCA configuration, including the two PCA files |
| BB3 three-pointer split | [prepare_bb3_three_pointer.py](../scripts/prepare_bb3_three_pointer.py) | Archived BB2 manifest and BB3 labels and features in S3 |
| BB4 field-goal and other event labels | [prepare_basketball_event.py](../scripts/prepare_basketball_event.py) and [prepare_bb4_steal.py](../scripts/prepare_bb4_steal.py) | The frozen BB3 source manifest and label snapshot |
| BB4 training and And-1 experiments | [train_bb4_detector.py](../scripts/train_bb4_detector.py) and [BB4 recipes](../recipes/bb4.json) | Event-specific input manifest, CUDA, and the archived reference checkpoint. TD16-initialized runs also need the TD16 checkpoint. |
| BB2/BB3 and BB3/BB4 common-game comparisons | [evaluate_bb2_bb3_test.py](../scripts/evaluate_bb2_bb3_test.py) and [evaluate_bb3_bb4_test.py](../scripts/evaluate_bb3_bb4_test.py) | Archived checkpoints, manifests, and features in S3 |
| BB4 field-goal held-out evaluation | [evaluate_basketball_test.py](../scripts/evaluate_basketball_test.py) | The trained field-goal checkpoint and its 19-game evaluation manifest in S3 |
| Full-game CPU example | [run_local_detector.py](../scripts/run_local_detector.py) | The included [training](../data/training), [validation](../data/validation), and [test](../data/test) examples |

The historical recipe file records the original launch settings. Archived histories report completed epochs, which can be fewer than the configured limit when training was stopped and the best checkpoint preserved. The full archive, original PCA files, and historical checkpoints are external inputs. The supplied evaluator runs the frozen-threshold benchmark. Exploratory threshold rescoring and downstream highlight filtering are documented as archived observations.

To rerun the pooled field-goal experiment with the archived inputs, set `BASKETBALL_S3_BUCKET` to an archive bucket that contains the original labels and allows writes to a fresh run name.

```sh
python scripts/train_bb4_detector.py bb4-field-goal \
  --manifest /path/to/field-goal/input_manifest.json \
  --workdir /path/to/field-goal-train \
  --reference-bucket basketball-checkpoint-bucket \
  --name bb4-field-goal-rerun

python scripts/evaluate_basketball_test.py \
  --workdir /path/to/field-goal-eval \
  --name bb4-field-goal-rerun
```
