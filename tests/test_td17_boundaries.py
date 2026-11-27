import numpy as np
from src.td17_model import frame_targets, decode_intervals, event_metrics


def test_training_interval_is_not_expanded_to_a_window():
    stamps = np.arange(100) / 2
    target, mask = frame_targets(stamps, [{"start_sec": 10, "end_sec": 17}], [])
    assert np.array_equal(np.flatnonzero(target[:, 0]), np.arange(20, 34))
    assert target[20, 1] == 1 and target[34, 2] == 1
    assert mask.min() == 1


def test_unknown_candidates_are_masked_but_verified_frames_survive():
    stamps = np.arange(100) / 2
    targets, mask = frame_targets(stamps, [{"start_sec": 10, "end_sec": 17}],
                                  [{"clip_source_start_sec": 5, "clip_source_end_sec": 25}])
    assert mask[10] == 0 and mask[20] == 1 and mask[60] == 1
    assert targets[10, 0] == 0


def test_decoder_uses_learned_boundaries_and_variable_duration():
    stamps = np.arange(100) / 2
    truth = [{"start_sec": 10, "end_sec": 17}, {"start_sec": 30, "end_sec": 34}]
    targets, mask = frame_targets(stamps, truth, [])
    predictions = decode_intervals(stamps, targets, mask.astype(bool), .5)
    assert [(p["start_sec"], p["end_sec"]) for p in predictions] == [(10, 17), (30, 34)]
    metrics = event_metrics({"game": predictions}, {"game": truth}, .5)
    assert metrics["f1"] == 1
    assert metrics["start_mae_sec"] == metrics["end_mae_sec"] == 0


def test_boundary_missing_from_feature_timebase_has_no_synthetic_target():
    stamps = np.r_[np.arange(20)/2, 20+np.arange(20)/2]
    targets, _ = frame_targets(stamps, [{"start_sec": 15, "end_sec": 23}], [])
    assert targets[:, 1].max() == 0
    assert targets[:, 2].max() == 1


def test_duplicate_detections_count_as_false_positives():
    event = {"start_sec": 10, "end_sec": 17}
    metrics = event_metrics({"game": [event, event]}, {"game": [event]}, .5)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 0)
    assert metrics["precision"] == .5 and metrics["recall"] == 1
