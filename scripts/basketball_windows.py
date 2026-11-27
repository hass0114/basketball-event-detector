"""Windowing, loss, and evaluation shared by the basketball training recipes."""

import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.bb_model import decode_intervals, event_metrics

def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def scores(probabilities, targets, threshold):
    predicted = probabilities >= threshold
    truth = targets.astype(bool)
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    tn = int((~predicted & ~truth).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return dict(
        threshold=threshold, precision=precision, recall=recall,
        f1=2 * precision * recall / max(1e-12, precision + recall),
        acc=(tp + tn) / len(targets), tp=tp, fp=fp, fn=fn, tn=tn,
    )


def average_precision(probabilities, targets):
    order = np.argsort(-probabilities, kind="stable")
    truth = targets[order]
    tp = np.cumsum(truth)
    sorted_probabilities = probabilities[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_probabilities) != 0), len(probabilities) - 1]
    recall = tp[ends] / max(1, truth.sum())
    precision = tp[ends] / (ends + 1)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


class Windows(Dataset):
    def __init__(self, games, ids, window_size=50):
        self.games = games
        self.window_size = window_size
        self.samples = [(gid, int(start)) for gid in ids for start in games[gid]["starts"]]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        gid, start = self.samples[index]
        game = self.games[gid]
        return tuple(torch.from_numpy(np.array(game[key][start:start+self.window_size], dtype=np.float32))
                     for key in ("features", "targets", "mask"))


def loss_function(logits, targets, mask, positive_weights):
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=positive_weights, reduction="none")
    channel_weights = logits.new_tensor([1., .5, .5])
    return (loss * mask[..., None] * channel_weights).sum() / (mask.sum().clamp(min=1) * channel_weights.sum())


@torch.no_grad()
def evaluate(model, loader, games, ids, device, positive_weights, iou_threshold=.5, *,
             thresholds=(.2, .35, .5, .65, .8)):
    assert 0 < iou_threshold <= 1
    model.eval()
    sums = {gid: np.zeros((len(games[gid]["stamps"]), 3), dtype=np.float64) for gid in ids}
    weights = {gid: np.zeros(len(games[gid]["stamps"]), dtype=np.float64) for gid in ids}
    window_size = loader.dataset.window_size
    taper = np.maximum(.1, np.hanning(window_size + 2)[1:-1])
    loss_total = 0.; sample = 0
    for x, y, mask in loader:
        logits = model(x.to(device))
        loss_total += loss_function(logits, y.to(device), mask.to(device), positive_weights).item() * len(x)
        probabilities = logits.sigmoid().cpu().numpy()
        for p, (gid, start) in zip(probabilities, loader.dataset.samples[sample:sample+len(x)]):
            sums[gid][start:start+window_size] += p * taper[:, None]
            weights[gid][start:start+window_size] += taper
        sample += len(x)
    probabilities = {gid: (sums[gid] / weights[gid].clip(min=1e-9)[:, None]).astype(np.float32) for gid in ids}
    coverage = {gid: (weights[gid] > 0) & (games[gid]["mask"] > 0) for gid in ids}
    frame_p = np.concatenate([probabilities[gid][coverage[gid], 0] for gid in ids])
    frame_y = np.concatenate([games[gid]["targets"][coverage[gid], 0] for gid in ids])
    truth = {gid: games[gid]["intervals"] for gid in ids}
    threshold_metrics = []
    decoded = {}
    for threshold in thresholds:
        pred = {gid: decode_intervals(games[gid]["stamps"], probabilities[gid], coverage[gid], threshold) for gid in ids}
        threshold_metrics.append(dict(threshold=threshold, **event_metrics(pred, truth, iou_threshold),
                                      metrics_iou_03=event_metrics(pred, truth, .3),
                                      metrics_iou_05=event_metrics(pred, truth, .5)))
        decoded[threshold] = pred
    best = max(threshold_metrics, key=lambda r: (r["f1"], r["recall"], -abs(r["threshold"]-.5)))
    return dict(loss=loss_total/len(loader.dataset), best=best, threshold_metrics=threshold_metrics,
                frame_metrics=scores(frame_p, frame_y, best["threshold"]),
                frame_average_precision=average_precision(frame_p, frame_y)), probabilities, decoded[best["threshold"]]
