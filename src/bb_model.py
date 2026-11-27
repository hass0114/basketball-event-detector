"""Framewise basketball event localization with independently supervised boundary heads."""
import math
import numpy as np
import torch
from torch import nn


class TouchdownBoundaryTransformer(nn.Module):
    def __init__(self, feat_dim=512, d_model=256, nhead=4, num_layers=4,
                 dropout=.1, window_size=50):
        super().__init__()
        self.input_proj = nn.Linear(feat_dim, d_model)
        pe = torch.zeros(window_size, d_model)
        position = torch.arange(window_size, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.pe_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4,
                                          dropout, activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout),
                                  nn.Linear(d_model, d_model // 2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model // 2, 3))

    def forward(self, features):
        hidden = self.pe_dropout(self.input_proj(features) + self.pe[:, :features.shape[1]])
        return self.head(self.transformer(hidden))  # [batch, frame, touchdown/start/end]


def frame_targets(stamps, intervals, uncertain, sigma_sec=1.):
    """Raw occupancy intervals; Gaussian boundary targets on the original timebase."""
    targets = np.zeros((len(stamps), 3), dtype=np.float32)
    mask = np.ones(len(stamps), dtype=np.float32)
    for item in uncertain:
        a = item.get("clip_source_start_sec", item.get("start_sec"))
        b = item.get("clip_source_end_sec", item.get("end_sec"))
        if a is not None and b is not None:
            mask[(stamps >= a) & (stamps < b)] = 0
    for item in intervals:
        a, b = float(item["start_sec"]), float(item["end_sec"])
        targets[(stamps >= a) & (stamps < b), 0] = 1
        for channel, boundary in [(1, a), (2, b)]:
            # A missing recording boundary is not a synthetic training target.
            if np.min(np.abs(stamps - boundary)) <= .75:
                values = np.exp(-.5 * ((stamps - boundary) / sigma_sec) ** 2)
                values[np.abs(stamps - boundary) > 3 * sigma_sec] = 0
                targets[:, channel] = np.maximum(targets[:, channel], values)
    mask[targets.max(axis=1) > 0] = 1
    return targets, mask


def decode_intervals(stamps, probabilities, coverage, threshold=.5, boundary_radius=4.):
    """Decode occupancy runs; refine both ends using learned boundary peaks."""
    active = (probabilities[:, 0] >= threshold) & coverage
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1] & (np.diff(stamps) <= .75)])
    ends = np.flatnonzero(active & ~np.r_[active[1:] & (np.diff(stamps) <= .75), False])
    decoded = []
    for lo, hi in zip(starts, ends):
        if hi - lo + 1 < 2:
            continue
        a, b = float(stamps[lo]), float(stamps[hi] + .5)
        choices = []
        for t, channel in [(a, 1), (b, 2)]:
            indices = np.flatnonzero(coverage & (np.abs(stamps - t) <= boundary_radius))
            choices.append(float(stamps[indices[np.argmax(probabilities[indices, channel])]]) if len(indices) else t)
        refined_a, refined_b = choices
        if refined_b <= refined_a:
            continue
        decoded.append(dict(start_sec=refined_a, end_sec=refined_b,
                            confidence=float(probabilities[lo:hi + 1, 0].mean()),
                            start_confidence=float(probabilities[np.argmin(abs(stamps-refined_a)), 1]),
                            end_confidence=float(probabilities[np.argmin(abs(stamps-refined_b)), 2])))
    # Several fragmented occupancy runs can resolve to the same boundary pair.
    unique = {}
    for item in decoded:
        key = (item["start_sec"], item["end_sec"])
        if key not in unique or item["confidence"] > unique[key]["confidence"]:
            unique[key] = item
    return sorted(unique.values(), key=lambda x: x["start_sec"])


def event_metrics(predictions, truths, iou_threshold=.3):
    tp = fp = fn = 0
    start_errors, end_errors, overlaps = [], [], []
    for gid, truth in truths.items():
        pred = predictions.get(gid, [])
        pairs = []
        for i, p in enumerate(pred):
            for j, t in enumerate(truth):
                intersection = max(0., min(p["end_sec"], t["end_sec"]) - max(p["start_sec"], t["start_sec"]))
                union = max(p["end_sec"], t["end_sec"]) - min(p["start_sec"], t["start_sec"])
                iou = intersection / max(union, 1e-9)
                if iou >= iou_threshold:
                    pairs.append((iou, i, j))
        used_p, used_t = set(), set()
        for iou, i, j in sorted(pairs, reverse=True):
            if i in used_p or j in used_t:
                continue
            used_p.add(i); used_t.add(j)
            start_errors.append(pred[i]["start_sec"] - truth[j]["start_sec"])
            end_errors.append(pred[i]["end_sec"] - truth[j]["end_sec"])
            overlaps.append(iou)
        tp += len(used_p); fp += len(pred) - len(used_p); fn += len(truth) - len(used_t)
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    result = dict(iou_threshold=iou_threshold, tp=tp, fp=fp, fn=fn, precision=precision,
                  recall=recall, f1=2*precision*recall/max(1e-9, precision+recall),
                  matched_mean_iou=float(np.mean(overlaps)) if overlaps else None)
    for key, errors in [("start", start_errors), ("end", end_errors)]:
        absolute = np.abs(errors)
        result.update({key+"_mae_sec": float(np.mean(absolute)) if len(errors) else None,
                       key+"_median_error_sec": float(np.median(absolute)) if len(errors) else None,
                       key+"_p90_error_sec": float(np.percentile(absolute, 90)) if len(errors) else None,
                       key+"_bias_sec": float(np.mean(errors)) if len(errors) else None})
    return result
