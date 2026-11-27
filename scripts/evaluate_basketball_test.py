"""Evaluate a saved basketball detector on its held-out games at a frozen threshold."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import boto3
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_lock import gpu_inference_lock
from src.td17_model import TouchdownBoundaryTransformer, frame_targets, decode_intervals, event_metrics
from basketball_windows import Windows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    started = time.monotonic()
    s3 = boto3.client('s3')
    bucket = os.environ["BASKETBALL_S3_BUCKET"]
    prefix = 'training/models/basketball/' + args.name
    output = args.workdir / 'evaluations/test19'
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'report.json').exists(), 'Evaluation already completed'

    def read(key):
        return json.loads(s3.get_object(Bucket=bucket, Key=key)['Body'].read())

    manifest = read(prefix + '/dataset_manifest.json')
    ids = manifest['split']['test_game_ids']
    assert len(ids) == len(set(ids)) == 19
    fitting_ids = set(manifest['split']['train_game_ids'] + manifest['split']['val_game_ids'])
    assert not set(ids) & fitting_ids
    entries = {g['id']: g for g in manifest['games']}
    for identity in ['feature_sha256', 'leakage_group', 'source_identity']:
        assert not {entries[g][identity] for g in ids} & {entries[g][identity] for g in fitting_ids}
    assert all(entries[g]['league'] == 'ncaa-basketball' for g in ids)
    checkpoint = output / (args.name + '.pt')
    s3.download_file(bucket, prefix + '.pt', str(checkpoint))
    assert sha(checkpoint) == s3.head_object(Bucket=bucket, Key=prefix+'.pt')['Metadata']['sha256']
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['split'] == manifest['split']
    assert saved['event'] == manifest['event']
    config = saved['config']
    threshold = float(saved['decoding_threshold'])
    assert threshold == saved['val_metrics']['best']['threshold']
    window = saved['model_args']['window_size']
    fps = config['fps']
    games = {}
    for gid in ids:
        entry = entries[gid]
        doc = read(entry['labels_key'])
        assert hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest() == entry['label_semantic_sha256']
        path = output / 'data' / (gid + '.npy')
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            s3.download_file(manifest['feature_bucket'], entry['feature_key'], str(path))
        assert sha(path) == entry['feature_sha256']
        features = np.load(path, mmap_mode='r', allow_pickle=False)
        assert features.shape == (entry['rows'], saved['model_args']['feat_dim'])
        assert features.dtype == np.float32 and np.isfinite(features).all()
        stamps = np.arange(len(features), dtype=np.float64) / fps
        targets, mask = frame_targets(stamps, entry['intervals'], [], sigma_sec=config['boundary_target_sigma_sec'])
        starts = np.unique(np.r_[np.arange(0, len(features)-window+1, config['stride']), len(features)-window])
        games[gid] = dict(features=features, stamps=stamps, targets=targets, mask=mask,
                          starts=starts, intervals=entry['intervals'])
    truth = {gid: games[gid]['intervals'] for gid in ids}
    count = sum(map(len, truth.values()))
    print(f'Verified {len(ids)} held-out games and {count} events; frozen threshold {threshold}', flush=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.035)
    torch.backends.cuda.matmul.allow_tf32 = False
    with gpu_inference_lock():
        model = TouchdownBoundaryTransformer(**saved['model_args'])
        model.load_state_dict(saved['model_state_dict'], strict=True)
        model.to('cuda').eval()
    loader = DataLoader(Windows(games, ids, window), batch_size=config['microbatch_size'], num_workers=0)
    sums = {gid: np.zeros((len(games[gid]['stamps']), 3), dtype=np.float64) for gid in ids}
    weights = {gid: np.zeros(len(games[gid]['stamps']), dtype=np.float64) for gid in ids}
    taper = np.maximum(.1, np.hanning(window+2)[1:-1])
    sample = 0
    with torch.inference_mode():
        for batch, (x, _, _) in enumerate(loader, 1):
            with gpu_inference_lock():
                probabilities = model(x.to('cuda')).sigmoid().cpu().numpy()
                torch.cuda.synchronize()
            for p, (gid, start) in zip(probabilities, loader.dataset.samples[sample:sample+len(x)]):
                sums[gid][start:start+window] += p * taper[:, None]
                weights[gid][start:start+window] += taper
            sample += len(x)
            if batch == 1 or batch % 500 == 0:
                print(f'BATCH {batch}/{len(loader)}', flush=True)
    assert sample == len(loader.dataset)
    predictions, frame_predictions = {}, {}
    for gid in ids:
        assert (weights[gid] > 0).all()
        probs = (sums[gid] / weights[gid][:, None]).astype(np.float32)
        assert np.isfinite(probs).all()
        frame_predictions[gid] = probs
        predictions[gid] = decode_intervals(games[gid]['stamps'], probs, weights[gid] > 0,
                                            threshold, config['boundary_refinement_radius_sec'])
    metrics = event_metrics(predictions, truth, .5)
    assert metrics['tp'] + metrics['fn'] == count
    assert metrics['tp'] + metrics['fp'] == sum(map(len, predictions.values()))
    report = dict(name=args.name, event=saved['event'], best_epoch=saved['best_epoch'],
                  frozen_threshold=threshold, checkpoint_sha256=sha(checkpoint),
                  evaluated_at=datetime.now(timezone.utc).isoformat(), test_games=len(ids),
                  test_events=count, game_ids=ids, metrics=metrics,
                  metrics_iou_033=event_metrics(predictions, truth, .33),
                  per_game={gid: event_metrics({gid: predictions[gid]}, {gid: truth[gid]}, .5) for gid in ids},
                  no_retraining=True, no_threshold_tuning=True, no_train_or_validation_overlap=True,
                  labels_manually_verified=False, test_set_previously_evaluated_for_other_detectors=True,
                  elapsed_sec=round(time.monotonic()-started, 1))
    for name, value in [('report.json', report), ('predictions.json', predictions),
                        ('test_manifest.json', {'games': [entries[g] for g in ids]})]:
        (output/name).write_text(json.dumps(value, indent=2)+'\n')
    np.savez_compressed(output/'frame_predictions.npz', **frame_predictions)
    for path in [output/'report.json', output/'predictions.json', output/'test_manifest.json',
                 output/'frame_predictions.npz', Path(__file__)]:
        digest = sha(path)
        checksum = base64.b64encode(bytes.fromhex(digest)).decode()
        key = prefix+'/evaluations/test19/'+path.name
        with path.open('rb') as stream:
            s3.put_object(Bucket=bucket, Key=key, Body=stream, ChecksumSHA256=checksum, Metadata={'sha256':digest})
        head = s3.head_object(Bucket=bucket, Key=key, ChecksumMode='ENABLED')
        assert head['ChecksumSHA256'] == checksum and head['ContentLength'] == path.stat().st_size
    print('COMPLETE '+json.dumps({k:report[k] for k in ['name','best_epoch','frozen_threshold','test_games','test_events','metrics','metrics_iou_033','elapsed_sec']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--name', required=True)
    main(parser.parse_args())
