"""Compare BB3 and BB4 on the same reserved test games at frozen validation thresholds."""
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

ROOT = Path('/tmp/bb4-bb3-recipe-20261020T212531Z')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_lock import gpu_inference_lock
from src.td17_model import TouchdownBoundaryTransformer, frame_targets, decode_intervals, event_metrics
from basketball_windows import Windows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    s3 = boto3.client('s3')
    bucket = os.environ["BASKETBALL_S3_BUCKET"]
    prefix = 'training/models/basketball/'
    output = ROOT / 'evaluations/bb3-vs-bb4-test19'
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'comparison.json').exists(), 'Evaluation already completed'

    def read(key):
        return json.loads(s3.get_object(Bucket=bucket, Key=key)['Body'].read())

    def upload(path):
        checksum = base64.b64encode(bytes.fromhex(sha(path))).decode()
        key = prefix + 'bb4-three-pointer/evaluations/bb3-vs-bb4-test19/' + path.name
        with path.open('rb') as stream:
            s3.put_object(Bucket=bucket, Key=key, Body=stream, ChecksumSHA256=checksum,
                          Metadata={'sha256': sha(path)})
        head = s3.head_object(Bucket=bucket, Key=key, ChecksumMode='ENABLED')
        assert head['ChecksumSHA256'] == checksum and head['ContentLength'] == path.stat().st_size

    names = ['bb3-three-pointer', 'bb4-three-pointer']
    manifests = {name: read(prefix + name + '/dataset_manifest.json') for name in names}
    ids = manifests[names[1]]['split']['test_game_ids']
    assert len(ids) == len(set(ids)) == 19
    entries = {g['id']: g for g in manifests[names[1]]['games']}
    for name, manifest in manifests.items():
        used_ids = set(manifest['split']['train_game_ids'] + manifest['split']['val_game_ids'])
        assert not set(ids) & used_ids, (name, 'Test leakage')
        used_hashes = {g['feature_sha256'] for g in manifest['games'] if g['id'] in used_ids}
        assert not {entries[g]['feature_sha256'] for g in ids} & used_hashes
    prior_entries = {g['id']: g for g in manifests[names[0]]['games']}
    assert ids == manifests[names[0]]['split']['test_game_ids']
    for gid in ids:
        for key in ['feature_sha256', 'label_semantic_sha256', 'intervals']:
            assert entries[gid][key] == prior_entries[gid][key]
    assert all(entries[g]['league'] == 'ncaa-basketball' for g in ids)
    assert sum(len(entries[g]['intervals']) for g in ids) == 316

    checkpoints = {}
    for name in names:
        key = prefix + name + '.pt'
        path = output / (name + '.pt')
        s3.download_file(bucket, key, str(path))
        assert sha(path) == s3.head_object(Bucket=bucket, Key=key)['Metadata']['sha256']
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert not set(ids) & set(saved['split']['train_game_ids'] + saved['split']['val_game_ids'])
        assert saved['event'] == 'THREE_POINTER_MADE'
        reference = read(prefix + name + '/report.json')
        assert saved['decoding_threshold'] == reference['val_metrics']['best']['threshold']
        checkpoints[name] = saved
    a, b = [checkpoints[n] for n in names]
    assert a['model_args'] == b['model_args']
    for key in ['fps', 'stride', 'microbatch_size', 'boundary_refinement_radius_sec', 'boundary_target_sigma_sec']:
        assert a['config'][key] == b['config'][key]

    games = {}
    for gid in ids:
        entry = entries[gid]
        doc = read(entry['labels_key'])
        assert hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest() == entry['label_semantic_sha256']
        path = output / 'data' / (gid + '.npy')
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            s3.download_file(bucket, entry['feature_key'], str(path))
        assert sha(path) == entry['feature_sha256']
        features = np.load(path, mmap_mode='r', allow_pickle=False)
        assert features.shape == (entry['rows'], 512) and features.dtype == np.float32
        assert np.isfinite(features).all()
        stamps = np.arange(len(features), dtype=np.float64) / 2
        targets, mask = frame_targets(stamps, entry['intervals'], [], sigma_sec=a['config']['boundary_target_sigma_sec'])
        starts = np.unique(np.r_[np.arange(0, len(features)-49, a['config']['stride']), len(features)-50])
        games[gid] = dict(features=features, stamps=stamps, targets=targets, mask=mask,
                          starts=starts, intervals=entry['intervals'])
    print('Verified 19 games excluded from training and validation and 316 labeled three-pointers', flush=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.035)
    torch.backends.cuda.matmul.allow_tf32 = False
    truth = {g: games[g]['intervals'] for g in ids}
    results = {}
    for name in names:
        saved = checkpoints[name]
        threshold = float(saved['decoding_threshold'])
        with gpu_inference_lock():
            model = TouchdownBoundaryTransformer(**saved['model_args'])
            model.load_state_dict(saved['model_state_dict'], strict=True)
            model.to('cuda').eval()
        loader = DataLoader(Windows(games, ids), batch_size=saved['config']['microbatch_size'], num_workers=0)
        sums = {gid: np.zeros((len(games[gid]['stamps']), 3), dtype=np.float64) for gid in ids}
        weights = {gid: np.zeros(len(games[gid]['stamps']), dtype=np.float64) for gid in ids}
        taper = np.maximum(.1, np.hanning(52)[1:-1])
        sample = 0
        print(f'Evaluating {name}; frozen threshold {threshold}; {len(loader)} batches', flush=True)
        with torch.no_grad():
            for x, _, _ in loader:
                with gpu_inference_lock():
                    probabilities = model(x.to('cuda')).sigmoid().cpu().numpy()
                    torch.cuda.synchronize()
                for p, (gid, start) in zip(probabilities, loader.dataset.samples[sample:sample+len(x)]):
                    sums[gid][start:start+50] += p*taper[:, None]
                    weights[gid][start:start+50] += taper
                sample += len(x)
        assert sample == len(loader.dataset)
        predictions, frame_predictions = {}, {}
        for gid in ids:
            assert (weights[gid] > 0).all()
            probs = (sums[gid]/weights[gid][:, None]).astype(np.float32)
            assert np.isfinite(probs).all()
            frame_predictions[gid] = probs
            predictions[gid] = decode_intervals(games[gid]['stamps'], probs, weights[gid] > 0,
                                                 threshold, saved['config']['boundary_refinement_radius_sec'])
        metrics = event_metrics(predictions, truth, .5)
        assert metrics['tp'] + metrics['fn'] == 316
        assert metrics['tp'] + metrics['fp'] == sum(map(len, predictions.values()))
        results[name] = dict(best_epoch=saved['best_epoch'], frozen_threshold=threshold,
                             checkpoint_sha256=sha(output / (name + '.pt')), **metrics,
                             metrics_iou_033=event_metrics(predictions, truth, .33),
                             per_game={g: event_metrics({g: predictions[g]}, {g: truth[g]}, .5) for g in ids})
        (output / (name + '_predictions.json')).write_text(json.dumps(predictions, indent=2)+'\n')
        np.savez_compressed(output / (name + '_frame_predictions.npz'), **frame_predictions)
        print(name, json.dumps(metrics), flush=True)
        with gpu_inference_lock():
            del model
            torch.cuda.empty_cache()

    prior = read(prefix + 'bb3-three-pointer/evaluations/bb2-vs-bb3-test19/comparison.json')['models']['bb3-three-pointer']
    for key in ['tp', 'fp', 'fn', 'f1']:
        assert abs(results['bb3-three-pointer'][key] - prior[key]) < 1e-12, 'BB3 baseline reproduction failed: ' + key
    report = dict(test_set_previously_evaluated=True, evaluated_at=datetime.now(timezone.utc).isoformat(), scope='Frozen BB3 test split: 19 NCAA games, 316 Gemini-labeled made three-pointers',
                  no_retraining=True, no_threshold_tuning=True, no_train_or_validation_overlap=True,
                  labels_manually_verified=False, test_evaluated=True, game_ids=ids,
                  models=results, f1_difference_percentage_points=100*(results[names[1]]['f1']-results[names[0]]['f1']),
                  elapsed_sec=round(time.monotonic()-started, 1))
    (output / 'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    (output / 'test_manifest.json').write_text(json.dumps(dict(games=[entries[g] for g in ids]), indent=2)+'\n')
    for path in sorted(output.iterdir()):
        if path.suffix in ('.json', '.npz'):
            upload(path)
    upload(Path(__file__))
    print('COMPLETE', json.dumps({name: {k:results[name][k] for k in ['f1','precision','recall','tp','fp','fn']} for name in names}), flush=True)


if __name__ == '__main__':
    main()
