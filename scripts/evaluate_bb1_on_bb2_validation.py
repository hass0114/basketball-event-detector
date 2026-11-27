"""Evaluate frozen BB1 against BB2 on the same 34 validation games, without tuning."""
import hashlib
import json
import os
import sys
from pathlib import Path

import boto3
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path('/tmp/bb2-three-pointer')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_lock import gpu_inference_lock
from src.td17_model import TouchdownBoundaryTransformer, frame_targets, decode_intervals, event_metrics
from basketball_windows import Windows


def main():
    s3 = boto3.client('s3')
    bucket = os.environ["BASKETBALL_S3_BUCKET"]
    prefix = 'training/models/basketball/'
    output = ROOT / 'bb1_on_bb2_validation'
    output.mkdir(exist_ok=True)

    def read(name, file):
        return json.loads(s3.get_object(Bucket=bucket, Key=prefix + name + '/' + file)['Body'].read())

    names = ['bb1-three-pointer', 'bb2-three-pointer']
    manifests = {name: read(name, 'dataset_manifest.json') for name in names}
    reports = {name: read(name, 'report.json') for name in names}
    ids = manifests[names[1]]['split']['val_game_ids']
    entries = {g['id']: g for g in manifests[names[1]]['games']}
    assert len(ids) == 34
    for name in names:
        assert not set(ids) & set(manifests[name]['split']['train_game_ids'])
    old_entries = {g['id']: g for g in manifests[names[0]]['games']}
    nba = manifests[names[0]]['split']['val_game_ids']
    assert len(nba) == 18 and set(nba) <= set(ids)
    ncaa = [gid for gid in ids if gid not in nba]
    assert len(ncaa) == 16
    for gid in nba:
        assert entries[gid]['label_semantic_sha256'] == old_entries[gid]['label_semantic_sha256']
        assert entries[gid]['feature_sha256'] == old_entries[gid]['feature_sha256']
    checkpoint = output / 'bb1-three-pointer.pt'
    key = prefix + 'bb1-three-pointer.pt'
    s3.download_file(bucket, key, str(checkpoint))
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert checksum == s3.head_object(Bucket=bucket, Key=key)['Metadata']['sha256']
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    threshold = float(saved['decoding_threshold'])
    assert threshold == reports[names[0]]['val_metrics']['best']['threshold']
    games = {}
    for gid in ids:
        entry = entries[gid]
        path = ROOT / 'data' / (gid + '.npy')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['feature_sha256']
        features = np.load(path, mmap_mode='r', allow_pickle=False)
        assert features.shape == (entry['rows'], 512) and features.dtype == np.float32
        stamps = np.arange(len(features), dtype=np.float64) / 2
        targets, mask = frame_targets(stamps, entry['intervals'], [], sigma_sec=1.)
        starts = np.unique(np.r_[np.arange(0, len(features)-49, saved['config']['stride']), len(features)-50])
        games[gid] = dict(features=features, stamps=stamps, targets=targets, mask=mask,
                          starts=starts, intervals=entry['intervals'])
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.035)
    torch.backends.cuda.matmul.allow_tf32 = False
    with gpu_inference_lock():
        model = TouchdownBoundaryTransformer(**saved['model_args'])
        model.load_state_dict(saved['model_state_dict'], strict=True)
        model.to('cuda').eval()
    loader = DataLoader(Windows(games, ids), batch_size=saved['config']['microbatch_size'], num_workers=0)
    sums = {gid: np.zeros((len(games[gid]['stamps']), 3), dtype=np.float64) for gid in ids}
    weights = {gid: np.zeros(len(games[gid]['stamps']), dtype=np.float64) for gid in ids}
    taper = np.maximum(.1, np.hanning(52)[1:-1])
    sample = 0
    print('Running BB1 inference on all 34 games at its frozen threshold: ' + str(threshold), flush=True)
    with torch.no_grad():
        for x, _, _ in loader:
            with gpu_inference_lock():
                probabilities = model(x.to('cuda')).sigmoid().cpu().numpy()
                torch.cuda.synchronize()
            for p, (gid, start) in zip(probabilities, loader.dataset.samples[sample:sample+len(x)]):
                sums[gid][start:start+50] += p*taper[:, None]
                weights[gid][start:start+50] += taper
            sample += len(x)
    predictions = {}
    for gid in ids:
        probs = (sums[gid]/weights[gid].clip(min=1e-9)[:, None]).astype(np.float32)
        predictions[gid] = decode_intervals(games[gid]['stamps'], probs, weights[gid] > 0,
                                            threshold, saved['config']['boundary_refinement_radius_sec'])
    all_predictions = {names[0]: predictions, names[1]: read(names[1], 'best_validation_events.json')}
    results = {}
    for name in names:
        sections = {}
        for section, subset in [('all_34', ids), ('nba_18', nba), ('ncaa_16', ncaa)]:
            truths = {gid: entries[gid]['intervals'] for gid in subset}
            sections[section] = dict(games=len(subset), true_events=sum(map(len, truths.values())),
                **event_metrics({gid: all_predictions[name][gid] for gid in subset}, truths, .5))
        results[name] = dict(best_epoch=reports[name]['best_epoch'],
            frozen_threshold=reports[name]['val_metrics']['best']['threshold'], sections=sections)
    for name, section in [(names[0], 'nba_18'), (names[1], 'all_34')]:
        expected = reports[name]['val_metrics']['best']
        for key in ['tp', 'fp', 'fn', 'f1']:
            assert abs(results[name]['sections'][section][key]-expected[key]) < 1e-10, (name,key)
    report = dict(scope='BB2 validation set: 18 NBA + 16 NCAA games; not an untouched test set',
        no_retraining=True, no_threshold_tuning=True, no_training_overlap=True,
        bb1_checkpoint_sha256=checksum, game_ids=ids, models=results)
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'bb1_predictions.json').write_text(json.dumps(predictions,indent=2)+'\n')
    for filename in ['comparison.json','bb1_predictions.json']:
        s3.upload_file(str(output/filename), bucket, prefix+'bb2-three-pointer/evaluations/bb1-on-bb2-validation/'+filename)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
