"""Validate every sample and every referenced JPEG; derive explicit future-state labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import cv2
import numpy as np
from openpi.training.piper_sqlite import CAMERAS, connect, vector

def _sha256(path: Path) -> str:
    with path.open('rb') as f:
        if hasattr(hashlib, 'file_digest'):
            return hashlib.file_digest(f, 'sha256').hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
        return h.hexdigest()


def prepare(source, output, tasks, allow_placeholder=False, default_task='', report_path=None):
    output.mkdir(parents=True, exist_ok=True)
    episodes, reports = [], []
    fallback_task = default_task.strip() or str(tasks.get('_default', '')).strip()
    for path in sorted(source.glob('episode-*.sqlite3')):
        task = str(tasks.get(path.stem, '')).strip() or fallback_task
        placeholder = not bool(task)
        if placeholder and not allow_placeholder:
            raise ValueError(f'Missing task description: {path.stem}')
        if placeholder:
            task = 'SMOKE TEST ONLY: perform the demonstrated manipulation.'
        with connect(path) as db:
            assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            metadata = json.loads(db.execute('SELECT value FROM metadata').fetchone()[0])
            if metadata.get('mock'):
                raise ValueError('Mock episode is not real training data')
            rows = db.execute('SELECT idx,timestamp,value FROM samples ORDER BY idx').fetchall()
            if len(rows) != metadata['frames'] or len(rows) < 2:
                raise ValueError('Invalid episode length')
            states, stamps, sequences = [], [], []
            skews, target_valid, checked = [], 0, set()
            for expected, (idx, timestamp, payload) in enumerate(rows):
                sample = json.loads(payload)
                if idx != expected or not sample['paired'] or sample['missing']:
                    raise ValueError(f'Unpaired/noncontiguous frame: {path.name}:{idx}')
                if abs(timestamp - sample['time']) > 1e-6:
                    raise ValueError('Timestamp disagreement')
                states.append(vector(sample['arms']))
                stamps.append(timestamp)
                seq = []
                for cam in CAMERAS:
                    frame = sample['cameras'][cam]
                    skew = abs(frame['time'] - timestamp) * 1000
                    if skew > metadata['max_skew_ms'] + 0.01:
                        raise ValueError('Camera outside synchronization tolerance')
                    skews.append(skew)
                    seq.append(frame['number'])
                    key = (cam, frame['number'])
                    if key not in checked:
                        row = db.execute('SELECT jpeg FROM images WHERE camera=? AND seq=?', key).fetchone()
                        image = None if row is None else cv2.imdecode(np.frombuffer(row[0], np.uint8), cv2.IMREAD_COLOR)
                        if image is None or image.shape != (metadata['height'], metadata['width'], 3):
                            raise ValueError(f'Corrupt/missing image {key}')
                        checked.add(key)
                for arm in sample['arms'].values():
                    for kind in ('joint', 'gripper'):
                        skew = abs(arm[kind + '_time'] - timestamp) * 1000
                        tolerance = metadata['max_gripper_skew_ms'] if kind == 'gripper' else metadata['max_skew_ms']
                        if skew > tolerance + 0.01:
                            raise ValueError('Arm outside synchronization tolerance')
                        skews.append(skew)
                sequences.append(seq)
                try:
                    vector(sample['targets'])
                    target_valid += 1
                except (ValueError, TypeError, KeyError):
                    pass
        states = np.stack(states)
        stamps = np.asarray(stamps)
        dt = np.diff(stamps)
        if not np.isfinite(stamps).all() or not (dt > 0).all() or dt.max() > 0.1:
            raise ValueError('Nonmonotonic timestamp or >100ms gap: split/recollect episode')
        name = path.stem + '.npz'
        np.savez_compressed(output / name, state=states[:-1], action=states[1:],
                            timestamp=stamps[:-1], image_seq=np.asarray(sequences[:-1], np.int64))
        digest = _sha256(path)
        arrays_digest = _sha256(output/name)
        episodes.append({'id':path.stem, 'source':os.path.relpath(path, output).replace('\\','/'),
                         'sha256':digest, 'arrays':name, 'arrays_sha256':arrays_digest,
                         'task':task, 'placeholder_task':placeholder})
        reports.append({'id':path.stem, 'source_frames':len(rows), 'training_frames':len(states)-1,
                        'decoded_unique_images':len(checked), 'complete_targets':target_valid,
                        'max_skew_ms':max(skews), 'fps_observed':float(1/np.median(dt)),
                        'max_frame_gap_ms':float(dt.max()*1000),
                        'state_min':states.min(0).tolist(), 'state_max':states.max(0).tolist()})
    if not episodes:
        raise ValueError(f'No episodes in {source}')
    manifest = {'version':1, 'action_source':'future_feedback', 'action_shift_frames':1,
                'smoke_only':all(ep['task']=='Perform the demonstrated motion.' for ep in episodes),
                'joint_unit':'radian', 'gripper_unit':'meter', 'fps':30, 'action_horizon':50,
                'order':'left_joint_1..6,left_gripper,right_joint_1..6,right_gripper', 'episodes':episodes}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    report = {'status':'passed', 'action_source':'future_feedback (not recorded command)',
              'smoke_only':manifest['smoke_only'],
              'episodes':reports, 'placeholder_tasks':any(x['placeholder_task'] for x in episodes)}
    target_report = Path(report_path) if report_path is not None else (ROOT/'reports/data_validation.json')
    target_report.parent.mkdir(parents=True, exist_ok=True)
    target_report.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT.parent/'data')
    p.add_argument('--output',type=Path,default=Path(os.environ.get('PIPER_DATASET', str(ROOT/'data/piper_smoke'))))
    p.add_argument('--tasks',type=Path,default=ROOT/'configs/tasks.json')
    p.add_argument('--default-task',type=str,default='')
    p.add_argument('--allow-placeholder',action='store_true')
    a=p.parse_args()
    tasks = json.loads(a.tasks.read_text(encoding='utf-8-sig')) if a.tasks.is_file() else {}
    if not isinstance(tasks, dict):
        raise ValueError(f'Invalid tasks mapping: {a.tasks}')
    prepare(a.source.resolve(),a.output.resolve(),tasks,a.allow_placeholder,default_task=a.default_task)
