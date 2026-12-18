"""Validate every sample and every referenced JPEG; derive explicit future-state labels."""
import argparse
from contextlib import closing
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


def _task_starts(task, n, episode_id):
    if isinstance(task, str):
        return [(0, task)]
    if not isinstance(task, list) or not task:
        raise ValueError(f'Invalid task description: {episode_id}')
    starts = []
    for item in task:
        if not isinstance(item, dict):
            raise ValueError(f'Invalid task entry: {episode_id}')
        start, prompt = item.get('start_frame'), item.get('task')
        if type(start) is not int or start >= n or (starts and start <= starts[-1][0]):
            raise ValueError(f'Invalid task start_frame: {episode_id}: {start}')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f'Empty task description: {episode_id}:{start}')
        starts.append((start, prompt.strip()))
    if starts[0][0] != 0:
        raise ValueError(f'First task must start at frame 0: {episode_id}')
    return starts


def prepare(
    source,
    output,
    tasks,
    allow_placeholder=False,
    default_task='',
    report_path=None,
    *,
    action_source='future_feedback',
    action_shift_frames=None,
    task_id='',
    overwrite=False,
    max_gap_ms=70.0,
    min_unique_fps=25.0,
):
    if action_source not in {'targets', 'future_feedback'}:
        raise ValueError(f'Unsupported action_source: {action_source}')
    shift = (0 if action_source == 'targets' else 1) if action_shift_frames is None else int(action_shift_frames)
    if shift < 0:
        raise ValueError(f'Invalid action_shift_frames: {shift}')

    existing_manifest = output / 'manifest.json'
    if existing_manifest.is_file() and not overwrite:
        prev = json.loads(existing_manifest.read_text(encoding='utf-8'))
        prev_task = str(prev.get('task_id', ''))
        prev_src = str(prev.get('action_source', ''))
        if (task_id and prev_task and prev_task != task_id) or (prev_src and prev_src != action_source):
            raise FileExistsError(
                f'Output directory already contains a different dataset '
                f'(task_id={prev_task!r}, action_source={prev_src!r}); use --overwrite or a new output dir: {output}'
            )

    output.mkdir(parents=True, exist_ok=True)
    episodes, reports = [], []
    output_paths = set()
    fallback_task = default_task.strip() or tasks.get('_default', '')
    if isinstance(fallback_task, str):
        fallback_task = fallback_task.strip()
    for path in sorted(source.glob('episode-*.sqlite3')):
        task = tasks.get(path.stem, '')
        if isinstance(task, str):
            task = task.strip() or fallback_task
        placeholder = task == ''
        if placeholder and not allow_placeholder:
            raise ValueError(f'Missing task description: {path.stem}')
        if placeholder:
            task = 'SMOKE TEST ONLY: perform the demonstrated manipulation.'
        with closing(connect(path)) as db:
            integrity = db.execute('PRAGMA integrity_check').fetchone()
            if not integrity or integrity[0] != 'ok':
                raise ValueError(f'SQLite integrity_check failed: {path.name}: {integrity}')
            metadata = json.loads(db.execute('SELECT value FROM metadata').fetchone()[0])
            if metadata.get('mock'):
                raise ValueError('Mock episode is not real training data')
            rows = db.execute('SELECT idx,timestamp,value FROM samples ORDER BY idx').fetchall()
            if len(rows) != metadata['frames'] or len(rows) < max(2, shift + 1):
                raise ValueError('Invalid episode length')
            starts = _task_starts(task, len(rows) - shift, path.stem)
            states, target_vecs, stamps, sequences = [], [], [], []
            skews, target_valid, checked = [], 0, set()
            cam_unique_ids = {cam: set() for cam in CAMERAS}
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
                    uid = frame.get('device_number')
                    cam_unique_ids[cam].add(int(uid if uid is not None else frame['number']))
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
                    t_vec = vector(sample['targets'])
                    for side in ('left', 'right'):
                        t_arm = sample['targets'][side]
                        if t_arm.get('gripper_set_zero'):
                            raise ValueError(f'Gripper set_zero event on {side} target')
                        for kind in ('joint', 'gripper'):
                            t_time = t_arm.get(kind + '_time')
                            if t_time is None:
                                raise ValueError(f'Missing {side} target {kind}_time')
                            tol = metadata['max_gripper_skew_ms'] if kind == 'gripper' else metadata['max_skew_ms']
                            if t_arm.get(kind + '_held'):
                                # 零阶保持目标允许早于当前锚点，但不可超前于锚点 + 容差
                                if (float(t_time) - timestamp) * 1000 > tol + 0.01:
                                    raise ValueError(f'Held target {side} {kind} ahead of anchor')
                            else:
                                t_skew = abs(float(t_time) - timestamp) * 1000
                                if t_skew > tol + 0.01:
                                    raise ValueError(f'Target {side} {kind} outside sync tolerance ({t_skew:.2f}ms)')
                    target_vecs.append(t_vec)
                    target_valid += 1
                except (ValueError, TypeError, KeyError) as exc:
                    if action_source == 'targets':
                        raise ValueError(f'Invalid/missing targets in {path.name}:{idx}: {exc}') from exc
        states = np.stack(states)
        stamps = np.asarray(stamps)
        dt = np.diff(stamps)
        max_gap_s = float(max_gap_ms) / 1000.0
        if not np.isfinite(stamps).all() or not (dt > 0).all() or dt.max() > max_gap_s:
            raise ValueError(f'Nonmonotonic timestamp or >{max_gap_ms:g}ms gap ({dt.max()*1000:.1f}ms): split/recollect episode')
        duration_s = float(stamps[-1] - stamps[0])
        camera_unique_fps = {
            cam: (len(cam_unique_ids[cam]) - 1) / duration_s if duration_s > 0 and len(cam_unique_ids[cam]) >= 2 else 0.0
            for cam in CAMERAS
        }
        if min_unique_fps > 0 and duration_s >= 0.5:
            for cam, ufps in camera_unique_fps.items():
                if ufps < min_unique_fps:
                    raise ValueError(
                        f'Camera {cam} unique FPS {ufps:.2f} below {min_unique_fps:.1f} in {path.name}'
                    )

        actions_all = np.stack(target_vecs) if action_source == 'targets' else states
        n = len(states) - shift
        if n <= 0:
            raise ValueError(f'Episode too short after shift={shift}: {path.name}')
        state_out = states[:n]
        action_out = actions_all[shift:shift + n]
        stamp_out = stamps[:n]
        seq_out = np.asarray(sequences[:n], np.int64)

        # Split aligned pairs so the action horizon pads at each instruction boundary.
        digest = _sha256(path)
        for part, (start, prompt) in enumerate(starts):
            stop = starts[part + 1][0] if part + 1 < len(starts) else n
            episode_id = path.stem if len(starts) == 1 else f'{path.stem}.part{part + 1:02d}'
            array_path = output / (episode_id + '.npz')
            if array_path in output_paths:
                raise ValueError(f'Duplicate episode output: {array_path.name}')
            output_paths.add(array_path)
            np.savez_compressed(array_path, state=state_out[start:stop], action=action_out[start:stop],
                                timestamp=stamp_out[start:stop], image_seq=seq_out[start:stop])
            episodes.append({'id':episode_id, 'source':os.path.relpath(path, output).replace('\\','/'),
                             'sha256':digest, 'arrays':array_path.name, 'arrays_sha256':_sha256(array_path),
                             'task':prompt, 'placeholder_task':placeholder})
        reports.append({'id':path.stem, 'source_frames':len(rows), 'training_frames':n,
                        'decoded_unique_images':len(checked), 'complete_targets':target_valid,
                        'max_skew_ms':max(skews), 'fps_observed':float(1/np.median(dt)),
                        'camera_unique_fps':{cam: round(val, 2) for cam, val in camera_unique_fps.items()},
                        'max_frame_gap_ms':float(dt.max()*1000),
                        'state_min':state_out.min(0).tolist(), 'state_max':state_out.max(0).tolist(),
                        'action_min':action_out.min(0).tolist(), 'action_max':action_out.max(0).tolist()})
    if not episodes:
        raise ValueError(f'No episodes in {source}')
    manifest = {'version':2, 'task_id':task_id or output.name, 'action_source':action_source,
                'action_shift_frames':shift, 'action_mode':'absolute_joint',
                'smoke_only':any(ep['placeholder_task'] for ep in episodes),
                'joint_unit':'radian', 'gripper_unit':'meter', 'fps':30, 'action_horizon':50,
                'order':'left_joint_1..6,left_gripper,right_joint_1..6,right_gripper', 'episodes':episodes}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    report = {'status':'passed', 'task_id':manifest['task_id'],
              'action_source':action_source, 'action_shift_frames':shift,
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
    p.add_argument('--tasks',type=Path)
    p.add_argument('--task-id',type=str,default=os.environ.get('PIPER_TASK_ID', ''))
    p.add_argument('--action-source',choices=['targets', 'future_feedback'],default='future_feedback')
    p.add_argument('--action-shift-frames',type=int,default=None)
    p.add_argument('--max-gap-ms',type=float,default=70.0)
    p.add_argument('--min-unique-fps',type=float,default=25.0)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--default-task',type=str,default='')
    p.add_argument('--allow-placeholder',action='store_true')
    p.add_argument('--report',type=Path,default=None)
    a=p.parse_args()
    if a.tasks is None:
        local_tasks = a.source / 'tasks.json'
        a.tasks = local_tasks if local_tasks.is_file() else ROOT / 'configs/tasks.json'
    tasks = json.loads(a.tasks.read_text(encoding='utf-8-sig')) if a.tasks.is_file() else {}
    if not isinstance(tasks, dict):
        raise ValueError(f'Invalid tasks mapping: {a.tasks}')
    prepare(
        a.source.resolve(),
        a.output.resolve(),
        tasks,
        a.allow_placeholder,
        default_task=a.default_task,
        report_path=a.report,
        action_source=a.action_source,
        action_shift_frames=a.action_shift_frames,
        task_id=a.task_id,
        overwrite=a.overwrite,
        max_gap_ms=a.max_gap_ms,
        min_unique_fps=a.min_unique_fps,
    )
