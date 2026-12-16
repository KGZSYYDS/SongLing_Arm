"""Summarize observation latency and prediction-boundary motion from a deployment trace."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def summarize(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    events = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines)-1:
                raise
    chunks = [e for e in events if e['event'] == 'chunk_received']
    activations = [e for e in events if e['event'] == 'trajectory_activated']
    switches = [e for e in events if e['event'] == 'chunk_boundary'] or chunks
    homes = [e for e in events if e['event'] in ('home_requested', 'arm_homed', 'home_completed')]

    def stats(values):
        return dict(count=len(values), median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                    maximum=float(max(values))) if values else dict(count=0)

    arms = {}
    for side in ('left', 'right'):
        commands = [e for e in events if e['event'] == 'command' and e['side'] == side and e['source'] == 'policy']
        boundary = []
        steps = []
        feedback_steps = []
        periods = []
        command_speeds = []
        within_generation_changes = 0
        previous = None
        for event in commands:
            if previous:
                periods.append((event['monotonic']-previous['monotonic'])*1000)
                step = np.asarray(event['command'][:6])-previous['command'][:6]
                step_deg = float(np.rad2deg(np.max(np.abs(step))))
                if periods[-1]>0:command_speeds.append(step_deg/(periods[-1]/1000))
                steps.append(step_deg)
                feedback_steps.append(float(np.rad2deg(np.max(np.abs(
                    np.asarray(event['measured'][:6])-previous['measured'][:6])))))
                if event['generation'] != previous['generation']:
                    pending = np.asarray(previous['command'][:6])-event['measured'][:6]
                    boundary.append(dict(max_target_step_deg=step_deg,
                                         reverses_pending_target_direction=bool(np.dot(step, pending) < 0)))
                elif np.max(np.abs(step)) > 1e-12:
                    within_generation_changes += 1
            previous = event
        arms[side] = dict(commands=len(commands), boundary_switches=len(boundary),
                          **({'interpolated_setpoint_updates':within_generation_changes} if activations else
                             {'target_changes_within_same_generation':within_generation_changes}),
                          feedback_joint_range_deg=(np.rad2deg(np.ptp(
                              np.asarray([e['measured'][:6] for e in commands]),axis=0)).tolist() if commands else []),
                          boundary_target_step_deg=stats([e['max_target_step_deg'] for e in boundary]),
                          boundary_reversals=sum(e['reverses_pending_target_direction'] for e in boundary),
                          all_target_step_deg=stats(steps), feedback_step_deg=stats(feedback_steps),
                          commanded_joint_speed_deg_s=stats(command_speeds),
                          command_period_ms=stats(periods),
                          effective_command_hz=1000/float(np.median(periods)) if periods else None)
    paired={}
    for e in events:
        if e['event']=='command' and e.get('sample_token') is not None:
            paired.setdefault(e['sample_token'],{})[e['side']]=(e['generation'],e['row'])
    pairs=[v for v in paired.values() if len(v)==2]
    return dict(trace=str(path), chunks=len(chunks), homing=homes,
                shared_sample_pairs=len(pairs),shared_sample_mismatches=sum(p['left']!=p['right'] for p in pairs),
                goal_update_period_ms=stats((np.diff([c['monotonic'] for c in chunks])*1000).tolist()),
                execution_strategy='coherent_smoothed_trajectory' if activations else 'directional_waypoint' if any('waypoint' in c for c in chunks) else 'frame_stream',
                trajectory_activations=activations,
                selected_phase_horizon=stats([c['phase_horizon'] for c in chunks if 'phase_horizon' in c]),
                observation_age_ms=stats([c['observation_age_ms'] for c in chunks]),
                skipped_prefix_rows=stats([c['skipped_prefix_rows'] for c in chunks]),
                raw_switch_jump_deg=stats([c['raw_switch_jump_deg'] for c in switches if c['raw_switch_jump_deg'] is not None]),
                blended_switch_jump_deg=stats([c['blended_switch_jump_deg'] for c in switches if c['blended_switch_jump_deg'] is not None]),
                arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', nargs='?', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'policies/openpi/reports/action_timing_latest.json')
    args = parser.parse_args()
    path = args.trace or Path((ROOT/'.work/live-inference/latest_log.txt').read_text(encoding='utf-8')).with_suffix('.actions.jsonl')
    report = summarize(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
