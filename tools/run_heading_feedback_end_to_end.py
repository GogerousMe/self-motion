"""Paired full spiking-model feedback ablations with identical replayed V1 input."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from mstd.calibration import file_sha256, inspect_stimulus
from mstd.heading_feedback import feedback_variants
from mstd.model import load_model_config
from mstd.simulation import simulate
from mstd.v1_recording import dump_json, raw_info
from run_mt_spatial_controls import register_run


def summarize(folder, warmup):
    report = json.loads((folder/'model_report.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (folder/'estimates.jsonl').read_text(encoding='utf-8').splitlines()]
    if not 0 <= warmup < len(rows):
        raise ValueError('warmup must leave evaluation frames')
    stable = rows[warmup:]
    meta = json.loads((folder/'monitors/mt_exc_rates/metadata.json').read_text(encoding='utf-8'))
    rates = np.memmap(folder/'monitors/mt_exc_rates/values.f32', mode='r', dtype='<f4', shape=tuple(meta['shape']))
    try:
        mean_rate = float(rates[warmup:].mean())
    finally:
        rates._mmap.close()
    result = dict(complete=report['complete'], frames=report['frames'], wall_seconds=report['wall_seconds'],
                  evaluation_frames=len(stable), accepted_frames=sum(row['bearing_valid'] for row in stable),
                  geometry_valid_frames=sum(row['valid'] for row in stable), mean_mt_exc_hz=mean_rate,
                  mt_activity_sha256=file_sha256(folder/'monitors/mt_readout_activity/values.f32'),
                  estimates_sha256=file_sha256(folder/'estimates.jsonl'))
    path = folder/'monitors/heading_feedback_ticks/metadata.json'
    if path.is_file():
        info = json.loads(path.read_text(encoding='utf-8'))
        ticks = np.memmap(path.parent/info['file'], mode='r', dtype='<f4', shape=tuple(info['shape']))
        fields = info['fields']
        start = round(warmup*report['model']['frame_interval_s']*1000/info['dt_ms'])
        try:
            result.update(raw_valid_tick_fraction=float(ticks[start:,fields.index('raw_valid')].mean()),
                          gate_tick_fraction=float(ticks[start:,fields.index('gate')].mean()),
                          generated_max=float(ticks[:,fields.index('generated_max')].max()),
                          feedback_conductance_max=float(ticks[:,fields.index('conductance_max')].max()))
        finally:
            ticks._mmap.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/model_python_spiking_feedback32_v01.json')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--stimulus', type=Path)
    source.add_argument('--v1-recording', type=Path)
    parser.add_argument('--frame-ms', type=float, required=True)
    parser.add_argument('--intrinsics', type=Path)
    parser.add_argument('--backend', choices=['numpy','torch'], default='torch')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--warmup-frames', type=int, default=20)
    parser.add_argument('--mt-branches', nargs='+', choices=['baseline','spatial_only'], default=['baseline','spatial_only'])
    parser.add_argument('--variants', nargs='+', choices=list(feedback_variants()),
                        default=['off','zero_gain','population_g001','population_hold100'])
    parser.add_argument('--parent-run-id', action='append', default=[])
    parser.add_argument('--stimulus-id', action='append', default=[])
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.warmup_frames < 0 or (args.max_frames is not None and args.max_frames <= args.warmup_frames):
        parser.error('max-frames must leave frames after warmup')
    if len(set(args.variants)) != len(args.variants) or len(set(args.mt_branches)) != len(args.mt_branches):
        parser.error('duplicate variants or MT branches')
    if 'off' not in args.variants:
        parser.error('include off as the paired reference')
    names = ['off', *[name for name in args.variants if name != 'off']]
    variants = feedback_variants()
    base = load_model_config(args.config)
    base.update(backend=args.backend, device=args.device, mt_backend='python_spiking', mt_radius=0,
                frame_ms=args.frame_ms, max_frames=args.max_frames)
    base['spiking'].update(substeps=32, seed=43)
    base['mt_competition']['enabled'] = False
    base['mstd_validity']['mode'] = 'geometry_support'
    if args.intrinsics:
        base['intrinsics'] = json.loads(args.intrinsics.read_text(encoding='utf-8-sig'))
    plan = dict(input_path=str(args.stimulus or args.v1_recording), input_kind='stimulus_dat' if args.stimulus else 'v1_recording',
                frame_ms=args.frame_ms, max_frames=args.max_frames, warmup_frames=args.warmup_frames,
                mt_branches=args.mt_branches, variants={name:asdict(variants[name]) for name in names},
                backend=args.backend, device=args.device, seed=43, substeps=32,
                command=[sys.executable,*sys.argv])
    if args.plan_only:
        print(json.dumps(plan,indent=2)); return
    source_path = (args.stimulus or args.v1_recording).resolve()
    source_file = source_path if args.stimulus else source_path/'rates.f32'
    source_hash = file_sha256(source_file)
    info = inspect_stimulus(source_path) if args.stimulus else raw_info(source_path)
    frames = min(info['frames'],args.max_frames) if args.max_frames else info['frames']
    if frames <= args.warmup_frames:
        raise ValueError('input must leave frames after warmup')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    device = 'cuda' if args.device.startswith('cuda') else 'cpu'
    rid = f"{stamp}__heading_feedback_image_{info['width']}x{info['height']}_f{frames:06d}__py_spike_{device}__s0043__r01"
    output = ROOT/'experiments/validation'/rid
    output.mkdir(parents=True,exist_ok=False)
    dump_json(output/'plan.json',plan)
    sources = ['src/mstd/heading_feedback.py','src/mstd/model.py','src/mstd/monitors.py','src/mstd/tensor_pipeline.py',
               'src/mstd/validity.py','src/mstd/v1.py','src/mstd/spiking_mt.py','src/mstd/mt_circuit.py','src/mstd/neural.py',
               'tools/run_heading_feedback_end_to_end.py']
    artifact = dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='running',
                    parent_run_ids=args.parent_run_id,stimulus_ids=args.stimulus_id,
                    input_paths=[str(source_path)],input_sha256=source_hash,
                    source_hashes={path:file_sha256(ROOT/path) for path in sources},
                    notes='Paired causal feedback into spiking MT; identical V1 replay, seed43/substeps32, competition disabled.')
    summaries = []
    replay = args.v1_recording.resolve() if args.v1_recording else None
    v1_hash = source_hash if args.v1_recording else None
    try:
        for branch in args.mt_branches:
            reference = None
            for name in names:
                settings = deepcopy(base)
                first = replay is None
                folder = output/branch/name
                settings.update(input=dict(kind='stimulus_dat' if first else 'v1_recording',path=str(source_path if first else replay)),
                                output=str(folder),heading_feedback=asdict(variants[name]))
                settings['layers'].update(v1=first, mt=True, mstd=True)
                settings['mt_spatial']['enabled'] = branch == 'spatial_only'
                settings['monitors'].update(v1=first,mt_projection=True,mt_normalization=True,mstd=True,
                    heading_feedback=True,spikes=False,neural_state=False,every_n_frames=1)
                report = simulate(settings)
                if first:
                    replay = folder/'monitors/v1'
                current_hash = file_sha256(replay/'rates.f32')
                if v1_hash is None: v1_hash = current_hash
                if current_hash != v1_hash: raise AssertionError('V1 replay changed during ablation')
                if not first and report['input']['input_sha256'] != v1_hash:
                    raise AssertionError('model read a different V1 recording')
                metrics = summarize(folder,args.warmup_frames)
                if name == 'off': reference = metrics
                if name == 'zero_gain':
                    identical = all(metrics[key] == reference[key] for key in ('mt_activity_sha256','estimates_sha256'))
                    metrics['zero_gain_exact_identity'] = identical
                    if not identical: raise AssertionError('zero feedback gain changed MT/MSTd outputs')
                child = {**artifact,'id':rid+'__'+branch+'__'+name,'status':'completed','parent_run_ids':[rid],
                         'v1_recording_sha256':v1_hash,'feedback_variant':name,'mt_branch':branch}
                register_run(folder,child)
                summaries.append(dict(mt_branch=branch,variant=name,**metrics))
                dump_json(output/'summary.json',summaries)
                print('COMPLETE',branch,name,flush=True)
        artifact.update(status='completed',v1_recording_sha256=v1_hash)
    except BaseException:
        artifact['status']='failed'; raise
    finally:
        register_run(output,artifact)
    print('OUTPUT',output.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__': main()
