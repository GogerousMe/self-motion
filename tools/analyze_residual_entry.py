"""Verify a completed paired normal-entry run and save heading curves."""
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mstd.calibration import file_sha256
from mstd.learned_readout import UNITS
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run
from run_residual_entry_controls import load, read_rows, resolve


def verify(run):
    if not load(run / 'completion.json')['complete']:
        raise ValueError('incomplete paired run')
    artifact = load(run / 'artifact.json')
    if artifact['status'] != 'completed':
        raise ValueError('paired artifact not completed')
    plan = load(run / 'plan.json')
    verified = []
    for c in plan['cases']:
        if file_sha256(resolve(c['stimulus'])) != c['sha256']:
            raise ValueError('stimulus changed')
        folders = [run / c['id'] / b for b in ('baseline', 'candidate')]
        reports = [load(f / 'model_report.json') for f in folders]
        if not all(r['complete'] and r['frames'] == c['frames'] for r in reports):
            raise ValueError('incomplete branch report')
        if len({load(f / 'artifact.json')['v1_recording_sha256'] for f in folders}) != 1:
            raise AssertionError('paired V1 checksum differs')
        for key in ('mstd_dynamics', 'mstd_validity', 'mstd_readout', 'intrinsics_px'):
            if reports[0]['model'][key] != reports[1]['model'][key]:
                raise AssertionError('paired MSTd settings differ')
        branch_vectors = []
        synthesis_error = 0.
        for f, r in zip(folders, reports):
            settings = load(f / 'model_config.json')['mt_direction_readout']
            for key in ('model', 'gate'):
                if file_sha256(f / 'readout_artifacts' / (key + '.json')) != settings[key + '_sha256']:
                    raise AssertionError('frozen weight snapshot changed')
            arrays = {}
            for name in ('mt_vectors', 'mt_normalization', 'mstd_activity', 'mstd_scores'):
                p = f / 'monitors' / name
                m = load(p / 'metadata.json')
                if not m['complete'] or m['shape'][0] != c['frames'] or (p / 'values.f32').stat().st_size != int(np.prod(m['shape'])) * 4:
                    raise ValueError('native monitor completeness/shape mismatch')
                a = np.fromfile(p / 'values.f32', dtype='<f4').reshape(m['shape'])
                if not np.isfinite(a).all():
                    raise ValueError('nonfinite native monitor')
                arrays[name] = a
                if name.startswith('mt_') and m['units'] != 'dimensionless':
                    raise ValueError('continuous evidence must not be labeled Hz')
            synthesis_error = max(synthesis_error, float(np.max(np.abs(np.einsum('tdyx,dc->tcyx', arrays['mt_normalization'], UNITS) - arrays['mt_vectors']))))
            branch_vectors.append(arrays['mt_vectors'])
            rows = read_rows(f / 'estimates.jsonl')
            if len(rows) != c['frames'] or any(not row['bearing_valid'] and row['alpha_x_deg'] is not None for row in rows):
                raise ValueError('invalid formal bearing must remain null')
        amplitude_error = float(np.max(np.abs(np.linalg.norm(branch_vectors[0], axis=1) - np.linalg.norm(branch_vectors[1], axis=1))))
        if amplitude_error > 2e-6 or synthesis_error > 2e-6:
            raise AssertionError('field synthesis/amplitude preservation failed')
        verified.append(dict(case=c['id'], amplitude_max_delta=amplitude_error, synthesis_max_delta=synthesis_error,
                             input_sha256=c['sha256'], complete_frames=c['frames']))
    return dict(passed=True, cases=verified, snapshot_weights_verified=True, identical_mstd=True,
                invalid_output_is_null=True, no_spike_rate_claim=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True)
    args = ap.parse_args()
    run = resolve(args.run)
    check = verify(run)
    plan = load(run / 'plan.json')
    summaries = load(run / 'summary.json')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]
    out = ROOT / 'outputs/comparisons/localization' / f'{stamp}__residual_entry_heading__v01'
    out.mkdir(parents=True, exist_ok=False)
    dump_json(out / 'verification.json', check)
    dump_json(out / 'metrics.json', summaries)
    shutil.copy2(run / 'REPORT.md', out / 'REPORT.md')
    shutil.copy2(__file__, out / 'analysis_source.py')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(baseline='#5187b2', candidate='#209d76')
    images = []
    for c in plan['cases']:
        folder = run / c['id']
        rows = {b: read_rows(folder / b / 'estimates.jsonl') for b in colors}
        truth = load(folder / 'scoring_truth.json')['truth_heading_deg']
        x = np.arange(c['frames'])
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
        for b, color in colors.items():
            formal = np.array([r['alpha_x_deg'] if r['bearing_valid'] else np.nan for r in rows[b]])
            candidate = np.array([r['candidate_alpha_x_deg'] for r in rows[b]])
            axes[0].plot(x, formal, '.-', color=color, label=b + ' PUBLISHED')
            axes[1].plot(x, candidate, '.-', color=color, label=b + ' pre-gate candidate')
            if truth is not None:
                axes[2].plot(x, np.abs(candidate - truth), color=color, label=b + ' candidate absolute error')
            else:
                axes[2].step(x, np.isfinite(formal), color=color, where='mid', label=b + ' false publication')
        if truth is not None:
            for ax in axes[:2]:
                ax.plot(x, truth, color='#bd941b', linewidth=2, label='GT translation heading')
            axes[2].plot(x, np.abs(truth), '--', color='#bd941b', label='constant 0 deg error')
        for ax in axes:
            ax.axvspan(-.5, c['warmup_frames'] - .5, color='gray', alpha=.15, label='warmup (excluded)')
            ax.set_xlim(-.5, c['frames'] - .5)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8, loc='upper right')
        axes[0].set_ylabel('Published heading / deg')
        axes[1].set_ylabel('Candidate heading / deg')
        axes[2].set_ylabel('Absolute error / deg' if truth is not None else 'False publication')
        axes[2].set_xlabel('Processed input frame (GT at same index; no fitted shift)')
        fig.suptitle(c['id'] + ': frozen normal-entry heads; invalid published output is a gap, not zero')
        filename=c['id'] + '__heading.png'
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)
        images.append(filename)
    report = out / 'REPORT.md'
    report.write_text(report.read_text(encoding='utf-8') + '\n\n' + '\n\n'.join(f'![{n}]({n})' for n in images) + '\n', encoding='utf-8')
    register_run(out, dict(schema='mstd-artifact-v1', id=out.name, kind='comparison', status='completed',
        parent_run_ids=[run.name], stimulus_ids=[Path(c['stimulus']).parent.name for c in plan['cases']],
        input_paths=[run.relative_to(ROOT).as_posix()], input_sha256=file_sha256(run / 'summary.json'),
        notes='Normal-entry paired continuous heading curves and completeness/amplitude/synthesis verification; no tuning or automatic pass claim.'))
    print('OUTPUT', out.relative_to(ROOT).as_posix(), flush=True)


if __name__ == '__main__':
    main()
