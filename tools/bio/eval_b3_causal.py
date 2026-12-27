"""Phase B3 strictly causal online evaluation on AirSim road090 (ZERO future frames).

Evaluates every model strictly at real wall-clock output frame t (using ONLY
frames <= t, 0 ms future wait) across all 13 sequences (t >= 32, 2061 frames),
directly exposing the real-time latency cost of centered 416 ms lookahead
windows vs strictly causal Gamma-steerable V1 + causal Adelson-Bergen quadrature.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE_ROOT / 'src'))
sys.path.insert(0, str(WORKTREE_ROOT / 'tools' / 'bio'))

from archive_bridge import (
    CASES,
    load_road090_bundle,
    load_road090_gray_clips,
    sha256_file,
)
from eval_b1_v1_mt import score_yaw
from mstd.bio.causal_v1 import CausalMotionEnergyV1, CausalV1Config
from mstd.bio.mt_to_mstd import MSTdConfig, MSTdPopulation
from mstd.bio.v1_quadrature import QuadratureV1, QuadratureV1Config
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def extract_causal_clip_bundle(
    gray_clips: Dict[str, np.ndarray],
    points_160: np.ndarray,
    rows_causal: np.ndarray,
    causal_v1_cfg: CausalV1Config,
    qv1: QuadratureV1,
    causal_quad_tau: float,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], float]:
    """Run strictly causal V1 + strictly causal QuadratureV1 across all 13 clips."""
    cv1 = CausalMotionEnergyV1(80, 24, causal_v1_cfg)
    rates_list, D_list, C_list, A_list = [], [], [], []
    for i, case in enumerate(CASES):
        out_frames = rows_causal[rows_causal[:, 0] == i, 1]
        r_c = cv1.process_clip_sites(gray_clips[case], points_160, out_frames, step=4, half_scale=True)
        d_c, c_c, a_c = qv1.extract_clip_coincidence(
            gray_clips[case], points_160, out_frames, step=4, half_scale=True,
            causal=True, causal_tau_steps=causal_quad_tau,
        )
        rates_list.append(r_c)
        D_list.append(d_c)
        C_list.append(c_c)
        A_list.append(a_c)
    return (
        np.concatenate(rates_list, axis=0),
        (np.concatenate(D_list, axis=0), np.concatenate(C_list, axis=0), np.concatenate(A_list, axis=0)),
        cv1.group_delay_steps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase B3 strictly causal road090 evaluation.')
    parser.add_argument('--archive-root', default=None)
    parser.add_argument('--no-verify-hash', action='store_true')
    args = parser.parse_args()

    bundle = load_road090_bundle(args.archive_root, verify_hashes=not args.no_verify_hash)
    gray_clips = load_road090_gray_clips(args.archive_root, verify_hashes=not args.no_verify_hash)

    rows_full = bundle['frame']  # (2269, 2), frames 16..N-17
    points = bundle['centers']
    gt_full = bundle['omega_gt']
    k_160 = bundle['k_160']

    # Common strictly causal real-time evaluation set: frames t >= 32 (has full 8*4=32 frame past history, 0 future wait!)
    keep = rows_full[:, 1] >= 32
    rows_rt = rows_full[keep]
    gt_rt = gt_full[keep]

    # Map real-time frame t -> centered output available at real time t (center frame t - 16, i.e. 416 ms delayed!)
    row_to_idx = {(int(ci), int(fr)): idx for idx, (ci, fr) in enumerate(rows_full)}
    shifted_idx = np.array([row_to_idx[(int(ci), int(fr) - 16)] for ci, fr in rows_rt], dtype=np.int64)

    summary_rows: List[Dict[str, object]] = []
    saved_yaws: Dict[str, np.ndarray] = dict(frame=rows_rt, omega_gt=gt_rt)

    # Real-time shifted 4.10.5 baseline (honest online latency including its 416 ms future window wait!)
    if 'baseline_4105_yaw' in bundle:
        y_4105_rt = bundle['baseline_4105_yaw'][shifted_idx]
        saved_yaws['ref_4105_realtime_416ms_lag'] = y_4105_rt
        row = score_yaw('ref_4105_realtime_416ms_lag', y_4105_rt, gt_rt, rows_rt)
        row['group_delay_ms'] = 416.0
        summary_rows.append(row)
        print(
            f"{row['model']:28s} | MAE={row['all_mae']:.4f} | FA(0/20/30)={row['fa_static']}/{row['fa_20']}/{row['fa_30']} "
            f"| hits={row['mixed_hits']}/{int(np.isin(rows_rt[:,0],[7,8,9,10]).sum())} "
            f"| 30L={row['mae_30_left']:.3f} 30R={row['mae_30_right']:.3f} | pure={row['pure_mae']:.3f} "
            f"| RT_ret={row['ret101_ms']}/{row['ret201_ms']}ms (lag=416ms)",
            flush=True,
        )

    # Also include B2 centered multi-heading model evaluated honestly at real-time (416 ms lag)!
    b2_dir = sorted((WORKTREE_ROOT / 'outputs/comparisons/airsim').glob('*__road090__bio_b2__v01'))[-1]
    with np.load(b2_dir / 'readouts.npz') as f:
        if 'b2_2x2_dual12_multihead_yaw' in f.files:
            y_b2_rt = f['b2_2x2_dual12_multihead_yaw'][shifted_idx]
            saved_yaws['b2_centered_realtime_416ms_lag'] = y_b2_rt
            row = score_yaw('b2_centered_realtime_416ms_lag', y_b2_rt, gt_rt, rows_rt)
            row['group_delay_ms'] = 416.0
            summary_rows.append(row)
            print(
                f"{row['model']:28s} | MAE={row['all_mae']:.4f} | FA(0/20/30)={row['fa_static']}/{row['fa_20']}/{row['fa_30']} "
                f"| hits={row['mixed_hits']}/{int(np.isin(rows_rt[:,0],[7,8,9,10]).sum())} "
                f"| 30L={row['mae_30_left']:.3f} 30R={row['mae_30_right']:.3f} | pure={row['pure_mae']:.3f} "
                f"| RT_ret={row['ret101_ms']}/{row['ret201_ms']}ms (lag=416ms)",
                flush=True,
            )

    qv1 = QuadratureV1(QuadratureV1Config())
    multi_h = tuple(float(h) for h in range(-6, 7, 1))
    mstd_shunt_mh = MSTdConfig(
        dynamics='shunting', tau_ms=340.0, heading_angles_deg=multi_h, heading_prior_sigma_deg=4.0,
        baseline_inhibition=0.85, shunting_gain=2.5, shunting_recurrent=0.35, shunting_inhibition=1.8,
        shunting_half_sat=0.35,
    )
    mstd_leaky = MSTdConfig(dynamics='leaky')

    causal_specs = [
        ('b3_causal_g3_energy_mh', CausalV1Config(gamma_order=3, gamma_tau_steps=0.75), 1.5, 0.0, mstd_shunt_mh),
        ('b3_causal_g3_dual12_leaky', CausalV1Config(gamma_order=3, gamma_tau_steps=0.75), 1.5, 0.12, mstd_leaky),
        ('b3_causal_g3_dual12_mh', CausalV1Config(gamma_order=3, gamma_tau_steps=0.75), 1.5, 0.12, mstd_shunt_mh),
        ('b3_causal_g2_fast_dual15_mh', CausalV1Config(gamma_order=2, gamma_tau_steps=0.65), 1.2, 0.15, mstd_shunt_mh),
    ]

    v1_cache = {}
    mstd_cache = {}
    for name, cv1_cfg, q_tau, gq, mstd_cfg in causal_specs:
        v1_key = (cv1_cfg, q_tau)
        if v1_key not in v1_cache:
            print(f'Running strictly causal V1 {cv1_cfg.gamma_order}/{cv1_cfg.gamma_tau_steps} (0 future frames)...', flush=True)
            v1_cache[v1_key] = extract_causal_clip_bundle(gray_clips, points, rows_rt, cv1_cfg, qv1, q_tau)
        r_causal, q_dca, gd_steps = v1_cache[v1_key]

        mt_cfg = MTConfig(
            pooling_mode='subunit_2x2', fi_kappa=300.0, norm_power=2.0,
            subunit_sigma=10.0, opponent_weight=0.30, slow_prior=0.001, quadrature_gain=gq,
        )
        mt = FeedforwardMT(mt_cfg)
        syn = qv1.build_mt_synapses(mt.lattice.velocities) if gq > 0 else None
        mt_pop = mt.forward(r_causal, quadrature=q_dca if gq > 0 else None, quad_synapses=syn, chunk_size=256)

        if mstd_cfg not in mstd_cache:
            mstd_cache[mstd_cfg] = MSTdPopulation(points, k_160, mt.lattice.velocities, config=mstd_cfg)
        mstd = mstd_cache[mstd_cfg]
        drv = mstd.instantaneous_drive(mt_pop)
        act = mstd.integrate_sequence(drv, rows_rt)
        yaw, _ = mstd.decode_yaw(act)
        saved_yaws[name] = yaw
        row = score_yaw(name, yaw, gt_rt, rows_rt)
        row['group_delay_ms'] = round(gd_steps * 104.0, 1)
        summary_rows.append(row)
        print(
            f"{name:28s} | MAE={row['all_mae']:.4f} | FA(0/20/30)={row['fa_static']}/{row['fa_20']}/{row['fa_30']} "
            f"| hits={row['mixed_hits']}/{int(np.isin(rows_rt[:,0],[7,8,9,10]).sum())} "
            f"| 30L={row['mae_30_left']:.3f} 30R={row['mae_30_right']:.3f} | pure={row['pure_mae']:.3f} "
            f"| RT_ret={row['ret101_ms']}/{row['ret201_ms']}ms (gd={row['group_delay_ms']}ms)",
            flush=True,
        )

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__road090__bio_b3_causal__v01'
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    np.savez_compressed(out_dir / 'readouts.npz', **saved_yaws)
    (out_dir / 'config.json').write_text(
        json.dumps(dict(stage='Phase B3 Strictly Causal Online V1->MT->MSTd', n_frames=int(len(rows_rt)),
                        future_wait_ms=0, hashes=bundle['hashes'], numpy=np.__version__),
                   ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    checksums = {p.name: sha256_file(p) for p in out_dir.iterdir() if p.is_file() and p.name != 'checksums.json'}
    (out_dir / 'checksums.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\nSaved Phase B3 causal comparison to:', out_dir)


if __name__ == '__main__':
    main()
