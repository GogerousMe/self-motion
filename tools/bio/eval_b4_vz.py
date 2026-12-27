"""Phase B4 paired evaluation on AirSim road090: Depth/Disparity-Modulated MSTd Vz.

Replaces planar_motion_v01.py's 64-equation linear regression and 7-round IRLS
with a single-pass feedforward short-branch MT population -> depth-modulated
MSTd forward-speed (Vz) population (Roy & Wurtz 1990; Nadler et al. 2008).

Uses the exact same 2269 centers and archived Metric3D depth as 4.10.5, and
receives lateral yaw from our own Phase B2 multi-heading Shunting MSTd.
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
    load_road090_metric3d_depth,
    sha256_file,
)
from mstd.bio.depth_mstd_vz import DepthMSTdVzConfig, DepthModulatedMSTdVz
from mstd.bio.v1_quadrature import QuadratureV1, QuadratureV1Config
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def extract_short_quadrature(
    gray_clips: Dict[str, np.ndarray],
    points_160: np.ndarray,
    rows: np.ndarray,
    qv1: QuadratureV1,
    *,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    D_list, C_list, A_list = [], [], []
    for i, case in enumerate(CASES):
        c_idx = rows[rows[:, 0] == i, 1]
        d_c, c_c, a_c = qv1.extract_clip_coincidence(
            gray_clips[case], points_160, c_idx, step=1, half_scale=False, causal=causal
        )
        D_list.append(d_c)
        C_list.append(c_c)
        A_list.append(a_c)
    return (
        np.concatenate(D_list, axis=0),
        np.concatenate(C_list, axis=0),
        np.concatenate(A_list, axis=0),
    )


def score_vz(name: str, vz: np.ndarray, gt: np.ndarray, rows: np.ndarray) -> Dict[str, object]:
    ci = rows[:, 0]
    t = rows[:, 1]
    err = vz - gt
    pure = np.isin(ci, [5, 6])
    ss_all = ci == 11
    return dict(
        model=name,
        all_mae=float(np.abs(err).mean()),
        all_bias=float(err.mean()),
        all_p95=float(np.percentile(np.abs(err), 95)),
        static_mae=float(np.abs(err[ci == 0]).mean()),
        pure_turn_mae=float(np.abs(err[pure]).mean()),
        straight_30_mae=float(np.abs(err[ci == 4]).mean()),
        turn_30_left_mae=float(np.abs(err[ci == 9]).mean()),
        turn_30_right_mae=float(np.abs(err[ci == 10]).mean()),
        start_stop_mae=float(np.abs(err[ss_all]).mean()),
        ss_before=float(np.abs(err[ss_all & (t >= 16) & (t < 40)]).mean()),
        ss_accel=float(np.abs(err[ss_all & (t >= 40) & (t < 140)]).mean()),
        ss_cruise=float(np.abs(err[ss_all & (t >= 140) & (t < 180)]).mean()),
        ss_decel=float(np.abs(err[ss_all & (t >= 180) & (t < 280)]).mean()),
        ss_after=float(np.abs(err[ss_all & (t >= 280) & (t < 305)]).mean()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase B4 depth-modulated MSTd Vz evaluation.')
    parser.add_argument('--archive-root', default=None)
    parser.add_argument('--no-verify-hash', action='store_true')
    args = parser.parse_args()

    bundle = load_road090_bundle(args.archive_root, load_short_rates=True, verify_hashes=not args.no_verify_hash)
    gray_clips = load_road090_gray_clips(args.archive_root, verify_hashes=not args.no_verify_hash)
    rows = bundle['frame']
    points = bundle['centers']
    vz_gt = bundle['vz_gt']
    k_160 = bundle['k_160']
    short_rates = bundle['short_rates']
    depth_m, depth_hash = load_road090_metric3d_depth(points, args.archive_root, verify_hashes=not args.no_verify_hash)

    # Load our pure biological Phase B2 yaw readout as lateral MSTd yaw coupling!
    b2_dir = sorted((WORKTREE_ROOT / 'outputs/comparisons/airsim').glob('*__road090__bio_b2__v01'))[-1]
    with np.load(b2_dir / 'readouts.npz') as f:
        bio_yaw = f['b2_2x2_dual12_multihead_yaw']

    print('Extracting short-branch (160x48, 26 ms) Adelson-Bergen quadrature coincidences...', flush=True)
    qv1 = QuadratureV1(QuadratureV1Config())
    short_quad = extract_short_quadrature(gray_clips, points, rows, qv1, causal=False)

    # Short-branch MT velocity lattice (uniform [-1.6, 1.6] step 0.16 + outer rings up to 4.8 px/step)
    # Speed-band envelope (0.75 px/step) keeps narrowband lambda=4.2px quadrature synapses below aliasing!
    mt_energy_k80 = MTConfig(
        inner_max_px=1.60, inner_grid_n=21, outer_speeds_px=(2.1, 2.8, 3.7, 4.8),
        pooling_mode='subunit_2x2', fi_kappa=80.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.25, slow_prior=0.0002, quadrature_gain=0.0,
    )
    mt_dual_k80 = MTConfig(
        inner_max_px=1.60, inner_grid_n=21, outer_speeds_px=(2.1, 2.8, 3.7, 4.8),
        pooling_mode='subunit_2x2', fi_kappa=80.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.25, slow_prior=0.0002,
        quadrature_gain=0.10, quadrature_speed_sigma_px=0.75,
    )
    mt_dual_k120 = MTConfig(
        inner_max_px=1.60, inner_grid_n=21, outer_speeds_px=(2.1, 2.8, 3.7, 4.8),
        pooling_mode='subunit_2x2', fi_kappa=120.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.25, slow_prior=0.0002,
        quadrature_gain=0.10, quadrature_speed_sigma_px=0.75,
    )

    summary_rows: List[Dict[str, object]] = []
    saved_vz: Dict[str, np.ndarray] = dict(frame=rows, vz_gt=vz_gt)

    # Reference 4.10.5 IRLS baselines
    if 'baseline_4105_vz' in bundle:
        summary_rows.append(score_vz('ref_4105_peer_full_IRLS', bundle['baseline_4105_vz'], vz_gt, rows))
        r0 = summary_rows[-1]
        print(f"{r0['model']:26s} | MAE={r0['all_mae']:.4f} | bias={r0['all_bias']:+.4f} | P95={r0['all_p95']:.3f} | 30S={r0['straight_30_mae']:.3f} 30L={r0['turn_30_left_mae']:.3f} 30R={r0['turn_30_right_mae']:.3f} | SS={r0['start_stop_mae']:.3f} | pure={r0['pure_turn_mae']:.3f}", flush=True)

    # Evaluate pure biological DepthModulatedMSTdVz variants (ZERO IRLS, ZERO np.linalg.lstsq!)
    mt_cache = {}
    variants = [
        ('b4_energy_k80_instant', mt_energy_k80, DepthMSTdVzConfig(dynamics='instant', sigma_px_step=0.14)),
        ('b4_energy_k80_leaky52', mt_energy_k80, DepthMSTdVzConfig(dynamics='leaky', tau_ms=52.0, sigma_px_step=0.14)),
        ('b4_dual_k80_instant', mt_dual_k80, DepthMSTdVzConfig(dynamics='instant', sigma_px_step=0.14)),
        ('b4_dual_k80_leaky52', mt_dual_k80, DepthMSTdVzConfig(dynamics='leaky', tau_ms=52.0, sigma_px_step=0.14)),
        ('b4_dual_k80_shunting', mt_dual_k80, DepthMSTdVzConfig(dynamics='shunting', tau_ms=140.0, sigma_px_step=0.14)),
        ('b4_dual_k120_leaky52', mt_dual_k120, DepthMSTdVzConfig(dynamics='leaky', tau_ms=52.0, sigma_px_step=0.14)),
    ]

    drive_cache = {}
    for name, mt_cfg, vz_cfg in variants:
        if mt_cfg not in mt_cache:
            mt = FeedforwardMT(mt_cfg)
            syn = qv1.build_mt_synapses(mt.lattice.velocities) if mt_cfg.quadrature_gain > 0 else None
            mt_pop = mt.forward(
                short_rates,
                quadrature=short_quad if mt_cfg.quadrature_gain > 0 else None,
                quad_synapses=syn,
                chunk_size=256,
            )
            # Local short-branch MT diagnostic EPE
            pv = mt.diagnostic_population_vector(mt_pop)
            ideal_n = bundle['short_ideal'] * 0.026
            v_mask = bundle['short_valid']
            epe = float(np.linalg.norm(pv[v_mask] - ideal_n[v_mask], axis=-1).mean())
            print(f'  Short MT ({name}): clean EPE = {epe:.4f} native px/step', flush=True)
            mt_cache[mt_cfg] = (mt, mt_pop)
        mt, mt_pop = mt_cache[mt_cfg]

        d_key = (mt_cfg, vz_cfg.sigma_px_step, vz_cfg.leverage_c50)
        vz_net = DepthModulatedMSTdVz(points, k_160, mt.lattice.velocities, dt_s=0.026, config=vz_cfg)
        if d_key not in drive_cache:
            drive_cache[d_key] = vz_net.instantaneous_drive(mt_pop, depth_m, bio_yaw, batch_size=64)
        drv = drive_cache[d_key]
        act = vz_net.integrate_sequence(drv, rows)
        vz_est = vz_net.decode_vz(act)
        saved_vz[name] = vz_est
        r = score_vz(name, vz_est, vz_gt, rows)
        summary_rows.append(r)
        print(
            f"{r['model']:26s} | MAE={r['all_mae']:.4f} | bias={r['all_bias']:+.4f} | P95={r['all_p95']:.3f} "
            f"| 30S={r['straight_30_mae']:.3f} 30L={r['turn_30_left_mae']:.3f} 30R={r['turn_30_right_mae']:.3f} "
            f"| SS={r['start_stop_mae']:.3f} | pure={r['pure_turn_mae']:.3f}",
            flush=True,
        )

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__road090__bio_b4_vz__v01'
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    np.savez_compressed(out_dir / 'readouts.npz', **saved_vz)
    hashes = dict(bundle['hashes'])
    if depth_hash:
        hashes['metric3d_full.npz'] = depth_hash
    (out_dir / 'config.json').write_text(
        json.dumps(dict(stage='Phase B4 Depth-Modulated MSTd Vz (no IRLS)', hashes=hashes,
                        yaw_source=b2_dir.name + ':b2_2x2_dual12_multihead_yaw', numpy=np.__version__),
                   ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    checksums = {p.name: sha256_file(p) for p in out_dir.iterdir() if p.is_file() and p.name != 'checksums.json'}
    (out_dir / 'checksums.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\nSaved Phase B4 Vz comparison to:', out_dir)


if __name__ == '__main__':
    main()
