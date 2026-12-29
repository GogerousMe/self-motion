"""Phase B7 evaluation: Pure Brain-Inspired Forward-Speed (Vz) Upgrade on AirSim road090 & road180.

Four first-principles neurobiological upgrades over Phase B6 (zero linear regression,
zero 7-round IRLS, zero empirical scale calibration, zero ground-truth leakage):
  B7.1 Continuous 3D Hermite-Gaussian V1 simple-cell receptive fields G^(0..3) (Young 1987;
       Simoncelli & Heeger 1998) eliminating discrete finite-difference sin(omega) speed warp.
  B7.2 Exact Simoncelli-Heeger (1998) unit-normal velocity-plane normalization in MT
       (w_err / (u^2 + v^2 + 1)) eliminating noise-induced inward speed shrinkage.
  B7.3 Smooth ventral / lower-visual-field retinotopic magnification (Previc 1990;
       Matthis et al. 2018) emphasizing stable ground-plane expansion over noisy sky/canopy.
  B7.4 Discrepancy-gated adaptive conductance MSTd integration (Grossberg 1973; Rao & Ballard 1999)
       combining steady-cruise smoothness with low-lag ramp tracking, plus 3-seed cortical
       minicolumn-20 Izhikevich spiking verification.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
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
    load_road180_bundle,
    load_road180_gray_clips,
    load_road180_metric3d_depth,
    sha256_file,
)
from eval_b4_vz import score_vz
from mstd.bio.depth_mstd_vz import DepthMSTdVzConfig, DepthModulatedMSTdVz
from mstd.bio.retinotopic_v1 import extract_hermite_v1_sites, retinotopic_grid
from mstd.bio.spiking_mstd import SpikingMSTdConfig, SpikingPopulationLayer
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig

SEEDS = (42, 137, 2026)


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def _load_frozen_b6_yaw(road: str) -> tuple[np.ndarray, str]:
    pattern = f'*__{road}__bio_b6_dense__v01'
    matches = sorted((WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim').glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f'Frozen Phase B6 yaw archive not found for {road} (expected {pattern}). '
            f'Run tools/bio/eval_b6_dense.py --road {road} first.'
        )
    b6_dir = matches[-1]
    with np.load(b6_dir / 'readouts.npz') as f:
        return f['b6_128_p4_leaky'].astype(np.float64), b6_dir.name


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase B7 Hermite-Gaussian V1 + Unit-Normal MT + Ventral 2D MSTd Vz.')
    parser.add_argument('--road', choices=('road090', 'road180'), default='road090')
    parser.add_argument('--archive-root', default=None)
    parser.add_argument('--no-verify-hash', action='store_true')
    parser.add_argument('--rows', type=int, default=8)
    parser.add_argument('--cols', type=int, default=16)
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.road == 'road090':
        bundle = load_road090_bundle(args.archive_root, verify_hashes=not args.no_verify_hash)
        gray_clips = load_road090_gray_clips(args.archive_root, verify_hashes=not args.no_verify_hash)
        depth_loader = load_road090_metric3d_depth
    else:
        bundle = load_road180_bundle(args.archive_root, verify_hashes=not args.no_verify_hash)
        gray_clips = load_road180_gray_clips(args.archive_root, verify_hashes=not args.no_verify_hash)
        depth_loader = load_road180_metric3d_depth

    rows = bundle['frame']
    gt_vz = bundle['vz_gt']
    k_160 = bundle['k_160']
    bio_yaw, b6_yaw_source = _load_frozen_b6_yaw(args.road)

    # Retinotopic 128-column grid extending into clean lower-visual-field ground plane (y=14..41).
    pts = retinotopic_grid(args.rows, args.cols, x_bounds=(12, 147), y_bounds=(14, 41))
    n_sites = len(pts)
    depth_dense, depth_hash = depth_loader(pts, args.archive_root, verify_hashes=not args.no_verify_hash)
    print(f'Phase B7 [{args.road}] Hermite-Gaussian V1 + Unit-Normal MT ({args.rows}x{args.cols}={n_sites} cols, yaw from {b6_yaw_source})', flush=True)

    # B7.2: Uniform fine MT velocity lattice (step 0.093 px/step) + exact Simoncelli-Heeger unit-normal plane!
    mt_b7 = FeedforwardMT(MTConfig(
        inner_max_px=1.40, inner_grid_n=31,
        outer_speeds_px=(1.85, 2.45, 3.30), outer_dirs=20,
        pooling_mode='subunit_2x2', fi_kappa=95.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.25, slow_prior=0.0,
        quadrature_gain=0.0, lateral_sharpen_power=2.0,
        unit_normal_plane=True,
    ))
    vz_headings = (-4.0, -2.0, 0.0, 2.0, 4.0)

    # Compute BOTH uniform and ventral-magnified 2D anisotropic drives in one pass over V1+MT.
    vz_net_unif = DepthModulatedMSTdVz(
        pts, k_160, mt_b7.lattice.velocities, dt_s=0.026,
        config=DepthMSTdVzConfig(
            dynamics='leaky', tau_ms=52.0, heading_angles_deg=vz_headings,
            sigma_px_step=0.18, sigma_v_px_step=0.08, leverage_c50=0.02,
            ventral_base_weight=1.0,
        ),
    )
    vz_net_vent = DepthModulatedMSTdVz(
        pts, k_160, mt_b7.lattice.velocities, dt_s=0.026,
        config=DepthMSTdVzConfig(
            dynamics='leaky', tau_ms=52.0, heading_angles_deg=vz_headings,
            sigma_px_step=0.18, sigma_v_px_step=0.08, leverage_c50=0.02,
            ventral_base_weight=0.20, ventral_transition_px=4.0, ventral_center_offset_px=1.5,
        ),
    )

    drv_unif_list, drv_vent_list = [], []
    print(f'Streaming B7 Hermite-Gaussian V1 (sigma=1.50, R=6) + Unit-Normal MT ({mt_b7.lattice.num_neurons} cells/col)...', flush=True)
    for i, case in enumerate(CASES):
        mask = rows[:, 0] == i
        c_idx = rows[mask, 1]
        r_clip = extract_hermite_v1_sites(gray_clips[case], pts, c_idx, step=1, sigma=1.50, radius=6)
        pop_s = mt_b7.forward(r_clip, chunk_size=256)
        drv_unif_list.append(vz_net_unif.instantaneous_drive(pop_s, depth_dense[mask], bio_yaw[mask], batch_size=32))
        drv_vent_list.append(vz_net_vent.instantaneous_drive(pop_s, depth_dense[mask], bio_yaw[mask], batch_size=32))
        print(f'  clip {i+1:2d}/13 ({case}) [{time.perf_counter()-t_start:.0f}s]', flush=True)

    drv_unif = np.concatenate(drv_unif_list, axis=0)
    drv_vent = np.concatenate(drv_vent_list, axis=0)

    saved: Dict[str, np.ndarray] = dict(
        frame=rows, vz_gt=gt_vz, bio_yaw=bio_yaw, points=pts,
        drv_vz2d_unif=drv_unif.astype(np.float32),
        drv_vz2d_vent=drv_vent.astype(np.float32),
    )
    vz_rows: List[Dict[str, object]] = []
    if 'baseline_4105_vz' in bundle:
        r0 = score_vz('ref_4105_peer_full_IRLS', bundle['baseline_4105_vz'], gt_vz, rows)
        vz_rows.append(r0)
        print(f"\n{r0['model']:28s} | MAE={r0['all_mae']:.4f} | bias={r0['all_bias']:+.4f} | P95={r0['all_p95']:.3f} | 30S={r0['straight_30_mae']:.3f} 30L={r0['turn_30_left_mae']:.3f} 30R={r0['turn_30_right_mae']:.3f} | SS={r0['start_stop_mae']:.3f} | pure={r0['pure_turn_mae']:.3f}", flush=True)

    variants = [
        ('b7_unif_instant_s15', drv_unif, DepthMSTdVzConfig(dynamics='instant', heading_angles_deg=vz_headings, readout_smooth_sigma_bins=1.5)),
        ('b7_unif_leaky39_s15', drv_unif, DepthMSTdVzConfig(dynamics='leaky', tau_ms=39.0, heading_angles_deg=vz_headings, readout_smooth_sigma_bins=1.5)),
        ('b7_unif_leaky52_s15', drv_unif, DepthMSTdVzConfig(dynamics='leaky', tau_ms=52.0, heading_angles_deg=vz_headings, readout_smooth_sigma_bins=1.5)),
        ('b7_unif_adapt_fast_s15', drv_unif, DepthMSTdVzConfig(dynamics='adaptive', tau_fast_ms=12.0, tau_slow_ms=78.0, adaptive_power=3.0, heading_angles_deg=vz_headings, readout_smooth_sigma_bins=1.5)),
        ('b7_unif_adaptive_s15', drv_unif, DepthMSTdVzConfig(dynamics='adaptive', tau_fast_ms=14.0, tau_slow_ms=90.0, adaptive_power=2.5, heading_angles_deg=vz_headings, readout_smooth_sigma_bins=1.5)),
        ('b7_unif_shunting_s15', drv_unif, DepthMSTdVzConfig(dynamics='shunting', tau_ms=160.0, heading_angles_deg=vz_headings, baseline_inhibition=0.92, shunting_gain=3.0, shunting_recurrent=0.35, shunting_inhibition=2.5, readout_smooth_sigma_bins=1.5)),
        ('b7_vent_ablation_s15', drv_vent, DepthMSTdVzConfig(dynamics='leaky', tau_ms=52.0, heading_angles_deg=vz_headings, readout_smooth_sigma_bins=1.5)),
    ]
    for vname, drv, vcfg in variants:
        vn = DepthModulatedMSTdVz(pts, k_160, mt_b7.lattice.velocities, dt_s=0.026, config=vcfg)
        v_est = vn.decode_vz(vn.integrate_sequence(drv, rows))
        saved[vname] = v_est
        r = score_vz(vname, v_est, gt_vz, rows)
        vz_rows.append(r)
        print(f"{r['model']:28s} | MAE={r['all_mae']:.4f} | bias={r['all_bias']:+.4f} | P95={r['all_p95']:.3f} | 30S={r['straight_30_mae']:.3f} 30L={r['turn_30_left_mae']:.3f} 30R={r['turn_30_right_mae']:.3f} | SS={r['start_stop_mae']:.3f} | pure={r['pure_turn_mae']:.3f}", flush=True)

    # B7 Minicolumn-20 Izhikevich Spiking Vz (3 seeds, uniform full-field cross-road optimal drive!)
    print('\nRunning B7 Cortical Minicolumn-20 Spiking Vz (3 seeds)...', flush=True)
    spk_maes = []
    drv_spk = drv_unif.max(axis=1)
    for seed in SEEDS:
        cfg_svz = SpikingMSTdConfig(
            seed=seed, minicolumn_size=20, baseline_inhibition=1.08, max_input_hz=500.0,
            input_weight=0.125, e_to_i_weight=0.06, i_to_e_weight=0.010,
            trace_tau_ms=52.0, readout_smooth_sigma_bins=2.5,
        )
        net_vz = SpikingPopulationLayer((vz_net_vent.num_vz,), cfg_svz)
        tr_vz, tel_vz = net_vz.run_sequence(drv_spk, rows)
        v_spk = net_vz.decode_1d_peak(tr_vz, vz_net_vent.vz_grid)
        saved[f'b7_spk_vz_col20_s{seed}'] = v_spk
        r = score_vz(f'b7_spk_vz_col20_s{seed}', v_spk, gt_vz, rows)
        r.update(tel_vz)
        vz_rows.append(r)
        spk_maes.append(r['all_mae'])
        print(f"{r['model']:28s} | MAE={r['all_mae']:.4f} | bias={r['all_bias']:+.4f} | P95={r['all_p95']:.3f} | 30S={r['straight_30_mae']:.3f} 30L={r['turn_30_left_mae']:.3f} 30R={r['turn_30_right_mae']:.3f} | SS={r['start_stop_mae']:.3f} | E={tel_vz['mean_exc_hz']:.1f}Hz ({tel_vz['wall_s']:.1f}s)", flush=True)
    print(f'  => B7 Minicolumn-20 Spiking Vz 3-seed MAE = {np.mean(spk_maes):.4f} +/- {np.std(spk_maes):.4f}', flush=True)

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__{args.road}__bio_b7_vz__v01'
    out_dir.mkdir(parents=True, exist_ok=False)
    keys = []
    for row in vz_rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with (out_dir / 'vz_summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(vz_rows)
    np.savez_compressed(out_dir / 'readouts.npz', **saved)
    hashes = dict(bundle['hashes'])
    if depth_hash:
        hashes['metric3d_full.npz'] = depth_hash
    (out_dir / 'config.json').write_text(
        json.dumps(dict(
            stage='Phase B7 Hermite-Gaussian V1 + Unit-Normal MT + Ventral 2D MSTd Vz + Adaptive Conductance',
            road=args.road, grid=[args.rows, args.cols], y_bounds=[14, 41], n_sites=n_sites,
            hermite_sigma=1.50, hermite_radius=6, unit_normal_plane=True,
            b6_yaw_source=b6_yaw_source, seeds=list(SEEDS), hashes=hashes,
            total_wall_s=round(time.perf_counter() - t_start, 2), numpy=np.__version__,
        ), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    checksums = {p.name: sha256_file(p) for p in out_dir.iterdir() if p.is_file() and p.name != 'checksums.json'}
    (out_dir / 'checksums.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\nSaved Phase B7 Vz comparison to:', out_dir, f'({time.perf_counter()-t_start:.1f}s total)')


if __name__ == '__main__':
    main()
