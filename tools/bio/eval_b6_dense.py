"""Phase B6 evaluation: Dense Retinotopic V1->MT->MSTd (128 columns) + Within-MT Lateral
Sharpening + Cortical Minicolumn Spiking (both Yaw and Depth-Modulated Vz) on AirSim road090.

All inter-layer communication remains 100% biologically pure (nonnegative MT/MSTd
population firing rates or Izhikevich E/I spikes; zero pseudo-inverse, zero atan2,
zero LK 2x2 inversion, zero scalar quality q, zero cross-pathway weight borrowing,
zero 7-round IRLS).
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
from eval_b1_v1_mt import score_yaw
from eval_b4_vz import score_vz
from mstd.bio.depth_mstd_vz import DepthMSTdVzConfig, DepthModulatedMSTdVz
from mstd.bio.mt_to_mstd import MSTdConfig, MSTdPopulation
from mstd.bio.retinotopic_v1 import extract_dense_v1_sites, retinotopic_grid
from mstd.bio.spiking_mstd import SpikingMSTdConfig, SpikingPopulationLayer
from mstd.bio.v1_quadrature import QuadratureV1, QuadratureV1Config
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig

SEEDS = (42, 137, 2026)


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase B6 dense 128-column bio-vision evaluation on road090/road180.')
    parser.add_argument('--road', choices=('road090', 'road180'), default='road090')
    parser.add_argument('--archive-root', default=None)
    parser.add_argument('--no-verify-hash', action='store_true')
    parser.add_argument('--rows', type=int, default=8, help='Retinotopic grid rows (default 8)')
    parser.add_argument('--cols', type=int, default=16, help='Retinotopic grid cols (default 16 -> 128 columns)')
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
    gt_yaw = bundle['omega_gt']
    gt_vz = bundle['vz_gt']
    k_160 = bundle['k_160']

    pts = retinotopic_grid(args.rows, args.cols, x_bounds=(12, 147), y_bounds=(10, 37))
    n_sites = len(pts)
    depth_dense, depth_hash = depth_loader(pts, args.archive_root, verify_hashes=not args.no_verify_hash)
    print(f'Phase B6 [{args.road}] dense retinotopic grid: {args.rows}x{args.cols} = {n_sites} MT columns', flush=True)

    qv1 = QuadratureV1(QuadratureV1Config())

    # --- PART 1: LONG BRANCH (YAW) STREAMED CLIP-BY-CLIP OVER 128 RETINOTOPIC COLUMNS ---
    # Decoupled fi_kappa=200 (healthy Neff ~ 55/128 columns even at 30 km/h) +
    # within-MT lateral sharpening p_lat in {2,3,4} (preserves site mass while sharpening peak).
    mt_long_base = FeedforwardMT(MTConfig(
        inner_max_px=0.44, inner_grid_n=23,
        outer_speeds_px=(0.60, 0.85, 1.20, 1.75, 2.60), outer_dirs=24,
        pooling_mode='subunit_2x2', fi_kappa=200.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.25, slow_prior=0.0004,
        quadrature_gain=0.12, quadrature_speed_sigma_px=0.55,
        lateral_sharpen_power=1.0,
    ))
    syn_long = qv1.build_mt_synapses(mt_long_base.lattice.velocities)
    headings_13 = tuple(float(h) for h in range(-6, 7, 1))

    mstd_1d = MSTdPopulation(pts, k_160, mt_long_base.lattice.velocities, config=MSTdConfig(dynamics='leaky'))
    mstd_13h = MSTdPopulation(pts, k_160, mt_long_base.lattice.velocities, config=MSTdConfig(
        dynamics='shunting', tau_ms=340.0, heading_angles_deg=headings_13, heading_prior_sigma_deg=4.0,
        baseline_inhibition=0.85, shunting_gain=2.5, shunting_recurrent=0.35, shunting_inhibition=1.8,
        shunting_half_sat=0.35,
    ))

    p_levels = (2.0, 3.0, 4.0)
    drv_1d_by_p = {p: [] for p in p_levels}
    drv_13h_by_p = {p: [] for p in p_levels}

    print(f'Streaming long-branch V1+MT->MSTd across 13 clips ({n_sites} columns, {mt_long_base.lattice.num_neurons} MT cells/col)...', flush=True)
    neff_all = []
    for i, case in enumerate(CASES):
        c_idx = rows[rows[:, 0] == i, 1]
        r_clip = extract_dense_v1_sites(gray_clips[case], pts, c_idx, step=4, half_scale=True)
        q_clip = qv1.extract_clip_coincidence(gray_clips[case], pts, c_idx, step=4, half_scale=True, causal=False)
        pop_p1 = mt_long_base.forward(r_clip, quadrature=q_clip, quad_synapses=syn_long, chunk_size=256)
        mass = pop_p1.sum(axis=-1, keepdims=True)
        sm = mass[..., 0]
        neff_all.append((sm.sum(-1) ** 2) / np.maximum((sm ** 2).sum(-1), 1e-30))
        for p in p_levels:
            rp = np.power(pop_p1, np.float32(p))
            pop = mass * (rp / np.maximum(rp.sum(axis=-1, keepdims=True), np.float32(1e-20)))
            drv_1d_by_p[p].append(mstd_1d.instantaneous_drive(pop))
            drv_13h_by_p[p].append(mstd_13h.instantaneous_drive(pop))
        print(f'  long clip {i+1:2d}/13 ({case})', flush=True)

    neff_vec = np.concatenate(neff_all, axis=0)
    print(f'  Effective voting MT columns (median Neff): all={np.median(neff_vec):.1f}/{n_sites}, straight_30={np.median(neff_vec[rows[:,0]==4]):.1f}/{n_sites}', flush=True)
    drv_1d = {p: np.concatenate(drv_1d_by_p[p], axis=0) for p in p_levels}
    drv_13h = {p: np.concatenate(drv_13h_by_p[p], axis=0) for p in p_levels}

    yaw_rows: List[Dict[str, object]] = []
    saved: Dict[str, np.ndarray] = dict(frame=rows, omega_gt=gt_yaw, vz_gt=gt_vz, points=pts)

    if 'baseline_4105_yaw' in bundle:
        for ref_name, y_ref in [
            ('ref_4105_peer_energy', bundle['baseline_4105_yaw']),
            ('ref_4105_energy_energy', bundle['baseline_4105_energy_yaw']),
        ]:
            r = score_yaw(ref_name, y_ref, gt_yaw, rows)
            yaw_rows.append(r)
            print(f"{r['model']:26s} | MAE={r['all_mae']:.4f} | FA(0/20/30)={r['fa_static']}/{r['fa_20']}/{r['fa_30']} | hits={r['mixed_hits']}/644 | 30L={r['mae_30_left']:.3f} 30R={r['mae_30_right']:.3f} | pure={r['pure_mae']:.3f} | g={r['gain_0']:.2f}/{r['gain_10']:.2f}/{r['gain_30']:.2f} | ret={r['ret101_ms']}/{r['ret201_ms']}ms", flush=True)

    best_rate_yaw = None
    best_p = 2.0
    best_mae = 1e9
    for p in p_levels:
        for tag, mstd, drv in [
            (f'b6_128_p{int(p)}_leaky', mstd_1d, drv_1d[p]),
            (f'b6_128_p{int(p)}_shunt13h', mstd_13h, drv_13h[p]),
        ]:
            yaw, _ = mstd.decode_yaw(mstd.integrate_sequence(drv, rows))
            saved[tag] = yaw
            r = score_yaw(tag, yaw, gt_yaw, rows)
            yaw_rows.append(r)
            ci = rows[:, 0]
            m10 = 0.5 * (np.abs(yaw[ci == 7] - gt_yaw[ci == 7]).mean() + np.abs(yaw[ci == 8] - gt_yaw[ci == 8]).mean())
            print(
                f"{tag:26s} | MAE={r['all_mae']:.4f} | FA(0/20/30)={r['fa_static']}/{r['fa_20']}/{r['fa_30']} "
                f"| hits={r['mixed_hits']}/644 | 10={m10:.3f} 30L={r['mae_30_left']:.3f} 30R={r['mae_30_right']:.3f} "
                f"| pure={r['pure_mae']:.3f} | g={r['gain_0']:.2f}/{r['gain_10']:.2f}/{r['gain_30']:.2f} "
                f"| ret={r['ret101_ms']}/{r['ret201_ms']}ms",
                flush=True,
            )
            if r['all_mae'] < best_mae:
                best_mae = r['all_mae']
                best_rate_yaw = yaw
                best_p = p

    # Minicolumn Izhikevich Spiking Yaw (minicolumn_size = 10 on 1D 121 bins = 1210 E + 16 I, 3 seeds!)
    print(f'\nRunning B6.3 Cortical Minicolumn Spiking Yaw (p={int(best_p)}, minicolumn_size=10, 3 seeds)...', flush=True)
    spk_yaw_maes = []
    spk_yaw_seed0 = None
    for seed in SEEDS:
        cfg_spk = SpikingMSTdConfig(
            seed=seed, minicolumn_size=10, baseline_inhibition=0.85, max_input_hz=450.0,
            input_weight=0.095, e_to_i_weight=0.08, i_to_e_weight=0.012,
            trace_tau_ms=104.0, readout_smooth_sigma_bins=1.5,
        )
        net = SpikingPopulationLayer((121,), cfg_spk)
        traces, tel = net.run_sequence(drv_1d[best_p][:, 0, :], rows)
        y_spk = net.decode_1d_peak(traces, mstd_1d.yaw_grid)
        if spk_yaw_seed0 is None:
            spk_yaw_seed0 = y_spk
        saved[f'b6_128_spk_col10_s{seed}'] = y_spk
        r = score_yaw(f'b6_128_spk_col10_s{seed}', y_spk, gt_yaw, rows)
        r.update(tel)
        yaw_rows.append(r)
        spk_yaw_maes.append(r['all_mae'])
        print(
            f"{r['model']:26s} | MAE={r['all_mae']:.4f} | FA(0/20/30)={r['fa_static']}/{r['fa_20']}/{r['fa_30']} "
            f"| hits={r['mixed_hits']}/644 | 30L={r['mae_30_left']:.3f} 30R={r['mae_30_right']:.3f} "
            f"| pure={r['pure_mae']:.3f} | ret={r['ret101_ms']}/{r['ret201_ms']}ms | E={tel['mean_exc_hz']:.1f}Hz ({tel['wall_s']:.1f}s)",
            flush=True,
        )
    print(f'  => B6 Minicolumn-10 Spiking Yaw 3-seed MAE = {np.mean(spk_yaw_maes):.4f} +/- {np.std(spk_yaw_maes):.4f}', flush=True)

    # --- PART 2: SHORT BRANCH (Vz) STREAMED CLIP-BY-CLIP OVER 128 RETINOTOPIC COLUMNS ---
    # 2D (heading x Vz) Anisotropic Depth-Modulated MSTd (Duffy & Wurtz 1995; Nadler et al. 2008):
    # absorbs high-speed cornering sideslip without any linear regression or 7-round IRLS.
    mt_short = FeedforwardMT(MTConfig(
        inner_max_px=1.40, inner_grid_n=25,
        outer_speeds_px=(1.85, 2.45, 3.30, 4.50), outer_dirs=16,
        pooling_mode='subunit_2x2', fi_kappa=95.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.25, slow_prior=0.0002,
        quadrature_gain=0.10, quadrature_speed_sigma_px=0.75,
        lateral_sharpen_power=2.0,
    ))
    syn_short = qv1.build_mt_synapses(mt_short.lattice.velocities)
    vz_headings = (-4.0, -2.0, 0.0, 2.0, 4.0)
    vz_net_2d = DepthModulatedMSTdVz(
        pts, k_160, mt_short.lattice.velocities, dt_s=0.026,
        config=DepthMSTdVzConfig(
            dynamics='leaky', tau_ms=52.0, heading_angles_deg=vz_headings,
            sigma_px_step=0.18, sigma_v_px_step=0.08, leverage_c50=0.02,
        ),
    )

    drv_vz2d_list = []
    print(f'\nStreaming short-branch V1+MT->2D Anisotropic DepthMSTdVz across 13 clips ({n_sites} columns, {mt_short.lattice.num_neurons} MT cells/col)...', flush=True)
    for i, case in enumerate(CASES):
        mask = rows[:, 0] == i
        c_idx = rows[mask, 1]
        r_clip = extract_dense_v1_sites(gray_clips[case], pts, c_idx, step=1, half_scale=False)
        q_clip = qv1.extract_clip_coincidence(gray_clips[case], pts, c_idx, step=1, half_scale=False, causal=False)
        pop_s = mt_short.forward(r_clip, quadrature=q_clip, quad_synapses=syn_short, chunk_size=256)
        drv_vz2d_list.append(vz_net_2d.instantaneous_drive(pop_s, depth_dense[mask], best_rate_yaw[mask], batch_size=32))
        print(f'  short clip {i+1:2d}/13 ({case})', flush=True)

    drv_vz2d = np.concatenate(drv_vz2d_list, axis=0)
    saved['drv_1d_best'] = drv_1d[best_p].astype(np.float32)
    saved['drv_13h_best'] = drv_13h[best_p].astype(np.float32)
    saved['drv_vz2d'] = drv_vz2d.astype(np.float32)

    vz_rows: List[Dict[str, object]] = []
    if 'baseline_4105_vz' in bundle:
        r0 = score_vz('ref_4105_peer_full_IRLS', bundle['baseline_4105_vz'], gt_vz, rows)
        vz_rows.append(r0)
        print(f"\n{r0['model']:26s} | MAE={r0['all_mae']:.4f} | bias={r0['all_bias']:+.4f} | P95={r0['all_p95']:.3f} | 30S={r0['straight_30_mae']:.3f} 30L={r0['turn_30_left_mae']:.3f} 30R={r0['turn_30_right_mae']:.3f} | SS={r0['start_stop_mae']:.3f} | pure={r0['pure_turn_mae']:.3f}", flush=True)

    vz_variants = [
        ('b6_128_vz2d_instant', DepthMSTdVzConfig(dynamics='instant', heading_angles_deg=vz_headings)),
        ('b6_128_vz2d_leaky26', DepthMSTdVzConfig(dynamics='leaky', tau_ms=26.0, heading_angles_deg=vz_headings)),
        ('b6_128_vz2d_leaky52', DepthMSTdVzConfig(dynamics='leaky', tau_ms=52.0, heading_angles_deg=vz_headings)),
        ('b6_128_vz2d_leaky78', DepthMSTdVzConfig(dynamics='leaky', tau_ms=78.0, heading_angles_deg=vz_headings)),
        ('b6_128_vz2d_leaky78_s2', DepthMSTdVzConfig(dynamics='leaky', tau_ms=78.0, heading_angles_deg=vz_headings, readout_smooth_sigma_bins=2.0)),
        ('b6_128_vz2d_shunting', DepthMSTdVzConfig(dynamics='shunting', tau_ms=180.0, heading_angles_deg=vz_headings,
                                                   baseline_inhibition=0.92, shunting_gain=3.0, shunting_recurrent=0.35, shunting_inhibition=2.5)),
    ]
    for vname, vcfg in vz_variants:
        vn = DepthModulatedMSTdVz(pts, k_160, mt_short.lattice.velocities, dt_s=0.026, config=vcfg)
        v_est = vn.decode_vz(vn.integrate_sequence(drv_vz2d, rows))
        saved[vname] = v_est
        r = score_vz(vname, v_est, gt_vz, rows)
        vz_rows.append(r)
        print(f"{r['model']:26s} | MAE={r['all_mae']:.4f} | bias={r['all_bias']:+.4f} | P95={r['all_p95']:.3f} | 30S={r['straight_30_mae']:.3f} 30L={r['turn_30_left_mae']:.3f} 30R={r['turn_30_right_mae']:.3f} | SS={r['start_stop_mae']:.3f} | pure={r['pure_turn_mae']:.3f}", flush=True)

    # Minicolumn Izhikevich Spiking Vz (minicolumn_size = 20, balanced E/I tonic inhibition, 3 seeds!)
    print('\nRunning B6.3 Cortical Minicolumn Spiking Vz (minicolumn_size=20, 3 seeds)...', flush=True)
    spk_vz_maes = []
    drv_vz_1d = drv_vz2d.max(axis=1)
    for seed in SEEDS:
        cfg_svz = SpikingMSTdConfig(
            seed=seed, minicolumn_size=20, baseline_inhibition=1.08, max_input_hz=500.0,
            input_weight=0.125, e_to_i_weight=0.06, i_to_e_weight=0.010,
            trace_tau_ms=65.0, readout_smooth_sigma_bins=2.5,
        )
        net_vz = SpikingPopulationLayer((vz_net_2d.num_vz,), cfg_svz)
        tr_vz, tel_vz = net_vz.run_sequence(drv_vz_1d, rows)
        v_spk = net_vz.decode_1d_peak(tr_vz, vz_net_2d.vz_grid)
        saved[f'b6_128_spk_vz_col20_s{seed}'] = v_spk
        r = score_vz(f'b6_128_spk_vz_col20_s{seed}', v_spk, gt_vz, rows)
        r.update(tel_vz)
        vz_rows.append(r)
        spk_vz_maes.append(r['all_mae'])
        print(f"{r['model']:26s} | MAE={r['all_mae']:.4f} | bias={r['all_bias']:+.4f} | P95={r['all_p95']:.3f} | 30S={r['straight_30_mae']:.3f} 30L={r['turn_30_left_mae']:.3f} 30R={r['turn_30_right_mae']:.3f} | SS={r['start_stop_mae']:.3f} | E={tel_vz['mean_exc_hz']:.1f}Hz ({tel_vz['wall_s']:.1f}s)", flush=True)
    print(f'  => B6 Minicolumn-20 Spiking Vz 3-seed MAE = {np.mean(spk_vz_maes):.4f} +/- {np.std(spk_vz_maes):.4f}', flush=True)

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__{args.road}__bio_b6_dense__v01'
    out_dir.mkdir(parents=True, exist_ok=False)
    for fname, data in [('yaw_summary.csv', yaw_rows), ('vz_summary.csv', vz_rows)]:
        # Collect union of fieldnames preserving order
        keys = []
        for row in data:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with (out_dir / fname).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
    np.savez_compressed(out_dir / 'readouts.npz', **saved)
    hashes = dict(bundle['hashes'])
    if depth_hash:
        hashes['metric3d_full.npz'] = depth_hash
    (out_dir / 'config.json').write_text(
        json.dumps(dict(stage='Phase B6 Dense 128-Column Retinotopic + Lateral Sharpening + Minicolumn Spiking',
                        road=args.road, grid=[args.rows, args.cols], n_sites=n_sites, best_p_lat=best_p, seeds=list(SEEDS),
                        hashes=hashes, total_wall_s=round(time.perf_counter() - t_start, 2),
                        numpy=np.__version__),
                   ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    checksums = {p.name: sha256_file(p) for p in out_dir.iterdir() if p.is_file() and p.name != 'checksums.json'}
    (out_dir / 'checksums.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\nSaved Phase B6 dense comparison to:', out_dir, f'({time.perf_counter()-t_start:.1f}s total)')


if __name__ == '__main__':
    main()
