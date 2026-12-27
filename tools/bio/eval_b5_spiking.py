"""Phase B5 co-driven Rate vs Spiking (Izhikevich E/I) verification on AirSim road090.

Runs the exact same pure feedforward V1 -> MT -> MSTd synaptic drives through:
  1. Continuous Rate Shunting MSTd (reference frozen from Phase B2 & B4)
  2. Conductance-based Izhikevich E/I Spiking MSTd across 3 independent random
     seeds (42, 137, 2026), for BOTH yaw (121-cell and 5-heading 605-cell 2D)
     and depth-modulated Vz (111-cell, coupled with spiking yaw readout).

Reports exact excitatory/inhibitory spike counts, firing rates (Hz), seed
mean/std, accuracy retention, and CPU wall-clock time.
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
    load_road090_bundle,
    load_road090_gray_clips,
    load_road090_metric3d_depth,
    sha256_file,
)
from eval_b1_v1_mt import score_yaw
from eval_b2_mstd import extract_road090_quadrature
from eval_b4_vz import extract_short_quadrature, score_vz
from mstd.bio.depth_mstd_vz import DepthMSTdVzConfig, DepthModulatedMSTdVz
from mstd.bio.mt_to_mstd import MSTdConfig, MSTdPopulation
from mstd.bio.spiking_mstd import SpikingMSTdConfig, SpikingPopulationLayer
from mstd.bio.v1_quadrature import QuadratureV1, QuadratureV1Config
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig

SEEDS = (42, 137, 2026)


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase B5 3-seed Rate vs Spiking road090 verification.')
    parser.add_argument('--archive-root', default=None)
    parser.add_argument('--no-verify-hash', action='store_true')
    args = parser.parse_args()

    bundle = load_road090_bundle(args.archive_root, load_short_rates=True, verify_hashes=not args.no_verify_hash)
    gray_clips = load_road090_gray_clips(args.archive_root, verify_hashes=not args.no_verify_hash)
    rows = bundle['frame']
    points = bundle['centers']
    gt_yaw = bundle['omega_gt']
    gt_vz = bundle['vz_gt']
    k_160 = bundle['k_160']
    depth_m, depth_hash = load_road090_metric3d_depth(points, args.archive_root, verify_hashes=not args.no_verify_hash)

    qv1 = QuadratureV1(QuadratureV1Config())
    print('Computing frozen pure feedforward MT populations (long yaw + short Vz)...', flush=True)
    long_quad = extract_road090_quadrature(gray_clips, points, rows, qv1, causal=False)
    short_quad = extract_short_quadrature(gray_clips, points, rows, qv1, causal=False)

    # 1. Long-branch MT -> MSTd synaptic drives (identical input for Rate & Spiking!)
    mt_long = FeedforwardMT(MTConfig(
        pooling_mode='subunit_2x2', fi_kappa=300.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.30, slow_prior=0.001, quadrature_gain=0.12,
    ))
    mt_long_pop = mt_long.forward(
        bundle['long_rates'], quadrature=long_quad,
        quad_synapses=qv1.build_mt_synapses(mt_long.lattice.velocities), chunk_size=256,
    )

    headings_5 = (-4.0, -2.0, 0.0, 2.0, 4.0)
    mstd_rate_1d = MSTdPopulation(points, k_160, mt_long.lattice.velocities, config=MSTdConfig(
        dynamics='shunting', tau_ms=340.0, baseline_inhibition=0.85,
        shunting_gain=2.5, shunting_recurrent=0.35, shunting_inhibition=1.8, shunting_half_sat=0.35,
    ))
    mstd_rate_2d = MSTdPopulation(points, k_160, mt_long.lattice.velocities, config=MSTdConfig(
        dynamics='shunting', tau_ms=340.0, heading_angles_deg=headings_5, heading_prior_sigma_deg=4.0,
        baseline_inhibition=0.85, shunting_gain=2.5, shunting_recurrent=0.35, shunting_inhibition=1.8,
        shunting_half_sat=0.35,
    ))

    drv_1d = mstd_rate_1d.instantaneous_drive(mt_long_pop)  # (2269, 1, 121)
    drv_2d = mstd_rate_2d.instantaneous_drive(mt_long_pop)  # (2269, 5, 121)

    yaw_rate_1d, _ = mstd_rate_1d.decode_yaw(mstd_rate_1d.integrate_sequence(drv_1d, rows))
    yaw_rate_2d, _ = mstd_rate_2d.decode_yaw(mstd_rate_2d.integrate_sequence(drv_2d, rows))

    yaw_rows: List[Dict[str, object]] = []
    saved: Dict[str, np.ndarray] = dict(frame=rows, omega_gt=gt_yaw, vz_gt=gt_vz,
                                        rate_yaw_1d=yaw_rate_1d, rate_yaw_2d=yaw_rate_2d)

    for label, y_ref in [('rate_shunting_1d', yaw_rate_1d), ('rate_shunting_2d_5h', yaw_rate_2d)]:
        r = score_yaw(label, y_ref, gt_yaw, rows)
        r.update(seed='rate', total_exc_spikes=0, total_inh_spikes=0, mean_exc_hz=0.0, mean_inh_hz=0.0, mean_peak_exc_hz=0.0, wall_s=0.0)
        yaw_rows.append(r)
        print(f"{label:24s} | MAE={r['all_mae']:.4f} | FA(0/20/30)={r['fa_static']}/{r['fa_20']}/{r['fa_30']} | hits={r['mixed_hits']}/644 | 30L={r['mae_30_left']:.3f} 30R={r['mae_30_right']:.3f} | pure={r['pure_mae']:.3f} | ret={r['ret101_ms']}/{r['ret201_ms']}ms", flush=True)

    # Co-driven 3-seed Spiking MSTd Yaw (1D 121 cells & 2D 5x121=605 cells)
    spk_yaw_2d_seed0 = None
    for tag, drv_in, shape, h_grid, h_prior in [
        ('spiking_1d', drv_1d[:, 0, :], (121,), None, None),
        ('spiking_2d_5h', drv_2d, (5, 121), np.asarray(headings_5), 4.0),
    ]:
        seed_maes = []
        for seed in SEEDS:
            cfg = SpikingMSTdConfig(
                seed=seed, baseline_inhibition=0.85, max_input_hz=450.0,
                input_weight=0.095, e_to_i_weight=0.08, i_to_e_weight=0.012,
                trace_tau_ms=104.0, readout_smooth_sigma_bins=1.5,
                heading_prior_sigma_deg=h_prior,
            )
            net = SpikingPopulationLayer(shape, cfg, heading_grid=h_grid)
            traces, tel = net.run_sequence(drv_in, rows)
            y_spk = net.decode_1d_peak(traces, mstd_rate_1d.yaw_grid)
            if tag == 'spiking_2d_5h' and spk_yaw_2d_seed0 is None:
                spk_yaw_2d_seed0 = y_spk
            saved[f'{tag}_s{seed}'] = y_spk
            r = score_yaw(f'{tag}_s{seed}', y_spk, gt_yaw, rows)
            r.update(tel)
            yaw_rows.append(r)
            seed_maes.append(r['all_mae'])
            print(
                f"{r['model']:24s} | MAE={r['all_mae']:.4f} | FA(0/20/30)={r['fa_static']}/{r['fa_20']}/{r['fa_30']} "
                f"| hits={r['mixed_hits']}/644 | 30L={r['mae_30_left']:.3f} 30R={r['mae_30_right']:.3f} "
                f"| pure={r['pure_mae']:.3f} | ret={r['ret101_ms']}/{r['ret201_ms']}ms "
                f"| E={tel['mean_exc_hz']:.1f}Hz(pk {tel['mean_peak_exc_hz']:.0f}Hz) I={tel['mean_inh_hz']:.1f}Hz ({tel['wall_s']:.1f}s)",
                flush=True,
            )
        print(f"  => {tag} 3-seed MAE = {np.mean(seed_maes):.4f} +/- {np.std(seed_maes):.4f}", flush=True)

    # 2. Short-branch MT -> Depth-Modulated MSTd Vz (Rate vs 3-Seed Spiking, driven by spiking yaw!)
    mt_short = FeedforwardMT(MTConfig(
        inner_max_px=1.60, inner_grid_n=21, outer_speeds_px=(2.1, 2.8, 3.7, 4.8),
        pooling_mode='subunit_2x2', fi_kappa=80.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.25, slow_prior=0.0002,
        quadrature_gain=0.10, quadrature_speed_sigma_px=0.75,
    ))
    mt_short_pop = mt_short.forward(
        bundle['short_rates'], quadrature=short_quad,
        quad_synapses=qv1.build_mt_synapses(mt_short.lattice.velocities), chunk_size=256,
    )
    vz_rate_net = DepthModulatedMSTdVz(
        points, k_160, mt_short.lattice.velocities, dt_s=0.026,
        config=DepthMSTdVzConfig(dynamics='leaky', tau_ms=52.0, sigma_px_step=0.14),
    )
    # Use the spiking 2D yaw readout to drive the spiking Vz population (full end-to-end spiking loop!)
    drv_vz_rate = vz_rate_net.instantaneous_drive(mt_short_pop, depth_m, yaw_rate_2d, batch_size=64)
    drv_vz_spk = vz_rate_net.instantaneous_drive(mt_short_pop, depth_m, spk_yaw_2d_seed0, batch_size=64)
    vz_rate = vz_rate_net.decode_vz(vz_rate_net.integrate_sequence(drv_vz_rate, rows))
    saved['rate_vz'] = vz_rate

    vz_rows: List[Dict[str, object]] = []
    r_vz0 = score_vz('rate_depth_mstd_vz', vz_rate, gt_vz, rows)
    r_vz0.update(seed='rate', total_exc_spikes=0, total_inh_spikes=0, mean_exc_hz=0.0, mean_inh_hz=0.0, mean_peak_exc_hz=0.0, wall_s=0.0)
    vz_rows.append(r_vz0)
    print(f"\n{r_vz0['model']:24s} | MAE={r_vz0['all_mae']:.4f} | bias={r_vz0['all_bias']:+.4f} | P95={r_vz0['all_p95']:.3f} | 30R={r_vz0['turn_30_right_mae']:.3f} | pure={r_vz0['pure_turn_mae']:.3f}", flush=True)

    vz_maes = []
    for seed in SEEDS:
        cfg_vz = SpikingMSTdConfig(
            seed=seed, baseline_inhibition=0.80, max_input_hz=450.0,
            input_weight=0.095, e_to_i_weight=0.08, i_to_e_weight=0.012,
            trace_tau_ms=52.0, readout_smooth_sigma_bins=1.5,
        )
        net_vz = SpikingPopulationLayer((vz_rate_net.num_vz,), cfg_vz)
        traces_vz, tel_vz = net_vz.run_sequence(drv_vz_spk, rows)
        vz_spk = net_vz.decode_1d_peak(traces_vz, vz_rate_net.vz_grid)
        saved[f'spiking_vz_s{seed}'] = vz_spk
        r = score_vz(f'spiking_vz_s{seed}', vz_spk, gt_vz, rows)
        r.update(tel_vz)
        vz_rows.append(r)
        vz_maes.append(r['all_mae'])
        print(
            f"{r['model']:24s} | MAE={r['all_mae']:.4f} | bias={r['all_bias']:+.4f} | P95={r['all_p95']:.3f} "
            f"| 30R={r['turn_30_right_mae']:.3f} | pure={r['pure_turn_mae']:.3f} "
            f"| E={tel_vz['mean_exc_hz']:.1f}Hz(pk {tel_vz['mean_peak_exc_hz']:.0f}Hz) I={tel_vz['mean_inh_hz']:.1f}Hz ({tel_vz['wall_s']:.1f}s)",
            flush=True,
        )
    print(f"  => spiking_vz 3-seed MAE = {np.mean(vz_maes):.4f} +/- {np.std(vz_maes):.4f}", flush=True)

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__road090__bio_b5_spiking__v01'
    out_dir.mkdir(parents=True, exist_ok=False)
    for fname, data in [('yaw_summary.csv', yaw_rows), ('vz_summary.csv', vz_rows)]:
        with (out_dir / fname).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    np.savez_compressed(out_dir / 'readouts.npz', **saved)
    hashes = dict(bundle['hashes'])
    if depth_hash:
        hashes['metric3d_full.npz'] = depth_hash
    (out_dir / 'config.json').write_text(
        json.dumps(dict(stage='Phase B5 3-Seed Rate vs Spiking Izhikevich Verification',
                        seeds=list(SEEDS), hashes=hashes, numpy=np.__version__),
                   ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    checksums = {p.name: sha256_file(p) for p in out_dir.iterdir() if p.is_file() and p.name != 'checksums.json'}
    (out_dir / 'checksums.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\nSaved Phase B5 spiking comparison to:', out_dir)


if __name__ == '__main__':
    main()
