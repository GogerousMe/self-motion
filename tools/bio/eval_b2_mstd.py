"""Phase B2 paired evaluation on AirSim road090 (2269 centers).

Tests genuine cortical mechanisms without any pseudo-inverse, LK, IRLS, or
cross-pathway weight borrowing:
1. 2x2 overlapping MT subunits (Majaj, Carandini & Movshon 2007)
2. Direct Adelson-Bergen (1985) V1 quadrature simple-cell convergence into MT
   (zero atan2, zero hard switching)
3. Calibrated Grossberg/Layton MSTd Shunting competitive dynamics + tonic pool
   inhibition + optional spike-frequency adaptation
4. True 2D Multi-Heading (T, R, TR) MSTd population competition (no hardcoded 0 deg)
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
from eval_b1_v1_mt import score_local_mt, score_yaw
from mstd.bio.mt_to_mstd import MSTdConfig, MSTdPopulation
from mstd.bio.v1_quadrature import QuadratureV1, QuadratureV1Config
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def extract_road090_quadrature(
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
            gray_clips[case], points_160, c_idx, step=4, half_scale=True, causal=causal
        )
        D_list.append(d_c)
        C_list.append(c_c)
        A_list.append(a_c)
    return (
        np.concatenate(D_list, axis=0),
        np.concatenate(C_list, axis=0),
        np.concatenate(A_list, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase B2 road090 paired evaluation.')
    parser.add_argument('--archive-root', default=None, help='Path to archived road090 directory.')
    parser.add_argument('--no-verify-hash', action='store_true', help='Skip SHA256 verification.')
    args = parser.parse_args()

    bundle = load_road090_bundle(args.archive_root, verify_hashes=not args.no_verify_hash)
    gray_clips = load_road090_gray_clips(args.archive_root, verify_hashes=not args.no_verify_hash)

    rows = bundle['frame']
    points = bundle['centers']
    gt = bundle['omega_gt']
    k_160 = bundle['k_160']
    long_rates = bundle['long_rates']
    ideal = bundle['long_ideal']
    valid = bundle['long_valid']
    edge = bundle['edge'] & bundle['long_visible']

    qv1 = QuadratureV1(QuadratureV1Config())
    print('Extracting Adelson-Bergen V1 quadrature coincidences (no atan2 / no LK)...', flush=True)
    quad_dca = extract_road090_quadrature(gray_clips, points, rows, qv1, causal=False)

    mt_b1 = MTConfig(
        pooling_mode='subunit', fi_kappa=300.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.30, slow_prior=0.002, quadrature_gain=0.0,
    )
    mt_2x2_energy = MTConfig(
        pooling_mode='subunit_2x2', fi_kappa=300.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.30, slow_prior=0.001, quadrature_gain=0.0,
    )
    mt_2x2_dual_10 = MTConfig(
        pooling_mode='subunit_2x2', fi_kappa=300.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.30, slow_prior=0.001, quadrature_gain=0.10,
    )
    mt_2x2_dual_15 = MTConfig(
        pooling_mode='subunit_2x2', fi_kappa=300.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.30, slow_prior=0.001, quadrature_gain=0.15,
    )

    mstd_leaky = MSTdConfig(dynamics='leaky')
    # Matched effective membrane time constant: tau_eff = tau_ms / (1 + g_in*I + g_inh*f) ~ 104 ms.
    mstd_shunting = MSTdConfig(
        dynamics='shunting',
        tau_ms=340.0,
        baseline_inhibition=0.85,
        shunting_gain=2.5,
        shunting_recurrent=0.35,
        shunting_inhibition=1.8,
        shunting_half_sat=0.35,
        adaptation_gain=0.0,
    )
    mstd_shunting_adapt = MSTdConfig(
        dynamics='shunting',
        tau_ms=340.0,
        baseline_inhibition=0.85,
        shunting_gain=2.5,
        shunting_recurrent=0.35,
        shunting_inhibition=1.8,
        shunting_half_sat=0.35,
        adaptation_gain=0.5,
        adaptation_tau_ms=260.0,
    )
    multi_headings = tuple(float(h) for h in range(-6, 7, 1))  # 13 headings: -6..+6 deg
    mstd_multihead_shunting = MSTdConfig(
        dynamics='shunting',
        tau_ms=340.0,
        heading_angles_deg=multi_headings,
        heading_prior_sigma_deg=4.0,
        baseline_inhibition=0.85,
        shunting_gain=2.5,
        shunting_recurrent=0.35,
        shunting_inhibition=1.8,
        shunting_half_sat=0.35,
        adaptation_gain=0.0,
    )

    mt_2x2_dual_12 = MTConfig(
        pooling_mode='subunit_2x2', fi_kappa=300.0, norm_power=2.0,
        subunit_sigma=10.0, opponent_weight=0.30, slow_prior=0.001, quadrature_gain=0.12,
    )

    variants = [
        ('b1_subunit_opp', mt_b1, mstd_leaky),
        ('b2_2x2_energy_leaky', mt_2x2_energy, mstd_leaky),
        ('b2_2x2_dual12_leaky', mt_2x2_dual_12, mstd_leaky),
        ('b2_2x2_dual12_shunting', mt_2x2_dual_12, mstd_shunting),
        ('b2_2x2_dual12_shunt_adapt', mt_2x2_dual_12, mstd_shunting_adapt),
        ('b2_2x2_dual12_multihead', mt_2x2_dual_12, mstd_multihead_shunting),
    ]

    summary_rows: List[Dict[str, object]] = []
    local_rows: List[Dict[str, object]] = []
    saved_arrays: Dict[str, np.ndarray] = dict(frame=rows, omega_gt=gt)

    if 'baseline_4105_yaw' in bundle:
        summary_rows.append(score_yaw('ref_4105_peer_energy', bundle['baseline_4105_yaw'], gt, rows))
        summary_rows.append(score_yaw('ref_4105_energy_energy', bundle['baseline_4105_energy_yaw'], gt, rows))

    mt_cache: Dict[MTConfig, tuple[FeedforwardMT, np.ndarray]] = {}
    mstd_cache: Dict[MSTdConfig, MSTdPopulation] = {}

    for name, mt_cfg, mstd_cfg in variants:
        if mt_cfg not in mt_cache:
            mt = FeedforwardMT(mt_cfg)
            syn = qv1.build_mt_synapses(mt.lattice.velocities) if mt_cfg.quadrature_gain > 0 else None
            mt_pop = mt.forward(
                long_rates,
                quadrature=quad_dca if mt_cfg.quadrature_gain > 0 else None,
                quad_synapses=syn,
                chunk_size=256,
            )
            mt_cache[mt_cfg] = (mt, mt_pop)
            local_rows.append(score_local_mt(name, mt_pop, mt, ideal, valid, edge))
        else:
            mt, mt_pop = mt_cache[mt_cfg]

        if mstd_cfg not in mstd_cache:
            mstd_cache[mstd_cfg] = MSTdPopulation(points, k_160, mt.lattice.velocities, config=mstd_cfg)
        mstd = mstd_cache[mstd_cfg]

        drive = mstd.instantaneous_drive(mt_pop)
        act = mstd.integrate_sequence(drive, rows)
        yaw, heading = mstd.decode_yaw(act)
        saved_arrays[name + '_yaw'] = yaw
        if len(mstd_cfg.heading_angles_deg) > 1:
            saved_arrays[name + '_heading'] = heading
        row = score_yaw(name, yaw, gt, rows)
        summary_rows.append(row)
        print(
            f"{name:26s} | MAE={row['all_mae']:.4f} | FA(0/20/30)={row['fa_static']}/{row['fa_20']}/{row['fa_30']} "
            f"| hits={row['mixed_hits']}/644 | 30L={row['mae_30_left']:.3f} 30R={row['mae_30_right']:.3f} "
            f"| pure={row['pure_mae']:.3f} | g(0/10/30)={row['gain_0']:.2f}/{row['gain_10']:.2f}/{row['gain_30']:.2f} "
            f"| ret={row['ret101_ms']}/{row['ret201_ms']}ms",
            flush=True,
        )

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__road090__bio_b2__v01'
    out_dir.mkdir(parents=True, exist_ok=False)

    def write_csv(filename: str, data: List[Dict[str, object]]) -> None:
        with (out_dir / filename).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    write_csv('summary.csv', summary_rows)
    write_csv('local.csv', local_rows)
    np.savez_compressed(out_dir / 'readouts.npz', **saved_arrays)

    config_payload = dict(
        stage='Phase B2 (2x2 Subunits + Dual V1 Quadrature Convergence + Calibrated Shunting + Multi-Heading MSTd)',
        archive_root=str(bundle['archive_root']),
        hashes=bundle['hashes'],
        cases=list(CASES),
        k_160=k_160,
        numpy=np.__version__,
        variants=[dict(name=n, mt=vars(mc), mstd=vars(sc)) for n, mc, sc in variants],
    )
    (out_dir / 'config.json').write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    checksums = {
        p.name: sha256_file(p) for p in out_dir.iterdir() if p.is_file() and p.name != 'checksums.json'
    }
    (out_dir / 'checksums.json').write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print('\nSaved Phase B2 comparison to:', out_dir)
    print('\nLocal MT diagnostics:')
    for r in local_rows:
        print(
            f"  {r['model']:26s} | clean={r['clean_epe']:.4f} small={r['small_epe']:.4f} "
            f"edge={r['edge_epe']:.4f}"
        )


if __name__ == '__main__':
    main()
