"""Phase B0 + B1 paired evaluation on AirSim road090 (2269 centers).

Compares pure feedforward V1 -> MT -> MSTd population architectures (ZERO
pseudo-inverse, ZERO 2x2 LK inversion, ZERO scalar quality score q, ZERO
cross-pathway weight borrowing) against the archived 4.10.5 hybrid baselines.

Works both locally in code_bio_vision and on the Linux server
(/data/workspace/WYQ/mstd/code).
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

from archive_bridge import CASES, load_road090_bundle, sha256_file
from mstd.bio.mt_to_mstd import MSTdConfig, MSTdPopulation
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def switch_return_ms(yaw: np.ndarray, rows: np.ndarray, start_frame: int = 101, end_frame: int = 140) -> int | str:
    mask = (rows[:, 0] == 12) & (rows[:, 1] >= start_frame) & (rows[:, 1] < end_frame)
    ok = np.abs(yaw[mask]) < 0.3
    hits = np.flatnonzero(np.convolve(ok.astype(int), np.ones(5, dtype=int), 'valid') == 5)
    return int(hits[0]) * 26 if len(hits) else 'miss'


def score_yaw(name: str, yaw: np.ndarray, gt: np.ndarray, rows: np.ndarray) -> Dict[str, object]:
    ci = rows[:, 0]
    mixed = np.isin(ci, [7, 8, 9, 10])
    pure = np.isin(ci, [5, 6])
    straight = np.isin(ci, [1, 2, 3, 4])
    err = yaw - gt

    def gain(left_id: int, right_id: int) -> float:
        return float((yaw[ci == right_id].mean() - yaw[ci == left_id].mean()) / 2.0)

    return dict(
        model=name,
        all_mae=float(np.abs(err).mean()),
        mixed_mae=float(np.abs(err[mixed]).mean()),
        mixed_p95=float(np.percentile(np.abs(err[mixed]), 95)),
        mixed_hits=int(((yaw[mixed] * np.sign(gt[mixed])) >= 0.3).sum()),
        fa_static=int((np.abs(yaw[ci == 0]) >= 0.3).sum()),
        fa_straight_all=int((np.abs(yaw[straight]) >= 0.3).sum()),
        fa_20=int((np.abs(yaw[ci == 3]) >= 0.3).sum()),
        fa_30=int((np.abs(yaw[ci == 4]) >= 0.3).sum()),
        mae_30_left=float(np.abs(err[ci == 9]).mean()),
        mae_30_right=float(np.abs(err[ci == 10]).mean()),
        pure_mae=float(np.abs(err[pure]).mean()),
        gain_0=gain(5, 6),
        gain_10=gain(7, 8),
        gain_30=gain(9, 10),
        ret101_ms=switch_return_ms(yaw, rows, 101, 140),
        ret201_ms=switch_return_ms(yaw, rows, 201, 225),
    )


def score_local_mt(
    name: str,
    mt_pop: np.ndarray,
    mt: FeedforwardMT,
    ideal_restored: np.ndarray,
    valid: np.ndarray,
    edge: np.ndarray,
) -> Dict[str, object]:
    ideal_native = ideal_restored * 0.052
    pv = mt.diagnostic_population_vector(mt_pop)
    epe = np.linalg.norm(pv - ideal_native, axis=-1)
    small = valid & (np.linalg.norm(ideal_native, axis=-1) <= 0.25)
    total_act = mt_pop.sum(axis=-1)
    peak_act = mt_pop.max(axis=-1)
    return dict(
        model=name,
        clean_epe=float(epe[valid].mean()),
        small_epe=float(epe[small].mean()),
        edge_epe=float(epe[edge].mean()),
        act_clean_mean=float(total_act[valid].mean()),
        act_edge_mean=float(total_act[edge].mean()),
        peak_clean_mean=float(peak_act[valid].mean()),
        peak_edge_mean=float(peak_act[edge].mean()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase B0+B1 road090 paired evaluation.')
    parser.add_argument('--archive-root', default=None, help='Path to archived road090 directory.')
    parser.add_argument('--no-verify-hash', action='store_true', help='Skip SHA256 verification for quick debug.')
    args = parser.parse_args()

    bundle = load_road090_bundle(args.archive_root, verify_hashes=not args.no_verify_hash)
    rows = bundle['frame']
    points = bundle['centers']
    gt = bundle['omega_gt']
    k_160 = bundle['k_160']
    long_rates = bundle['long_rates']  # (2269, 32, 9, 28)
    ideal = bundle['long_ideal']
    valid = bundle['long_valid']
    edge = bundle['edge'] & bundle['long_visible']

    # Ablation matrix isolating each biological mechanism (all pure V1 -> MT -> MSTd, no LK/IRLS/q):
    variants: List[tuple[str, MTConfig, MSTdConfig]] = [
        (
            'b1_rf_linear_p1',
            MTConfig(pooling_mode='rf_linear', fi_kappa=200.0, norm_power=1.0, sigma_mt=0.5, opponent_weight=0.0),
            MSTdConfig(dynamics='leaky'),
        ),
        (
            'b1_rf_linear_sqnorm',
            MTConfig(pooling_mode='rf_linear', fi_kappa=200.0, norm_power=2.0, sigma_mt=10.0, opponent_weight=0.0),
            MSTdConfig(dynamics='leaky'),
        ),
        (
            'b1_subunit_sqnorm',
            MTConfig(pooling_mode='subunit', fi_kappa=300.0, norm_power=2.0, subunit_sigma=10.0, opponent_weight=0.0),
            MSTdConfig(dynamics='leaky'),
        ),
        (
            'b1_subunit_sqnorm_opp',
            MTConfig(pooling_mode='subunit', fi_kappa=300.0, norm_power=2.0, subunit_sigma=10.0, opponent_weight=0.3),
            MSTdConfig(dynamics='leaky'),
        ),
        (
            'b1_subunit_shunting_preview',
            MTConfig(pooling_mode='subunit', fi_kappa=300.0, norm_power=2.0, subunit_sigma=10.0, opponent_weight=0.3),
            MSTdConfig(dynamics='shunting', shunting_gain=2.0, shunting_recurrent=0.4, shunting_inhibition=1.2),
        ),
    ]

    summary_rows: List[Dict[str, object]] = []
    local_rows: List[Dict[str, object]] = []
    saved_yaws: Dict[str, np.ndarray] = dict(frame=rows, omega_gt=gt)

    # Phase B0 reference baselines (from 4.10.5 archive, read-only)
    if 'baseline_4105_yaw' in bundle:
        summary_rows.append(score_yaw('ref_4105_peer_energy', bundle['baseline_4105_yaw'], gt, rows))
        summary_rows.append(score_yaw('ref_4105_energy_energy', bundle['baseline_4105_energy_yaw'], gt, rows))
    lk_epe = np.linalg.norm((bundle['long_flow_lk'] - ideal) * 0.052, axis=-1)
    small = valid & (np.linalg.norm(ideal * 0.052, axis=-1) <= 0.25)
    local_rows.append(
        dict(
            model='ref_lk_uniform',
            clean_epe=float(lk_epe[valid].mean()),
            small_epe=float(lk_epe[small].mean()),
            edge_epe=float(lk_epe[edge].mean()),
            act_clean_mean=float(bundle['long_q_lk'][valid].mean()),
            act_edge_mean=float(bundle['long_q_lk'][edge].mean()),
            peak_clean_mean=float('nan'),
            peak_edge_mean=float('nan'),
        )
    )

    mt_cache: Dict[MTConfig, tuple[FeedforwardMT, np.ndarray]] = {}
    for name, mt_cfg, mstd_cfg in variants:
        if mt_cfg not in mt_cache:
            mt = FeedforwardMT(mt_cfg)
            mt_pop = mt.forward(long_rates, chunk_size=256)
            mt_cache[mt_cfg] = (mt, mt_pop)
            local_rows.append(score_local_mt(name, mt_pop, mt, ideal, valid, edge))
        else:
            mt, mt_pop = mt_cache[mt_cfg]

        mstd = MSTdPopulation(points, k_160, mt.lattice.velocities, config=mstd_cfg)
        drive = mstd.instantaneous_drive(mt_pop)
        act = mstd.integrate_sequence(drive, rows)
        yaw, _ = mstd.decode_yaw(act)
        saved_yaws[name] = yaw
        row = score_yaw(name, yaw, gt, rows)
        summary_rows.append(row)
        print(
            f"{name:28s} | MAE={row['all_mae']:.4f} | FA(0/20/30)={row['fa_static']}/{row['fa_20']}/{row['fa_30']} "
            f"| hits={row['mixed_hits']}/644 | 30L={row['mae_30_left']:.3f} 30R={row['mae_30_right']:.3f} "
            f"| pure={row['pure_mae']:.3f} | ret101={row['ret101_ms']}ms",
            flush=True,
        )

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__road090__bio_b1__v01'
    out_dir.mkdir(parents=True, exist_ok=False)

    def write_csv(filename: str, data: List[Dict[str, object]]) -> None:
        with (out_dir / filename).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    write_csv('summary.csv', summary_rows)
    write_csv('local.csv', local_rows)
    np.savez_compressed(out_dir / 'readouts.npz', **saved_yaws)

    config_payload = dict(
        stage='Phase B0 + B1 (Pure Feedforward V1 -> MT -> MSTd)',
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
    print('\nSaved Phase B1 comparison to:', out_dir)
    print('\nLocal MT diagnostics:')
    for r in local_rows:
        print(
            f"  {r['model']:26s} | clean={r['clean_epe']:.4f} small={r['small_epe']:.4f} "
            f"edge={r['edge_epe']:.4f} | act(clean/edge)={r['act_clean_mean']:.4f}/{r['act_edge_mean']:.4f}"
        )


if __name__ == '__main__':
    main()
