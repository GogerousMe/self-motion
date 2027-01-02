"""Phase B8.2 Unified All-Spiking Cortex evaluation on AirSim road090 & road180.

Runs the exact same domain-agnostic, strictly causal, exact-Heeger B8.2 model
(ON/OFF LIF Spiking V1 -> LIF Spiking MT -> Izhikevich E/I Spiking MSTd) on
AirSim 38.5 Hz (auto physiological delay = 4 frames = 104 ms) and reports both
All-Spiking (V1+MT+MSTd) and co-driven Rate metrics across all 13 cases.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE_ROOT / 'src'))
sys.path.insert(0, str(WORKTREE_ROOT / 'tools' / 'bio'))

from archive_bridge import (  # noqa: E402
    load_road090_bundle,
    load_road090_gray_clips,
    load_road090_metric3d_depth,
    load_road180_bundle,
    load_road180_gray_clips,
    load_road180_metric3d_depth,
)
from eval_b4_vz import score_vz  # noqa: E402
from mstd.bio import (  # noqa: E402
    SpikingCortexB82Config,
    UnifiedSpikingCortexB82,
    retinotopic_grid,
)


def _stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def score_yaw_basic(pred: np.ndarray, gt: np.ndarray, rows: np.ndarray, cases: tuple[str, ...]) -> dict:
    err = np.abs(pred - gt)
    straight_ids = [i for i, c in enumerate(cases) if c.startswith('straight')]
    smask = np.isin(rows[:, 0], straight_ids)
    fa = float((np.abs(pred[smask]) > 0.35).mean() * 100.0) if smask.any() else 0.0
    sw_id = cases.index('switch') if 'switch' in cases else -1
    sw_mae = float(err[rows[:, 0] == sw_id].mean()) if sw_id >= 0 else float('nan')
    return dict(
        all_mae=float(err.mean()),
        all_p95=float(np.percentile(err, 95)),
        straight_fa_pct=fa,
        switch_mae=sw_mae,
    )


def evaluate_airsim_b82(
    road: str = 'road090',
    *,
    all_spiking: bool = True,
    seed: int = 42,
    verify_hashes: bool = False,
) -> dict:
    if road == 'road090':
        bundle = load_road090_bundle(verify_hashes=verify_hashes)
        gray_clips = load_road090_gray_clips(verify_hashes=verify_hashes)
        depth_loader = load_road090_metric3d_depth
    else:
        bundle = load_road180_bundle(verify_hashes=verify_hashes)
        gray_clips = load_road180_gray_clips(verify_hashes=verify_hashes)
        depth_loader = load_road180_metric3d_depth

    rows = bundle['frame']
    cases = tuple(bundle['cases'])
    gt_vz = bundle['vz_gt']
    gt_yaw = bundle['omega_gt']
    intr = bundle['k_160']

    pts = retinotopic_grid(8, 16, x_bounds=(12, 147), y_bounds=(14, 41))
    depth_sites, _ = depth_loader(pts, verify_hashes=verify_hashes)

    cfg = SpikingCortexB82Config(
        spiking_v1=all_spiking,
        spiking_mt=all_spiking,
        spiking_mstd=all_spiking,
        mstd_frame_ms=40,
        mstd_trace_tau_ms=52.0,
        seed=seed,
    )
    cortex = UnifiedSpikingCortexB82(cfg)
    dt_frame = 0.026
    delay = cortex.delay_frames(dt_frame)  # automatically 4 frames = 104 ms!
    delay_dt = dt_frame * delay

    # Strictly causal midpoint depth 0.5 * (Z(t - delay) + Z(t)) within each clip
    z_mid = depth_sites.copy()
    for i in range(delay, len(rows)):
        if rows[i - delay, 0] == rows[i, 0] and rows[i - delay, 1] == rows[i, 1] - delay:
            z_mid[i] = 0.5 * (depth_sites[i - delay] + depth_sites[i])

    print(
        f'[AirSim {road}] B8.2 Unified Cortex (all_spiking={all_spiking}, delay={delay}f={delay_dt*1000:.0f}ms, '
        f'N={len(rows)} centers)',
        flush=True,
    )

    t0 = time.perf_counter()
    pop0 = np.empty((len(rows), len(pts), len(cortex.vels_b0)), dtype=np.float32)
    pop1 = np.empty((len(rows), len(pts), len(cortex.vels_b1)), dtype=np.float32)
    v1_hzs, mt_hzs, v1_pks, mt_pks = [], [], [], []
    tot_v1_spk = 0.0
    tot_mt_spk = 0.0

    for cid, cname in enumerate(cases):
        tc0 = time.perf_counter()
        sel = np.flatnonzero(rows[:, 0] == cid)
        fids = rows[sel, 1]
        p0_c, p1_c, tel_c = cortex.forward_v1_mt_sequence(gray_clips[cname], pts, fids, delay=delay)
        pop0[sel] = p0_c
        pop1[sel] = p1_c
        v1_hzs.append(tel_c['v1_mean_hz'])
        v1_pks.append(tel_c['v1_peak_hz'])
        mt_hzs.append(tel_c['mt_mean_hz'])
        mt_pks.append(tel_c['mt_peak_hz'])
        tot_v1_spk += tel_c['total_v1_spikes']
        tot_mt_spk += tel_c['total_mt_spikes']
        print(
            f'  [{road}] clip {cid+1:2d}/{len(cases)} {cname:14s} ({len(sel):3d}f) '
            f'done in {time.perf_counter()-tc0:.1f}s | V1={tel_c["v1_mean_hz"]:.1f}Hz, MT={tel_c["mt_mean_hz"]:.2f}/{tel_c["mt_peak_hz"]:.0f}Hz',
            flush=True,
        )
    t_v1mt = time.perf_counter() - t0

    t1 = time.perf_counter()
    mstd_out = cortex.run_mstd(
        pop0,
        pop1,
        z_mid,
        pts,
        intr,
        delay_dt_s=delay_dt,
        frame_dt_s=dt_frame,
        vz_max_m_s=10.5,
        yaw_max_deg_s=6.0,
        rows=rows,
        dynamics='adaptive',
    )
    t_mstd = time.perf_counter() - t1

    yaw_rate = mstd_out['omega_rate']
    vz_rate = mstd_out['vz_rate']
    m_yaw_rate = score_yaw_basic(yaw_rate, gt_yaw, rows, cases)
    m_vz_rate = score_vz('b82_rate', vz_rate, gt_vz, rows)

    per_case_rate = {}
    for cid, cname in enumerate(cases):
        m = rows[:, 0] == cid
        per_case_rate[cname] = dict(
            yaw_mae=float(np.abs(yaw_rate[m] - gt_yaw[m]).mean()),
            vz_mae=float(np.abs(vz_rate[m] - gt_vz[m]).mean()),
            vz_bias=float((vz_rate[m] - gt_vz[m]).mean()),
        )

    res = dict(
        road=road,
        all_spiking=all_spiking,
        delay_frames=delay,
        n_centers=len(rows),
        timing_s=dict(v1_mt=t_v1mt, mstd=t_mstd, total=t_v1mt + t_mstd, ms_per_frame=1000.0 * (t_v1mt + t_mstd) / len(rows)),
        v1_mt_telemetry=dict(
            v1_mean_hz=float(np.mean(v1_hzs)),
            v1_peak_hz=float(np.mean(v1_pks)),
            mt_mean_hz=float(np.mean(mt_hzs)),
            mt_peak_hz=float(np.mean(mt_pks)),
            total_v1_spikes=tot_v1_spk,
            total_mt_spikes=tot_mt_spk,
        ),
        rate_mstd_readout=dict(yaw=m_yaw_rate, vz=m_vz_rate, per_case=per_case_rate),
        all_spiking_readout=None,
    )

    print(
        f'  [{road}] V1+MT={t_v1mt:.1f}s, MSTd={t_mstd:.1f}s | '
        f'Rate-MSTd: Vz MAE={m_vz_rate["all_mae"]:.3f} m/s (P95={m_vz_rate["all_p95"]:.3f}), '
        f'Yaw MAE={m_yaw_rate["all_mae"]:.3f} deg/s (FA={m_yaw_rate["straight_fa_pct"]:.1f}%)',
        flush=True,
    )

    if all_spiking and mstd_out['omega_spiking'] is not None:
        om_s = mstd_out['omega_spiking']
        vz_s = mstd_out['vz_spiking']
        m_yaw_spk = score_yaw_basic(om_s, gt_yaw, rows, cases)
        m_vz_spk = score_vz('b82_spiking', vz_s, gt_vz, rows)
        per_case_spk = {}
        for cid, cname in enumerate(cases):
            m = rows[:, 0] == cid
            per_case_spk[cname] = dict(
                yaw_mae=float(np.abs(om_s[m] - gt_yaw[m]).mean()),
                vz_mae=float(np.abs(vz_s[m] - gt_vz[m]).mean()),
                vz_bias=float((vz_s[m] - gt_vz[m]).mean()),
            )
        mtel = mstd_out['mstd_telemetry']
        res['all_spiking_readout'] = dict(
            yaw=m_yaw_spk,
            vz=m_vz_spk,
            per_case=per_case_spk,
            mstd_yaw_hz=mtel['yaw']['mean_exc_hz'],
            mstd_vz_hz=mtel['vz']['mean_exc_hz'],
        )
        print(
            f'  [{road}] ALL-SPIKING (V1+MT+MSTd): '
            f'Vz MAE={m_vz_spk["all_mae"]:.3f} m/s (P95={m_vz_spk["all_p95"]:.3f}), '
            f'Yaw MAE={m_yaw_spk["all_mae"]:.3f} deg/s (FA={m_yaw_spk["straight_fa_pct"]:.1f}%) | '
            f'Hz: V1={res["v1_mt_telemetry"]["v1_mean_hz"]:.1f}, MT={res["v1_mt_telemetry"]["mt_mean_hz"]:.2f}/{res["v1_mt_telemetry"]["mt_peak_hz"]:.0f}, '
            f'MSTd_Yaw={mtel["yaw"]["mean_exc_hz"]:.1f}, MSTd_Vz={mtel["vz"]["mean_exc_hz"]:.1f}',
            flush=True,
        )

    out_dir = WORKTREE_ROOT / 'outputs' / 'comparisons' / 'airsim' / f'{_stamp()}__{road}__bio_b82_{"spiking" if all_spiking else "rate"}__v01'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'summary.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(f'  [SAVED] {out_dir / "summary.json"}', flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description='Evaluate unified B8.2 All-Spiking Cortex on AirSim road090/road180.')
    p.add_argument('--road', choices=('road090', 'road180', 'both'), default='both')
    p.add_argument('--rate-only', action='store_true', help='Run continuous rate mode instead of full V1+MT+MSTd spiking')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    roads = ('road090', 'road180') if args.road == 'both' else (args.road,)
    for rd in roads:
        evaluate_airsim_b82(rd, all_spiking=not args.rate_only, seed=args.seed)


if __name__ == '__main__':
    main()
