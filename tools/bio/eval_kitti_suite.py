"""Multi-sequence zero-shot KITTI Odometry evaluator for Bio-Vision B8.

Runs a single frozen zero-shot Bio-Vision B8 configuration across multiple
KITTI Odometry sequences (e.g., 00, 01, 04, 05, 06, 09) using each sequence's
pre-exported Metric3D depth.npz directory, and writes both per-sequence
artifacts (compatible with ``score_kitti_compare_v01.py``) and a unified
multi-sequence summary table (``suite_summary.csv`` and ``suite_report.md``).

Example server usage (after exporting Metric3D depth for each sequence):
  PYTHONPATH=src python tools/bio/eval_kitti_suite.py --seqs 00 01 04 05 06 09
  PYTHONPATH=src python tools/bio/eval_kitti_suite.py --seqs 00 01 04 05 06 09 --with-spiking
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import numpy as np

TOOLS_BIO = Path(__file__).resolve().parent
ROOT = TOOLS_BIO.parents[1]
for p in (str(ROOT / 'src'), str(TOOLS_BIO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_kitti09  # noqa: E402

DEFAULT_RGB_DIR = Path('/data/workspace/WYQ/datasets/KITTI/rgb')
DEFAULT_POSES_DIR = Path('/data/workspace/WYQ/datasets/KITTI/KITTI_POSE/dataset/poses')
DEFAULT_EXPORTS_DIR = Path('/data/workspace/WYQ/mstd/code/exports')

SEQ_DESCRIPTIONS = {
    '00': '城市密集街区 + 频繁 90° 急弯',
    '01': '高速公路极端高速 (15~25 m/s)',
    '02': '郊区长程综合弯道',
    '03': '乡村窄路中低速',
    '04': '长直道 + 前方动态车辆',
    '05': '密集住宅区 + 90° 路口闭环',
    '06': '宽阔直道 + 掉头环路',
    '07': '紧凑城区多路口启停',
    '08': '混合城乡多弯道',
    '09': '郊区综合弯道 + 中高速',
    '10': '丘陵弯道与坡度变化',
}


def find_depth_dir(exports_dir: Path, seq_id: str) -> Path:
    """Locate the latest completed Metric3D depth export directory for ``kitti_<seq_id>``."""
    patterns = [
        f'*__kitti_{seq_id}_metric3d_full__v*',
        f'*__kitti_{seq_id}_metric3d*__v*',
    ]
    cands: List[Path] = []
    for pat in patterns:
        cands.extend(p for p in exports_dir.glob(pat) if (p / 'depth.npz').is_file())
    if not cands:
        raise FileNotFoundError(
            f'No Metric3D depth.npz found for sequence {seq_id} under {exports_dir}. '
            f'Export depth first with kitti_compare_v01.py --action depth.'
        )
    return sorted(set(cands))[-1]


def run_kitti_suite(
    *,
    seqs: Sequence[str],
    rgb_dir: Path = DEFAULT_RGB_DIR,
    poses_dir: Path = DEFAULT_POSES_DIR,
    exports_dir: Path = DEFAULT_EXPORTS_DIR,
    out_root: Path | None = None,
    mode: str = 'full',
    frontend: str = 'reichardt_b8',
    rf_mode: str = 'cross5',
    mstd_top_k: int = 16,
    outer_u_max_px: float = 16.0,
    vz_max_m_s: float = 32.5,
    yaw_max_deg_s: float = 45.0,
    dynamics: str = 'adaptive',
    with_spiking: bool = False,
    verify_depth_hash: bool = True,
    verify_rgb_hash: bool = False,
) -> dict:
    """Evaluate a frozen Bio-Vision B8 configuration across multiple KITTI sequences."""
    seq_ids = [f'{int(s):02d}' for s in seqs]
    if out_root is None:
        out_root = ROOT / 'outputs' / 'bio_kitti_suite' / f'{eval_kitti09.make_stamp()}__kitti_suite_{frontend}_{mode}__v01'
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Pre-validate that every requested sequence has rgb.zip, poses.txt, and Metric3D depth.npz
    resolved: List[Dict[str, Path | str]] = []
    missing_msgs: List[str] = []
    for sid in seq_ids:
        rgb_zip = Path(rgb_dir) / f'{sid}.zip'
        poses_path = Path(poses_dir) / f'{sid}.txt'
        if not rgb_zip.is_file():
            missing_msgs.append(f'seq {sid}: missing RGB zip {rgb_zip}')
            continue
        if not poses_path.is_file():
            missing_msgs.append(f'seq {sid}: missing poses {poses_path}')
            continue
        try:
            depth_dir = find_depth_dir(Path(exports_dir), sid)
        except FileNotFoundError as exc:
            missing_msgs.append(str(exc))
            continue
        resolved.append(dict(seq_id=sid, rgb_zip=rgb_zip, poses_path=poses_path, depth_dir=depth_dir))

    if missing_msgs:
        raise FileNotFoundError('Missing inputs for KITTI suite:\n  - ' + '\n  - '.join(missing_msgs))

    suite_rows: List[dict] = []
    for item in resolved:
        sid = str(item['seq_id'])
        seq_out = out_root / f'kitti_{sid}'
        print(f'\n================ KITTI {sid} ({SEQ_DESCRIPTIONS.get(sid, "")}) ================', flush=True)
        res = eval_kitti09.run_kitti_bio_evaluation(
            rgb_zip=Path(item['rgb_zip']),
            poses_path=Path(item['poses_path']),
            depth_dir=Path(item['depth_dir']),
            out_dir=seq_out,
            mode=mode,
            frontend=frontend,
            rf_mode=rf_mode,
            mstd_top_k=mstd_top_k,
            outer_u_max_px=outer_u_max_px,
            vz_max_m_s=vz_max_m_s,
            yaw_max_deg_s=yaw_max_deg_s,
            dynamics=dynamics,
            with_spiking=with_spiking,
            verify_depth_hash=verify_depth_hash,
            verify_rgb_hash=verify_rgb_hash,
        )
        sm = res['summary']
        # Compute correlation & median ratio from continuous.csv
        with (seq_out / 'continuous.csv').open('r', encoding='utf-8-sig', newline='') as f:
            crows = list(csv.DictReader(f))
        vz_p = np.array([float(r['vz']) for r in crows])
        vz_g = np.array([float(r['vz_gt']) for r in crows])
        om_p = np.array([float(r['omega']) for r in crows])
        om_g = np.array([float(r['omega_gt']) for r in crows])
        vz_r = float(np.corrcoef(vz_p, vz_g)[0, 1]) if np.std(vz_g) > 1e-6 else float('nan')
        om_r = float(np.corrcoef(om_p, om_g)[0, 1]) if np.std(om_g) > 1e-6 else float('nan')
        pos_m = vz_g > 1.0
        vz_ratio = float(np.median(vz_p[pos_m] / vz_g[pos_m])) if pos_m.any() else float('nan')

        spk = sm.get('spiking') or {}
        suite_rows.append(dict(
            sequence=f'kitti_{sid}',
            scene=SEQ_DESCRIPTIONS.get(sid, ''),
            frames=int(sm['n']),
            valid=int(sm['valid']),
            vz_gt_max=float(vz_g.max()),
            yaw_gt_max=float(np.abs(om_g).max()),
            vz_mae=float(sm['vz_mae']),
            vz_p95=float(sm['vz_p95']),
            vz_bias=float(sm['vz_bias']),
            vz_ratio_p50=vz_ratio,
            vz_corr=vz_r,
            vz_leaky_mae=float(
            sm['variants'].get('pass2_recurrent_leaky', sm['variants'].get('spiking_v1_mt_rate_mstd', {'vz_mae': sm['vz_mae']}))['vz_mae']
        ),
            omega_mae=float(sm['omega_mae']),
            omega_p95=float(sm['omega_p95']),
            omega_bias=float(sm['omega_bias']),
            omega_corr=om_r,
            compute_ms_p50=float(sm['compute_ms_p50']),
            spk_vz_mae=spk.get('vz_col20_mae_mean', float('nan')),
            spk_vz_hz=spk.get('vz_mean_exc_hz', float('nan')),
            spk_yaw_mae=spk.get('yaw_col10_mae_mean', float('nan')),
            spk_yaw_hz=spk.get('yaw_mean_exc_hz', float('nan')),
        ))

    # Write suite_summary.csv
    with (out_root / 'suite_summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(suite_rows[0].keys()))
        w.writeheader()
        w.writerows(suite_rows)

    # Frame-weighted & macro averages
    weights = np.array([r['valid'] for r in suite_rows], dtype=np.float64)
    w_norm = weights / max(weights.sum(), 1.0)
    macro_vz = float(np.mean([r['vz_mae'] for r in suite_rows]))
    macro_om = float(np.mean([r['omega_mae'] for r in suite_rows]))
    weighted_vz = float(np.sum([r['vz_mae'] * w for r, w in zip(suite_rows, w_norm)]))
    weighted_om = float(np.sum([r['omega_mae'] * w for r, w in zip(suite_rows, w_norm)]))

    summary_payload = dict(
        frontend=frontend,
        rf_mode=rf_mode,
        dynamics=dynamics,
        outer_u_max_px=outer_u_max_px,
        vz_max_m_s=vz_max_m_s,
        yaw_max_deg_s=yaw_max_deg_s,
        with_spiking=with_spiking,
        total_frames=int(weights.sum()),
        macro_avg=dict(vz_mae=macro_vz, omega_mae=macro_om),
        frame_weighted_avg=dict(vz_mae=weighted_vz, omega_mae=weighted_om),
        sequences=suite_rows,
    )
    (out_root / 'suite_summary.json').write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding='utf-8')

    # Write unified markdown report
    lines = [
        f'# KITTI Odometry 多序列零调参盲测总报告（Bio-Vision B8, {mode}）',
        '',
        f'- 统一冻结参数：`frontend={frontend}`, `rf_mode={rf_mode}`, `dynamics={dynamics}`, '
        f'`outer_u_max={outer_u_max_px} px/f`, `vz_max={vz_max_m_s} m/s`, `yaw_max=±{yaw_max_deg_s} °/s`（全程零训练、零跨序列调参）',
        f'- 评估总中心帧数：`{int(weights.sum())}` 帧（`{len(suite_rows)}` 个序列）',
        f'- 序列宏平均（Macro Avg）：**`Vz MAE = {macro_vz:.3f} m/s`**, **`Yaw MAE = {macro_om:.3f} °/s`**',
        f'- 帧加权平均（Frame-Weighted Avg）：**`Vz MAE = {weighted_vz:.3f} m/s`**, **`Yaw MAE = {weighted_om:.3f} °/s`**',
        '',
        '| 序列 | 场景特征 | 覆盖帧 | Max Vz / \\|Yaw\\| | Vz MAE (m/s) | Vz P95 | Vz 偏差 | Vz r | Yaw MAE (°/s) | Yaw P95 | Yaw r | CPU (ms/f) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in suite_rows:
        lines.append(
            f"| {r['sequence']} | {r['scene']} | {r['valid']}/{r['frames']} | "
            f"{r['vz_gt_max']:.1f} / {r['yaw_gt_max']:.1f} | "
            f"**{r['vz_mae']:.3f}** | {r['vz_p95']:.3f} | {r['vz_bias']:+.3f} | {r['vz_corr']:.3f} | "
            f"**{r['omega_mae']:.3f}** | {r['omega_p95']:.3f} | {r['omega_corr']:.4f} | {r['compute_ms_p50']:.1f} |"
        )
    lines.append(
        f"| **Macro Avg** | {len(suite_rows)} 序列宏平均 | {int(weights.sum())} | - | "
        f"**{macro_vz:.3f}** | - | - | - | **{macro_om:.3f}** | - | - | - |"
    )
    lines.append(
        f"| **Weighted Avg** | 按帧数加权 | {int(weights.sum())} | - | "
        f"**{weighted_vz:.3f}** | - | - | - | **{weighted_om:.3f}** | - | - | - |"
    )

    if with_spiking:
        lines += [
            '',
            '## Izhikevich E/I 脉冲微柱验证汇总（3 seeds）',
            '',
            '| 序列 | Rate Vz MAE | Spiking Vz MAE (col20) | Vz Hz | Rate Yaw MAE | Spiking Yaw MAE (col10) | Yaw Hz |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for r in suite_rows:
            lines.append(
                f"| {r['sequence']} | {r['vz_mae']:.3f} | {r['spk_vz_mae']:.3f} | {r['spk_vz_hz']:.1f} | "
                f"{r['omega_mae']:.3f} | {r['spk_yaw_mae']:.3f} | {r['spk_yaw_hz']:.1f} |"
            )

    (out_root / 'suite_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(
        f'\n[SUITE DONE] {len(suite_rows)} seqs ({int(weights.sum())} frames) | '
        f'Macro: Vz={macro_vz:.3f} m/s, Yaw={macro_om:.3f} deg/s | '
        f'Weighted: Vz={weighted_vz:.3f} m/s, Yaw={weighted_om:.3f} deg/s',
        flush=True,
    )
    print(f'[SAVED] {out_root / "suite_report.md"}', flush=True)
    return dict(out_root=str(out_root), summary=summary_payload)


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Batch zero-shot Bio-Vision B8 evaluator across KITTI Odometry sequences.')
    p.add_argument('--seqs', nargs='+', default=['00', '01', '04', '05', '06', '09'], help='KITTI sequence IDs')
    p.add_argument('--rgb-dir', type=Path, default=DEFAULT_RGB_DIR, help='Directory containing <seq>.zip archives')
    p.add_argument('--poses-dir', type=Path, default=DEFAULT_POSES_DIR, help='Directory containing <seq>.txt poses')
    p.add_argument('--exports-dir', type=Path, default=DEFAULT_EXPORTS_DIR, help='Directory containing Metric3D depth exports')
    p.add_argument('--out-root', type=Path, default=None, help='Optional output root directory')
    p.add_argument('--mode', choices=('smoke', 'full'), default='full')
    p.add_argument('--frontend', choices=('spiking_b82', 'reichardt_b8', 'hermite_b7'), default='spiking_b82')
    p.add_argument('--rf-mode', choices=('cross5', 'point1', 'box9'), default='cross5')
    p.add_argument('--mstd-top-k', type=int, default=16)
    p.add_argument('--outer-u-max', type=float, default=16.0)
    p.add_argument('--vz-max', type=float, default=32.5)
    p.add_argument('--yaw-max', type=float, default=45.0)
    p.add_argument('--dynamics', choices=('instant', 'leaky', 'adaptive', 'shunting'), default='adaptive')
    p.add_argument('--with-spiking', action='store_true')
    p.add_argument('--no-verify-depth-hash', action='store_true')
    p.add_argument('--verify-rgb-hash', action='store_true')
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_cli().parse_args(argv)
    run_kitti_suite(
        seqs=args.seqs,
        rgb_dir=args.rgb_dir,
        poses_dir=args.poses_dir,
        exports_dir=args.exports_dir,
        out_root=args.out_root,
        mode=args.mode,
        frontend=args.frontend,
        rf_mode=args.rf_mode,
        mstd_top_k=args.mstd_top_k,
        outer_u_max_px=args.outer_u_max,
        vz_max_m_s=args.vz_max,
        yaw_max_deg_s=args.yaw_max,
        dynamics=args.dynamics,
        with_spiking=args.with_spiking,
        verify_depth_hash=not args.no_verify_depth_hash,
        verify_rgb_hash=args.verify_rgb_hash,
    )


if __name__ == '__main__':
    main()
