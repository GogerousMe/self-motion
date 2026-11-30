"""Three-state causal timing candidate; no truth, labels, or persistent feedback."""
import numpy as np
from prototypes.time_aware_rotation_v02 import estimate_at as previous_estimate
from prototypes.time_aware_rotation_v02 import symmetric_rotation_pixels


def estimate_at(rows, output_frame, target_frame, cfg):
    # Reuse the unchanged robust fit and its significance/noise proxy.
    old = previous_estimate(rows, output_frame, target_frame, cfg)
    if not old['valid']:
        return dict(old, state='insufficient', filter_mode='unavailable')
    end = output_frame - 1
    start = max(0, end - cfg['history_endpoints'] + 1)
    samples = [r for r in rows[start:end+1] if r['valid']]
    if any(r['frame'] != i for i, r in enumerate(rows)):
        raise ValueError('Rows must be ordered consecutive endpoint frames')
    times = np.array([r['frame'] - cfg['observation_window_frames']/2 for r in samples])
    if target_frame < times[0] - cfg['maximum_extrapolation_frames']:
        return dict(valid=False, state='insufficient', reason='target_before_supported_horizon', filter_mode='unavailable')
    dt = cfg['frame_ms']/1000
    x = (times - target_frame)*dt
    y = np.array([r['yaw_rate_deg_s'] for r in samples])
    duration = cfg['observation_window_frames']*dt
    spans = np.array([r.get('jackknife_span_deg') or 0 for r in samples])
    floor = cfg['rate_residual_floor_deg_s']
    base = 1/(floor**2+(spans/duration)**2)
    base /= base.max(); base = np.maximum(base, .1)
    design = np.stack((np.ones(len(x)), x), axis=1)
    slopes = [(y[j]-y[i])/(x[j]-x[i]) for i in range(len(x)) for j in range(i+1,len(x)) if x[j] != x[i]]
    slope = float(np.median(slopes))
    coef = np.array([np.median(y-slope*x), slope])
    for _ in range(cfg['robust_iterations']):
        residual = y-design@coef
        scale = max(floor, 1.4826*float(np.median(abs(residual-np.median(residual)))))
        weights = base*np.minimum(1., 1.5*scale/np.maximum(abs(residual), 1e-12))
        coef = np.linalg.lstsq(design*np.sqrt(weights)[:,None], y*np.sqrt(weights), rcond=None)[0]
    slope = float(coef[1])
    median_offset = abs(float(np.median(x)))
    slope_upper = abs(slope) + cfg['slope_significance_multiplier']*old['slope_noise_proxy_deg_s2']
    bias_proxy = slope_upper*median_offset
    common = dict(old, median_to_target_s=median_offset, steady_timing_bias_proxy_deg_s=bias_proxy,
                  fitted_slope_deg_s2=slope, uncertainty_calibrated=False)
    if old['filter_mode'] == 'time_fitted':
        aligned = y-slope*x
        return dict(common, state='changing', filter_mode='time_aligned_median',
                    yaw_rate_deg_s=float(np.median(aligned)), estimated_rate_slope_deg_s2=slope)
    if bias_proxy <= floor:
        return dict(common, state='steady', filter_mode='steady_median')
    # Do not expose a plausible-looking compensating rate when evidence is ambiguous.
    return dict(valid=False, state='insufficient', filter_mode='unavailable',
                reason='trend_ambiguous_at_target_time', source_frames=old['source_frames'],
                target_frame=float(target_frame), available_output_frame=output_frame,
                median_to_target_s=median_offset, steady_timing_bias_proxy_deg_s=bias_proxy,
                fitted_slope_deg_s2=slope, uncertainty_calibrated=False)
