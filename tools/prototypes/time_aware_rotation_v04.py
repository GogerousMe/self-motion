"""Separate causal trend support from recent level; research candidate only."""
import numpy as np
from prototypes.time_aware_rotation_v02 import symmetric_rotation_pixels


def fit(samples, target, cfg):
    dt=cfg['frame_ms']/1000;duration=cfg['observation_window_frames']*dt
    times=np.array([r['frame']-cfg['observation_window_frames']/2 for r in samples])
    x=(times-target)*dt;y=np.array([r['yaw_rate_deg_s'] for r in samples])
    floor=cfg['rate_residual_floor_deg_s'];spans=np.array([r.get('jackknife_span_deg') or 0 for r in samples])
    base=1/(floor**2+(spans/duration)**2);base/=base.max();base=np.maximum(base,.1)
    slope=float(np.median([(y[j]-y[i])/(x[j]-x[i]) for i in range(len(x)) for j in range(i+1,len(x))]))
    coef=np.array([np.median(y-slope*x),slope]);design=np.stack((np.ones(len(x)),x),axis=1)
    for _ in range(cfg['robust_iterations']):
        residual=y-design@coef;scale=max(floor,1.4826*float(np.median(abs(residual-np.median(residual)))))
        weights=base*np.minimum(1.,1.5*scale/np.maximum(abs(residual),1e-12))
        coef=np.linalg.lstsq(design*np.sqrt(weights)[:,None],y*np.sqrt(weights),rcond=None)[0]
    residual=y-design@coef;noise=max(floor,1.4826*float(np.median(abs(residual-np.median(residual)))))
    se=noise/max(float(np.sqrt(np.sum((x-np.mean(x))**2))),1e-12)
    return dict(slope=float(coef[1]),se=se,x=x,y=y,times=times,
                residual_mae=float(np.mean(abs(residual))),span=float(np.median(spans)),
                significant=abs(coef[1])>cfg['slope_significance_multiplier']*se)


def estimate_at(rows,output_frame,target_frame,cfg):
    if any(r['frame']!=i for i,r in enumerate(rows)):raise ValueError('Consecutive endpoint rows required')
    end=output_frame-1
    def take(n):return [r for r in rows[max(0,end-n+1):end+1] if r['valid']]
    recent=take(cfg['history_endpoints']);history=take(cfg['trend_history_endpoints'])
    unavailable=dict(valid=False,state='insufficient',filter_mode='unavailable',available_output_frame=output_frame,target_frame=float(target_frame))
    if len(recent)<cfg['minimum_observations']:return dict(unavailable,reason='insufficient_recent_observations')
    local=fit(recent,target_frame,cfg);times=local['times']
    if target_frame-times[-1]>cfg['maximum_extrapolation_frames'] or times[0]-target_frame>cfg['maximum_extrapolation_frames']:return dict(unavailable,reason='target_outside_recent_horizon')
    trend=fit(history,target_frame,cfg) if len(history)>=cfg['minimum_trend_observations'] else None
    dt=cfg['frame_ms']/1000;offset=abs(float(np.median(local['x'])));floor=cfg['rate_residual_floor_deg_s'];mult=cfg['slope_significance_multiplier']
    proxy=lambda f:(abs(f['slope'])+mult*f['se'])*offset
    spread=lambda y:float(np.median(abs(y-np.median(y))))
    coherent=trend is not None and spread(local['y']-trend['slope']*local['x'])<=spread(local['y'])+1e-12
    slope=0.;state='steady';mode='steady_median';source='recent'
    if local['significant']:
        slope=local['slope'];state='changing';mode='time_aligned_median'
    elif trend is not None and trend['significant'] and coherent:
        slope=trend['slope'];state='changing';mode='time_aligned_median';source='history_trend_recent_level'
    elif proxy(local)<=floor or (trend is not None and not trend['significant'] and proxy(trend)<=floor):
        source='recent' if proxy(local)<=floor else 'history_steady_recent_level'
    else:
        return dict(unavailable,reason='trend_ambiguous_at_target_time',source_frames=[r['frame'] for r in recent],trend_source_frames=[r['frame'] for r in history],local_slope=local['slope'],trend_slope=None if trend is None else trend['slope'])
    value=float(np.median(local['y']-slope*local['x']))
    return dict(valid=True,state=state,filter_mode=mode,trend_source=source,yaw_rate_deg_s=value,
                estimated_rate_slope_deg_s2=slope,duration_s=cfg['observation_window_frames']*dt,
                jackknife_span_deg=max(local['span'],local['residual_mae']*cfg['observation_window_frames']*dt),
                method='rotation_only' if sum(r.get('method')=='rotation_only' for r in recent)>=3 else 'essential',
                source_frames=[r['frame'] for r in recent],trend_source_frames=[r['frame'] for r in history],
                effective_source_frames=times.tolist(),target_frame=float(target_frame),
                target_pixel_window_frames=[float(target_frame-1),float(target_frame+1)],target_pixel_window_s=2*dt,
                available_output_frame=output_frame,residual_mae_deg_s=local['residual_mae'],
                local_slope_deg_s2=local['slope'],trend_slope_deg_s2=None if trend is None else trend['slope'],
                local_timing_bias_proxy_deg_s=proxy(local),trend_coherent=coherent,uncertainty_calibrated=False)
