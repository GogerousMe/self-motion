"""Causal window-aware rotation interpolation; independent research interface."""
import numpy as np

def estimate_at(rows,output_frame,target_frame,cfg):
    end=output_frame-1;start=max(0,end-cfg['history_endpoints']+1);dt=cfg['frame_ms']/1000;half=cfg['observation_window_frames']/2
    samples=[r for r in rows[start:end+1] if r['valid']]
    if len(samples)<cfg['minimum_observations']:return dict(valid=False,reason='insufficient_time_stamped_observations')
    times=np.array([r['frame']-half for r in samples]);x=(times-target_frame)*dt
    if target_frame-times[-1]>cfg['maximum_extrapolation_frames']:return dict(valid=False,reason='target_outside_prediction_horizon')
    y=np.array([r['yaw_rate_deg_s'] for r in samples]);duration=cfg['observation_window_frames']*dt;spans=np.array([r.get('jackknife_span_deg') or 0 for r in samples]);floor=cfg['rate_residual_floor_deg_s'];base=1/(floor**2+(spans/duration)**2);base/=base.max();base=np.maximum(base,.1)
    design=np.stack((np.ones(len(x)),x),axis=1);slopes=[(y[j]-y[i])/(x[j]-x[i]) for i in range(len(x)) for j in range(i+1,len(x)) if x[j]!=x[i]];slope=float(np.median(slopes));coef=np.array([np.median(y-slope*x),slope])
    for _ in range(cfg['robust_iterations']):
        residual=y-design@coef;scale=max(floor,1.4826*float(np.median(abs(residual-np.median(residual)))));weights=base*np.minimum(1.,1.5*scale/np.maximum(abs(residual),1e-12));coef=np.linalg.lstsq(design*np.sqrt(weights)[:,None],y*np.sqrt(weights),rcond=None)[0]
    residual=y-design@coef;spread=max(float(np.median(spans)),float(np.median(abs(residual)))*duration)
    return dict(valid=True,yaw_rate_deg_s=float(coef[0]),duration_s=duration,jackknife_span_deg=spread,method='rotation_only' if sum(r.get('method')=='rotation_only' for r in samples)>=3 else 'essential',source_frames=[r['frame'] for r in samples],effective_source_frames=times.tolist(),target_frame=float(target_frame),available_output_frame=output_frame,estimated_rate_slope_deg_s2=float(coef[1]),residual_mae_deg_s=float(np.mean(abs(residual))),uncertainty_calibrated=False)
