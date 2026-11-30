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
    # Retain median denoising unless the observed rate change is resolved.
    noise=max(floor,1.4826*float(np.median(abs(residual-np.median(residual)))))
    slope_scale=noise/max(float(np.sqrt(np.sum((x-np.mean(x))**2))),1e-12)
    changing=abs(coef[1])>cfg['slope_significance_multiplier']*slope_scale
    value=float(coef[0]) if changing else float(np.median(y))
    return dict(valid=True,yaw_rate_deg_s=value,duration_s=duration,jackknife_span_deg=spread,method='rotation_only' if sum(r.get('method')=='rotation_only' for r in samples)>=3 else 'essential',source_frames=[r['frame'] for r in samples],effective_source_frames=times.tolist(),target_frame=float(target_frame),target_pixel_window_frames=[float(target_frame-1),float(target_frame+1)],target_pixel_window_s=2*dt,available_output_frame=output_frame,estimated_rate_slope_deg_s2=float(coef[1]) if changing else 0.,residual_mae_deg_s=float(np.mean(abs(residual))),filter_mode='time_fitted' if changing else 'steady_median',slope_noise_proxy_deg_s2=slope_scale,uncertainty_calibrated=False)

def symmetric_rotation_pixels(width,height,intrinsics,observation,frame_ms):
    """Same c->c+/-1 support as symmetric image motion, local linear-rate model.

    Integrate the fitted rate separately on both half intervals, then apply
    the finite pinhole projection. No depth, motion labels, or GT required.
    """
    from prototypes.rotation_constrained_mt_v02 import rotational_displacement
    dt=frame_ms/1000;rate=observation['yaw_rate_deg_s'];slope=observation.get('estimated_rate_slope_deg_s2',0.)
    forward=rotational_displacement(width,height,intrinsics,rate+.5*slope*dt,frame_ms)
    backward=rotational_displacement(width,height,intrinsics,-rate+.5*slope*dt,frame_ms)
    return (forward-backward)/2
