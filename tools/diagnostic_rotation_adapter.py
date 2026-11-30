"""Offline direction compensation with explicit pixel-motion scale observation."""
import numpy as np
import cv2

def filtered_observation(rows,index,cfg):
    # rows must already be whitelisted estimated observations, never scoring GT.
    if index<0:return None
    recent=[r for r in rows[max(0,index-cfg['history_frames']+1):index+1] if r['valid']]
    if len(recent)<cfg['history_min_valid'] or index-recent[-1]['frame']>cfg['maximum_prediction_gap_frames']:return dict(valid=False,reason='insufficient_recent_rotation_observations')
    rates=[r['yaw_rate_deg_s'] for r in recent];spans=[r['jackknife_span_deg'] for r in recent if r.get('jackknife_span_deg') is not None];duration=recent[-1].get('duration_s',.416)
    rotation_only=sum(r.get('method')=='rotation_only' for r in recent)>=cfg['history_min_valid']
    return dict(valid=True,yaw_rate_deg_s=float(np.median(rates)),duration_s=duration,jackknife_span_deg=float(np.median(spans)) if spans else None,method='rotation_only' if rotation_only else 'essential',source_frames=[r['frame'] for r in recent],source_observation_gap=index-recent[-1]['frame'],history_filter='causal median, not instantaneous rotation; extra lag retained',rate_range_deg_s=[float(min(rates)),float(max(rates))])

def rotational_displacement(width,height,k,yaw_rate_deg_s,frame_ms):
    angle=-np.deg2rad(yaw_rate_deg_s*frame_ms/1000);r=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    y,x=np.indices((height,width),dtype=float);rays=np.stack(((x-k['cx_px'])/k['fx_px'],(y-k['cy_px'])/k['fy_px'],np.ones_like(x)),axis=-1);q=rays@r.T
    return np.stack((k['fx_px']*q[...,0]/q[...,2]+k['cx_px']-x,k['fy_px']*q[...,1]/q[...,2]+k['cy_px']-y)).astype('f4')

def image_displacement(previous,current,cfg):
    f=cv2.calcOpticalFlowFarneback(previous,current,None,.5,4,21,5,7,1.5,0);b=cv2.calcOpticalFlowFarneback(current,previous,None,.5,4,21,5,7,1.5,0);y,x=np.indices(previous.shape,dtype='f4');u=x+f[...,0];v=y+f[...,1];back=cv2.remap(b,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    consistent=np.linalg.norm(f+back,axis=2)<=cfg['flow_fb_absolute_px']+cfg['flow_fb_relative']*np.linalg.norm(f,axis=2)
    valid=consistent&np.isfinite(f).all(axis=2)&(u>=1)&(u<previous.shape[1]-2)&(v>=1)&(v<previous.shape[0]-2)
    return np.moveaxis(f,-1,0),valid

def compensate(vectors,confidence,flow_px,scale_valid,intrinsics,observation,cfg,reference_direction=False,rotation_pixels=None):
    v=np.asarray(vectors,dtype='f4');h,w=v.shape[1:];flow=np.asarray(flow_px,dtype='f4');prob=np.asarray(confidence,dtype='f4')
    if v.shape!=(2,h,w) or flow.shape!=v.shape or prob.shape!=(h,w):raise ValueError('Matching2HW/HW arrays required')
    if not np.isfinite(v).all() or not np.isfinite(flow).all() or not np.isfinite(prob).all():raise ValueError('Finite inputs required')
    amplitude=np.linalg.norm(v,axis=0);weight=amplitude*prob;denom=max(float(weight.sum()),1e-12);diag=dict(applied=False,reason='missing_rotation_observation',rotation_dominant=False,scale_weight_fraction=0.,reference_direction=reference_direction)
    if observation is None or not observation['valid']:return v.copy(),diag
    rate=observation['yaw_rate_deg_s'];duration=observation.get('duration_s',.416);span=observation.get('jackknife_span_deg');sensitivity=0 if span is None else span/duration;trigger=max(cfg['minimum_rotation_deg_s'],cfg['sensitivity_multiplier']*sensitivity)
    diag.update(estimated_yaw_rate_deg_s=float(rate),trigger_deg_s=float(trigger))
    if abs(rate)<=trigger:diag['reason']='rotation_not_resolved';return v.copy(),diag
    if observation.get('method')=='rotation_only':
        diag.update(reason='rotation_only_image_model',rotation_dominant=True)
        return v.copy(),diag
    norm_flow=np.linalg.norm(flow,axis=0);valid=np.asarray(scale_valid,dtype=bool)&(norm_flow>=cfg['minimum_pixel_flow']);fraction=float(weight[valid].sum()/denom);diag['scale_weight_fraction']=fraction
    if fraction<cfg['minimum_scale_weight_fraction']:diag['reason']='insufficient_pixel_scale';return v.copy(),diag
    rot=rotational_displacement(w,h,intrinsics,rate,cfg['frame_ms']) if rotation_pixels is None else rotation_pixels;image_residual=flow-rot;ratio=float((weight[valid]*np.linalg.norm(image_residual[:,valid],axis=0)).sum()/max(float((weight[valid]*norm_flow[valid]).sum()),1e-12));diag['image_residual_ratio']=ratio
    if ratio<cfg['rotation_dominant_residual_ratio']:diag.update(reason='rotation_dominant',rotation_dominant=True);return v.copy(),diag
    # Scalar pixel displacement is observed from images, not inferred from MT amplitude.
    unit=v/np.maximum(amplitude,1e-12)[None];physical=flow if reference_direction else unit*norm_flow[None];residual=physical-rot;length=np.linalg.norm(residual,axis=0);valid &= length>=cfg['minimum_pixel_flow']
    output=v.copy();output[:,valid]=residual[:,valid]/length[valid]*amplitude[valid]
    assert np.allclose(np.linalg.norm(output,axis=0),amplitude,atol=1e-6)
    diag.update(applied=True,reason='estimated_rotation_compensated',replaced_weight_fraction=float(weight[valid].sum()/denom),units='Image and rotation displacements px/frame; output retains native dimensionless MT magnitude')
    return output,diag
