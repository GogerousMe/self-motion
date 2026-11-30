"""Paired motion diagnostics with external references and explicit readout units."""
import numpy as np


def projected_activity(rates, projection, input_weight=1.0):
    rates = np.asarray(rates)
    if rates.ndim != 4 or rates.shape[:2] != (3, 28):
        raise ValueError('SFYX raw filter rates required')
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('finite nonnegative rates required')
    scale_weights = np.asarray(projection.scale_weights,dtype=rates.dtype)[:,None,None,None]
    weights = np.asarray(projection.weights,dtype=rates.dtype)
    scaled = (rates*scale_weights).sum(axis=0)
    signed = np.einsum('fyx,fd->dyx', scaled, weights,optimize=True)
    signed *= projection.gain * input_weight
    return signed, rate_activity(np.maximum(signed, 0))


def rate_activity(rates):
    rates = np.asarray(rates)
    if rates.ndim != 3 or rates.shape[0] != 8 or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('finite nonnegative eight-direction rates required')
    if rates.dtype.kind!='f':
        rates = rates.astype(np.float64)
    maximum = np.maximum(rates.max(axis=0),np.finfo(rates.dtype).tiny)
    scaled = rates/maximum
    return scaled/(scaled.sum(axis=0)+1/maximum)


def vectors_from_activity(activity, angles):
    activity = np.asarray(activity)
    units = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    return np.einsum('dyx,dc->yxc', activity, units)


def sample_field(field, positions):
    """Bilinear YX or YXC samples at pixel-center coordinates."""
    field = np.asarray(field)
    positions = np.asarray(positions).reshape(-1, 2)
    if not len(positions):
        return np.empty((0, *field.shape[2:]), dtype=field.dtype)
    x, y = positions.T
    if (x < 0).any() or (y < 0).any() or (x > field.shape[1]-1).any() or (y > field.shape[0]-1).any():
        raise ValueError('sample coordinates outside field')
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, field.shape[1]-1), np.minimum(y0+1, field.shape[0]-1)
    ax, ay = x-x0, y-y0
    if field.ndim == 3:
        ax, ay = ax[:, None], ay[:, None]
    return ((1-ay)*((1-ax)*field[y0, x0]+ax*field[y0, x1])
            + ay*((1-ax)*field[y1, x0]+ax*field[y1, x1]))


def motion_reference(case, truth, frame, width, height, border=6, minimum_displacement=.05):
    """Reference ending at the processed frame, from independently stored motion."""
    scale = width/160 if case.get('phase')==2 else 1
    minimum_displacement *= scale
    lower = (border+.5)*scale-.5
    right = ((width/scale)-border+.5)*scale-.5
    bottom = ((height/scale)-border+.5)*scale-.5
    if case['kind'] in ('translation', 'static'):
        y, x = np.mgrid[border:int(height/scale)-border, border:int(width/scale)-border]
        positions = (np.column_stack((x.ravel(), y.ravel()))+.5)*scale-.5
        displacement = np.array(truth[frame]['displacement_to_current_px'])
        vectors = np.broadcast_to(displacement, positions.shape).copy()
    else:
        positions, vectors = [], []
        if frame:
            previous = {point['id']: point for point in truth[frame-1]['sparse_flow_to_next_frame']}
            for point in truth[frame]['sparse_flow_to_next_frame']:
                before = previous.get(point['id'])
                if before is None or before['du_px'] is None:
                    continue
                x, y = point['u_px'], point['v_px']
                if not lower <= x < right or not lower <= y < bottom:
                    continue
                if max(abs(before['u_px']+before['du_px']-x), abs(before['v_px']+before['dv_px']-y)) > 1e-6:
                    raise ValueError('point identity or reference interval mismatch')
                positions.append((x, y))
                vectors.append((before['du_px'], before['dv_px']))
        positions = np.asarray(positions).reshape(-1, 2)
        vectors = np.asarray(vectors).reshape(-1, 2)
    moving = np.linalg.norm(vectors, axis=1) >= minimum_displacement
    return positions, vectors, moving


def direction_samples(activity, angles, positions, reference, moving,
                      evidence_threshold=.02, coherence_threshold=.2):
    values = sample_field(np.moveaxis(activity, 0, -1), positions)
    units = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    vectors = values @ units
    amplitude = np.linalg.norm(vectors, axis=1)
    total = values.sum(axis=1)
    valid = (amplitude >= evidence_threshold) & (amplitude/np.maximum(total, 1e-12) >= coherence_threshold)
    denominator = amplitude*np.linalg.norm(reference, axis=1)
    defined = moving & (denominator > 1e-12)
    cosine = np.divide((vectors*reference).sum(axis=1), denominator,
                       out=np.zeros(len(values)), where=denominator > 1e-12)
    error = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    displacement = np.linalg.norm(reference, axis=1)
    static = displacement < 1e-12
    return dict(error=error, defined=defined, valid=valid & moving, moving=moving,
                static=static, false_motion=valid & static, magnitude=amplitude, displacement=displacement)


def direction_summary(samples):
    error = np.concatenate([sample['error'][sample['valid']] for sample in samples]) if samples else np.array([])
    all_error = np.concatenate([sample['error'][sample['defined']] for sample in samples]) if samples else np.array([])
    references = sum(int(sample['moving'].sum()) for sample in samples)
    static = sum(int(sample['static'].sum()) for sample in samples)
    false_motion = sum(int(sample['false_motion'].sum()) for sample in samples)
    bins = []
    for low,high in ((.05,.25),(.25,.5),(.5,1),(1,2),(2,4),(4,float('inf'))):
        selected = [(sample,(sample['displacement']>=low)&(sample['displacement']<high)&sample['moving']) for sample in samples]
        count = sum(int(mask.sum()) for _,mask in selected)
        errors = np.concatenate([sample['error'][mask&sample['valid']] for sample,mask in selected]) if selected else np.array([])
        bins.append(dict(min_px=low,max_px=high if np.isfinite(high) else None,reference_samples=count,
                         coverage=len(errors)/count if count else None,mae_deg=float(errors.mean()) if len(errors) else None))
    return dict(reference_samples=references, accepted_samples=len(error),displacement_bins=bins,
                direction_mae_deg=float(error.mean()) if len(error) else None,
                direction_p95_deg=float(np.percentile(error, 95)) if len(error) else None,
                all_defined_mae_deg=float(all_error.mean()) if len(all_error) else None,
                direction_coverage=len(error)/references if references else None,
                correct_and_valid_fraction=float((error <= 22.5).sum()/references) if references else None,
                static_samples=static, static_false_motion_fraction=false_motion/static if static else None)
