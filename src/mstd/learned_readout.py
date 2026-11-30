"""Independent, supervised local-direction readout; no legacy projection weights."""
import numpy as np

DIRECTIONS = -np.arange(8)*np.pi/4
UNITS = np.column_stack((np.cos(DIRECTIONS), np.sin(DIRECTIONS)))

def eight_activity(vectors):
    """Nonnegative eight-channel evidence; synthesis equals 2*v (no snapping)."""
    v = np.asarray(vectors, dtype=np.float64)
    if v.shape[-1] != 2 or not np.isfinite(v).all():
        raise ValueError('finite (...,2) direction evidence required')
    return np.maximum(v @ UNITS.T, 0)

def fit_ridge(features, targets, weights, regularization):
    x,y,w = (np.asarray(v,dtype=np.float64) for v in (features,targets,weights))
    if x.ndim!=2 or x.shape[1]!=28 or y.shape!=(len(x),2) or w.shape!=(len(x),):
        raise ValueError('N28 features, N2 targets, N weights required')
    if not all(np.isfinite(v).all() for v in (x,y,w)) or (w<=0).any() or regularization<=0:
        raise ValueError('finite inputs and positive weights/regularization required')
    w=w/w.sum();mean=w@x;scale=np.sqrt(w@((x-mean)**2));scale[scale<1e-8]=1
    z=(x-mean)/scale;bias=w@y
    coefficient=np.linalg.solve(z.T@(z*w[:,None])+regularization*np.eye(28),z.T@((y-bias)*w[:,None]))
    # Fold training-only normalization into weights for nonnegative raw V1 rates.
    raw_weights=coefficient/scale[:,None];raw_bias=bias-mean@raw_weights
    return dict(schema='mstd-independent-direction-v1',weights_28x2=raw_weights.tolist(),bias_2=raw_bias.tolist(),
                feature_mean=mean.tolist(),feature_scale=scale.tolist(),regularization=regularization,
                directions_rad=DIRECTIONS.tolist(),units='dimensionless direction evidence',
                synthesis_factor=2.,gate_vector_convention='v_hat before eight-channel synthesis; (activity @ units)/2 recovers v_hat',
                weights_28x8=(raw_weights@UNITS.T).tolist(),bias_8=(raw_bias@UNITS.T).tolist())

def predict(model,features):
    if model.get('schema')!='mstd-independent-direction-v1':raise ValueError('unsupported learned readout')
    x=np.asarray(features);w=np.asarray(model['weights_28x2']);b=np.asarray(model['bias_2'])
    if w.shape!=(28,2) or b.shape!=(2,) or x.shape[-1]!=28:raise ValueError('readout dimensions mismatch')
    result=x@w+b
    if not np.isfinite(result).all():raise ValueError('nonfinite prediction')
    return result

def balanced_weights(case_ids,cases,static_fraction=.25):
    ids=np.asarray(case_ids);weights=np.empty(len(ids),np.float64)
    for moving,fraction in [(True,1-static_fraction),(False,static_fraction)]:
        present=[i for i in np.unique(ids) if bool(cases[int(i)]['moving'])==moving]
        if not present:raise ValueError('moving and static cases both required')
        for i in present:
            mask=ids==i;weights[mask]=fraction/len(present)/mask.sum()
    return weights

def select_readout(features_by_radius,targets,case_ids,cases,regularizations=(.0001,.01,1.),static_fraction=.25):
    """Select radius/ridge and calibrate threshold using validation only."""
    ids=np.asarray(case_ids);y=np.asarray(targets)
    split=np.array([cases[int(i)]['split'] for i in ids])
    train=split=='train';val=split=='validation'
    if not train.any() or not val.any():raise ValueError('train/validation samples required')
    wt=balanced_weights(ids[train],cases,static_fraction);wv=balanced_weights(ids[val],cases,static_fraction)
    candidates=[];best=None
    for radius,x in sorted(features_by_radius.items()):
        for ridge in regularizations:
            model=fit_ridge(x[train],y[train],wt,ridge);prediction=predict(model,x[val])
            score=float(wv@np.sum((prediction-y[val])**2,axis=1))
            candidates.append(dict(radius=radius,regularization=ridge,validation_weighted_mse=score))
            if best is None or score<best[0]:best=(score,model,radius,prediction)
    _,model,radius,prediction=best
    static=np.array([not cases[int(i)]['moving'] for i in ids[val]])
    threshold=weighted_quantile(np.linalg.norm(prediction[static],axis=1),wv[static],.95)
    model.update(radius=radius,confidence_threshold=threshold,threshold_rule='weighted validation static 95th percentile; strict >',
                 selection=dict(candidates=candidates,training_case_ids=np.unique(ids[train]).tolist(),validation_case_ids=np.unique(ids[val]).tolist(),
                                test_used_for_selection=False,static_loss_fraction=static_fraction))
    return model

def weighted_quantile(values,weights,q):
    values,weights=np.asarray(values),np.asarray(weights)
    if not len(values) or weights.sum()<=0:raise ValueError('positive quantile support required')
    order=np.argsort(values);cdf=np.cumsum(weights[order])/weights.sum()
    return float(values[order[min(int(np.searchsorted(cdf,q)),len(values)-1)]])

def summarize_vectors(vectors,targets,moving,threshold,valid_override=None):
    v,y=np.asarray(vectors),np.asarray(targets);moving=np.asarray(moving,bool)
    norm=np.linalg.norm(v,axis=1);defined=norm>1e-12;valid=norm>threshold
    if valid_override is not None:valid &= np.asarray(valid_override,bool)
    denominator=norm*np.linalg.norm(y,axis=1)
    errors=np.degrees(np.arccos(np.clip((v*y).sum(axis=1)/np.maximum(denominator,1e-12),-1,1)))
    accepted=moving&defined&valid;all_defined=moving&defined
    return dict(moving_samples=int(moving.sum()),static_samples=int((~moving).sum()),
        direction_mae_deg=float(errors[accepted].mean()) if accepted.any() else None,
        all_defined_mae_deg=float(errors[all_defined].mean()) if all_defined.any() else None,
        coverage=float(accepted.sum()/moving.sum()) if moving.any() else None,
        correct_and_valid_fraction=float(((errors<=22.5)&accepted).sum()/moving.sum()) if moving.any() else None,
        static_false_motion_fraction=float(valid[~moving].mean()) if (~moving).any() else None,
        undefined_moving=int((moving&~defined).sum()))
