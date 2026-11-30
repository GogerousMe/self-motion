"""Motion validity head over frozen V1 features and frozen direction evidence."""
import hashlib
import json
from copy import deepcopy
import numpy as np
from .learned_readout import predict,balanced_weights,weighted_quantile,summarize_vectors

SPEC=dict(feature_modes=['profile','profile_sq'],regularizations=[.0001,.01,1.],max_train_samples_per_case=192,
          sampling_seed=271,max_iterations=40,static_training_fraction=.5,validation_static_quantile=.95,
          validation_motion_coverage_margin=.99,
          threshold_rule='logit midpoint between worst static95 and worst moving1 percentiles when separated; otherwise static95; strict >',
          selection_rule='fewest failed validation validity conditions, then failed combined conditions, worst moving coverage, balanced log loss',
          nonlinear_candidate=dict(enabled=True,feature_mode='profile',hidden_units=32,regularization=.0001,seed=271,max_iterations=250))

def direction_digest(model):
    keep={k:model[k] for k in ['weights_28x2','bias_2','radius','directions_rad']}
    return hashlib.sha256(json.dumps(keep,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def features(raw,direction,mode):
    x=np.asarray(raw,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=28 or not np.isfinite(x).all() or (x<0).any():raise ValueError('nonnegative finite N28 features required')
    total=x.sum(axis=1);profile=x/np.maximum(total[:,None],1e-12)
    strength=np.log1p(total)[:,None];norm=np.linalg.norm(predict(direction,x),axis=1)[:,None]
    if mode=='profile':return np.concatenate([profile,strength,norm],axis=1)
    if mode=='profile_sq':return np.concatenate([profile,profile*profile,strength,norm],axis=1)
    raise ValueError('unknown motion feature mode')

def sigmoid(x):return np.exp(-np.logaddexp(0,-np.asarray(x)))

def fit_logistic(x,y,weights,ridge,max_iterations=40):
    x,y,w=(np.asarray(v,dtype=np.float64) for v in (x,y,weights))
    if x.ndim!=2 or y.shape!=(len(x),) or w.shape!=(len(x),):raise ValueError('invalid logistic shapes')
    if not all(np.isfinite(v).all() for v in [x,y,w]) or (w<=0).any() or not np.isin(y,[0,1]).all() or ridge<=0:raise ValueError('invalid logistic values')
    w=w/w.sum();mean=w@x;scale=np.sqrt(w@((x-mean)**2));scale[scale<1e-8]=1.
    z=np.column_stack(((x-mean)/scale,np.ones(len(x))));beta=np.zeros(z.shape[1]);penalty=np.eye(len(beta))*ridge;penalty[-1,-1]=0
    def objective(b):
        score=z@b
        return float(w@(np.logaddexp(0,score)-y*score)+.5*b@penalty@b)
    losses=[objective(beta)];converged=False
    for _ in range(max_iterations):
        p=sigmoid(z@beta);gradient=z.T@(w*(p-y))+penalty@beta
        if np.max(np.abs(gradient))<1e-7:converged=True;break
        hessian=z.T@(z*(w*p*(1-p))[:,None])+penalty
        step=np.linalg.solve(hessian+1e-12*np.eye(len(beta)),gradient);alpha=1.
        for _ in range(25):
            candidate=beta-alpha*step;loss=objective(candidate)
            if loss<=losses[-1]+1e-12:break
            alpha*=.5
        else:raise RuntimeError('logistic line search failed')
        beta=candidate;losses.append(loss)
        if np.max(np.abs(alpha*step))<1e-7:converged=True;break
    coefficient=beta[:-1]/scale;bias=float(beta[-1]-mean@coefficient)
    return dict(coefficient=coefficient.tolist(),bias=bias,regularization=ridge,
        normalization_mean=mean.tolist(),normalization_scale=scale.tolist(),converged=converged,
        iterations=len(losses)-1,objective_history=losses)

def fit_tanh(x,y,weights,config):
    """One fixed nonlinear candidate; optimizer uses training data only."""
    import torch
    torch.set_num_threads(1)
    x,y,w=(np.asarray(v,dtype=np.float64) for v in [x,y,weights]);w=w/w.sum()
    mean=w@x;scale=np.sqrt(w@((x-mean)**2));scale[scale<1e-8]=1.
    xt=torch.as_tensor((x-mean)/scale,dtype=torch.float64);yt=torch.as_tensor(y,dtype=torch.float64);wt=torch.as_tensor(w,dtype=torch.float64)
    rng=np.random.default_rng(config['seed']);hidden=config['hidden_units']
    w1=torch.nn.Parameter(torch.as_tensor(rng.normal(0,.15,size=(x.shape[1],hidden)),dtype=torch.float64));b1=torch.nn.Parameter(torch.zeros(hidden,dtype=torch.float64))
    w2=torch.nn.Parameter(torch.as_tensor(rng.normal(0,.15,size=hidden),dtype=torch.float64));b2=torch.nn.Parameter(torch.zeros((),dtype=torch.float64))
    parameters=[w1,b1,w2,b2];history=[]
    optimizer=torch.optim.LBFGS(parameters,max_iter=config['max_iterations'],history_size=10,tolerance_grad=1e-6,tolerance_change=1e-10,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad();logit=torch.tanh(xt@w1+b1)@w2+b2
        loss=(torch.nn.functional.binary_cross_entropy_with_logits(logit,yt,reduction='none')*wt).sum()+.5*config['regularization']*((w1*w1).sum()+(w2*w2).sum())
        loss.backward();history.append(float(loss.detach()));return loss
    optimizer.step(closure);closure()
    gradient=max(float(p.grad.abs().max()) for p in parameters)
    return dict(kind='tanh',normalization_mean=mean.tolist(),normalization_scale=scale.tolist(),
        hidden_weights=w1.detach().numpy().tolist(),hidden_bias=b1.detach().numpy().tolist(),output_weights=w2.detach().numpy().tolist(),output_bias=float(b2.detach()),
        regularization=config['regularization'],objective_history=history,gradient_inf=gradient,converged=gradient<1e-4,
        optimizer='CPU float64 LBFGS, training-only objective; finite optimization budget, not a global optimum claim',torch_version=torch.__version__)

def classifier_logits(classifier,x):
    if classifier.get('kind')=='tanh':
        z=(x-np.asarray(classifier['normalization_mean']))/np.asarray(classifier['normalization_scale'])
        return np.tanh(z@np.asarray(classifier['hidden_weights'])+classifier['hidden_bias'])@np.asarray(classifier['output_weights'])+classifier['output_bias']
    return x@np.asarray(classifier['coefficient'])+classifier['bias']

def scores(gate,raw):
    if gate.get('schema')!='mstd-motion-validity-v1':raise ValueError('unknown motion gate')
    if direction_digest(gate['direction_readout'])!=gate['direction_digest']:raise ValueError('frozen direction parameters changed')
    x=features(raw,gate['direction_readout'],gate['feature_mode'])
    result=sigmoid(classifier_logits(gate['classifier'],x))
    if not np.isfinite(result).all():raise ValueError('nonfinite gate scores')
    return result

def case_summaries(vectors,targets,ids,cases,accepted):
    result=[]
    for ci in np.unique(ids):
        mask=ids==ci;c=cases[int(ci)]
        summary=summarize_vectors(vectors[mask],targets[mask],np.full(mask.sum(),c['moving']),0,accepted[mask])
        result.append(dict(case_id=c['id'],case_index=int(ci),kind=c['kind'],angle=c['angle_deg'],speed=c['speed_px_frame'],moving=c['moving'],photometric=c['photometric'],**summary))
    return result

def grade(rows):
    moving=[r for r in rows if r['moving']];static=[r for r in rows if not r['moving']]
    bad_m=[r['case_id'] for r in moving if r['direction_mae_deg'] is None or r['direction_mae_deg']>22.5 or r['coverage']<.95]
    bad_s=[r['case_id'] for r in static if r['static_false_motion_fraction']>.05+1e-12]
    return dict(failed_moving=bad_m,failed_static=bad_s,failed_total=len(bad_m)+len(bad_s),
        failed_direction=[r['case_id'] for r in moving if r['direction_mae_deg'] is None or r['direction_mae_deg']>22.5],
        failed_motion_coverage=[r['case_id'] for r in moving if r['coverage']<.95],
        failed_validity_total=sum(r['coverage']<.95 for r in moving)+len(bad_s),
        worst_motion_coverage=min(r['coverage'] for r in moving),worst_static_false_motion=max(r['static_false_motion_fraction'] for r in static))

def calibrate_threshold(score,ids,cases,spec):
    """Validation-only separation margin; no test-set threshold search."""
    static=[];moving=[]
    for ci in np.unique(ids):
        values=score[ids==ci];weights=np.ones(len(values))
        if cases[int(ci)]['moving']:
            moving.append(weighted_quantile(values,weights,1-spec['validation_motion_coverage_margin']))
        else:static.append(weighted_quantile(values,weights,spec['validation_static_quantile']))
    low=max(static);high=min(moving)
    if high>low:
        a=np.clip(low,1e-12,1-1e-12);b=np.clip(high,1e-12,1-1e-12)
        threshold=float(sigmoid(.5*(np.log(a/(1-a))+np.log(b/(1-b)))))
    else:threshold=float(low)
    return threshold,dict(static95_lower_bound=low,motion99_upper_bound=high,separated=high>low)

def select_gate(raw,targets,case_ids,cases,direction,spec=None,progress=None):
    spec=dict(SPEC if spec is None else spec);ids=np.asarray(case_ids);y=np.asarray(targets)
    trainids=[i for i,c in enumerate(cases) if c['split']=='train'];validids=[i for i,c in enumerate(cases) if c['split']=='validation']
    if not trainids or not validids:raise ValueError('training and validation cases required')
    sample=[]
    for ci in trainids:
        rows=np.flatnonzero(ids==ci);rng=np.random.default_rng(np.random.SeedSequence([ci,spec['sampling_seed']]))
        sample.extend(rng.choice(rows,min(len(rows),spec['max_train_samples_per_case']),replace=False))
    sample=np.sort(np.asarray(sample));val=np.isin(ids,validids);valid_case_ids=ids[val]
    train_labels=np.array([cases[int(i)]['moving'] for i in ids[sample]],float)
    val_labels=np.array([cases[int(i)]['moving'] for i in valid_case_ids],bool)
    wt=balanced_weights(ids[sample],cases,spec['static_training_fraction']);wv=balanced_weights(valid_case_ids,cases,.5)
    base_prediction=predict(direction,raw[val]);base_digest=direction_digest(direction);candidates=[];best=None
    for mode in spec['feature_modes']:
        xt=features(raw[sample],direction,mode);xv=features(raw[val],direction,mode)
        for ridge in spec['regularizations']:
            classifier=fit_logistic(xt,train_labels,wt,ridge,spec['max_iterations'])
            logit=xv@np.array(classifier['coefficient'])+classifier['bias'];score=sigmoid(logit)
            threshold,bounds=calibrate_threshold(score,valid_case_ids,cases,spec)
            accept=(score>threshold)&(np.linalg.norm(base_prediction,axis=1)>1e-12)
            rows=case_summaries(base_prediction,y[val],valid_case_ids,cases,accept);metrics=grade(rows)
            loss=float(wv@(np.logaddexp(0,logit)-val_labels*logit))
            record=dict(feature_mode=mode,regularization=ridge,threshold=threshold,threshold_bounds=bounds,converged=classifier['converged'],validation_logloss=loss,**metrics)
            candidates.append(record)
            if progress:progress(record)
            rank=(metrics['failed_validity_total'],metrics['failed_total'],-metrics['worst_motion_coverage'],loss)
            if classifier['converged'] and (best is None or rank<best[0]):best=(rank,mode,classifier,threshold,rows)
    nonlinear=spec.get('nonlinear_candidate',{})
    if nonlinear.get('enabled',False):
        mode=nonlinear['feature_mode'];xt=features(raw[sample],direction,mode);xv=features(raw[val],direction,mode)
        classifier=fit_tanh(xt,train_labels,wt,nonlinear);logit=classifier_logits(classifier,xv);score=sigmoid(logit)
        threshold,bounds=calibrate_threshold(score,valid_case_ids,cases,spec)
        accept=(score>threshold)&(np.linalg.norm(base_prediction,axis=1)>1e-12)
        rows=case_summaries(base_prediction,y[val],valid_case_ids,cases,accept);metrics=grade(rows)
        loss=float(wv@(np.logaddexp(0,logit)-val_labels*logit))
        record=dict(feature_mode=mode,classifier='tanh32',regularization=nonlinear['regularization'],threshold=threshold,threshold_bounds=bounds,converged=classifier['converged'],gradient_inf=classifier['gradient_inf'],validation_logloss=loss,**metrics)
        candidates.append(record)
        if progress:progress(record)
        rank=(metrics['failed_validity_total'],metrics['failed_total'],-metrics['worst_motion_coverage'],loss)
        if best is None or rank<best[0]:best=(rank,mode,classifier,threshold,rows)
    if best is None:raise RuntimeError('no converged gate candidate')
    _,mode,classifier,threshold,rows=best
    assert direction_digest(direction)==base_digest
    return dict(schema='mstd-motion-validity-v1',direction_readout=deepcopy(direction),direction_digest=base_digest,
        feature_mode=mode,classifier=classifier,threshold=threshold,score_units='balanced logistic motion score, not calibrated real-world probability',
        direction_weights_frozen=True,selection=dict(protocol=spec,candidates=candidates,training_case_ids=trainids,validation_case_ids=validids,
            training_rows_used=sample.tolist(),test_used_for_selection=False,validation_summary=grade(rows)),validation_groups=rows)
