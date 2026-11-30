"""Batch the unchanged nine-template Euler equations for diagnostic replays."""
import numpy as np
from .readout import heading_readout
from .validity import decide_validity


def reduce_fields(network,fields,supports):
    field=np.stack(fields);support=np.stack(supports)
    amplitude=np.linalg.norm(field,axis=1);denominator=amplitude.sum(axis=(1,2))
    score=np.maximum(np.einsum('kcyx,bcyx->bk',network.templates,field,optimize=True)/np.maximum(denominator[:,None],1e-12),0)
    score[denominator<=1e-12]=0
    return dict(scores=score,uniform=np.linalg.norm(field.sum(axis=(2,3)),axis=1)/np.maximum(denominator,1e-12),
        evidence=np.linalg.norm(support,axis=1).mean(axis=(1,2)),
        active=(np.linalg.norm(support,axis=1)>=network.validity_config.local_evidence_threshold).mean(axis=(1,2)))


def replay(network,reduced,dt):
    """Return all branches, all frames; never changes weights or acceptance."""
    b,k=reduced[0]['scores'].shape;a=np.zeros((b,k),np.float32);rows=[];cfg=network.config
    for frame,part in enumerate(reduced):
        remaining=dt
        while remaining>1e-12:
            tick=min(cfg.max_step_s,remaining);fb=a*a/(.25+a*a)
            inhibition=cfg.inhibition*(fb.sum(axis=1,keepdims=True)-fb)/(k-1)
            derivative=(-a+(1-a)*(cfg.gain*part['scores']+cfg.recurrent_gain*fb)-a*inhibition)/cfg.tau_s
            a=np.clip(a+tick*derivative,0,1);remaining-=tick
        states=[]
        for j in range(b):
            order=np.argsort(-a[j],kind='stable');winner,runner=map(int,order[:2]);margin=float(a[j,winner]-a[j,runner])
            valid,detail=decide_validity(network.validity_config,cfg,float(part['evidence'][j]),margin,part['scores'][j],winner,
                float(part['uniform'][j]),float(part['active'][j]))
            candidate=heading_readout(a[j],network.centers,network.spec,winner,True,network.readout_config)
            formal=heading_readout(a[j],network.centers,network.spec,winner,valid,network.readout_config)
            states.append(dict(valid=valid,**formal,candidate_deg=candidate['alpha_x_deg'],winner_index=winner,
                activity=a[j].tolist(),template_scores=part['scores'][j].tolist(),mt_evidence=float(part['evidence'][j]),
                validity=detail,margin=margin))
        rows.append(states)
    return rows
