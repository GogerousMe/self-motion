"""Recover the nine V1 constraints per field and verify exact baseline alignment."""
from airsim_depth_common_v01 import ROOT,Path,np,load,sha,dump,stamp,register
from run_radial_4102 import source,CASES,ROWS,CASE_INDEX
from stage48_v01 import DATA,RUN,RESULT
from score_cadence_v1_v01 import xy,solver,quality_weights
from mstd.v1_tensor_probe import EXPONENTS
import io,zipfile

def moments(patch,sv):
    t,res = sv.recover(patch.reshape(-1,28))
    t /= np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-30)
    ids = {e:i for i,e in enumerate(EXPONENTS)}
    orders = [(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a,b,c = [np.stack([t[:,ids[tuple(np.add(o,e))]] for o in orders],-1)
             for e in np.eye(3,dtype=int)]
    w = np.array([1,2,1,2,2,1])
    j = np.stack([(w*a*a).sum(-1),(w*a*b).sum(-1),(w*b*b).sum(-1),
                  (-w*a*c).sum(-1),(-w*b*c).sum(-1),(w*c*c).sum(-1)],-1)
    return j.reshape(32,9,6),res.reshape(32,9)

def solve(j):
    aa,ab,bb,ac,bc,cc = np.moveaxis(j,-1,0)
    trace = aa+bb
    ridge = 1e-6*np.maximum(trace,1e-12)
    det = np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    u = ((bb+ridge)*ac-ab*bc)/det
    v = ((aa+ridge)*bc-ab*ac)/det
    ratio = (trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
    residual = np.maximum(cc-2*u*ac-2*v*bc+u*u*aa+2*u*v*ab+v*v*bb,0)
    return np.stack([u,v],-1),quality_weights(dict(ratio=ratio,residual=residual)),(trace>=1e-6)&(ratio>=.01)

def main():
    archive = ROOT/'exports'/DATA/'results.zip'
    samples = source/'samples.npz'
    if sha(archive)!=RESULT or sha(samples)!=load(source/'checksums.json')[samples.name]:
        raise ValueError('input hash')
    out = ROOT/'experiments/validation'/(stamp()+'__road090__mtinputs4103__v01')
    print(out,flush=True)
    with np.load(samples) as f:
        np.testing.assert_array_equal(f['frame'],ROWS)
        np.testing.assert_array_equal(f['centers'],xy[:,4])
        flow,q = f['long_flow'],f['long_q']
    fields,errors,activity = [],[],[]
    sv = solver()
    with zipfile.ZipFile(archive) as z:
        for i,case in enumerate(CASES):
            with np.load(io.BytesIO(z.read(RUN+'/'+case+'.npz'))) as f:
                np.testing.assert_array_equal(f['center_index'],np.asarray(ROWS)[CASE_INDEX==i,1])
                rates = f['long_rates']
                if not np.isfinite(rates).all() or (rates<0).any():
                    raise ValueError(case)
                for patch in rates:
                    j,res = moments(patch,sv)
                    fields.append(j)
                    errors.append(res)
                    activity.append(patch.sum(-1))
            print(case,flush=True)
    j = np.stack(fields)
    u,quality,valid = solve(j.mean(2))
    valid &= np.mean(activity,axis=2)>=1e-6
    np.testing.assert_allclose(u*2/.104,flow,rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(quality*valid,q,rtol=1e-6,atol=1e-7)
    out.mkdir(parents=True)
    np.savez_compressed(out/'fields.npz',moments=j,activity=activity,residual=errors,frame=ROWS,coordinates=xy)
    dump(out/'config.json',dict(cases=CASES,grid=[80,24],step_ms=26,interval_ms=104,frames=9,
        offsets='xy minus center gives native grid offsets, centers on restored 160x48 grid',
        units='native px per step',backend='numpy CPU',numpy=np.__version__,seed=None,
        max_flow_delta=float(abs(u*2/.104-flow).max()),max_q_delta=float(abs(quality*valid-q).max())))
    paths = [archive,samples,Path(__file__),ROOT/'src/mstd/constraint_direction_readout.py',
             ROOT/'src/mstd/v1_tensor_probe.py',ROOT/'tools/score_cadence_v1_v01.py',
             ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    register(out,'validation',[RUN,source.name],{p.relative_to(ROOT).as_posix():sha(p) for p in paths},
             'python -B tools/recover_mt_4103.py | reproduce archived long flow and reliability')

if __name__=='__main__':
    main()
