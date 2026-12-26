"""Restore short-window subfield constraints without changing the baseline."""
import io,zipfile
from recover_mt_4103 import (ROOT,Path,np,sha,load,dump,stamp,register,source,CASES,ROWS,
                               CASE_INDEX,DATA,RUN,RESULT,xy,solver,solve,moments)

def main():
    archive = ROOT/'exports'/DATA/'results.zip'
    samples = source/'samples.npz'
    if sha(archive)!=RESULT or sha(samples)!=load(source/'checksums.json')[samples.name]:
        raise ValueError('source hash')
    sv = solver()
    fields,activity = [],[]
    with zipfile.ZipFile(archive) as z:
        for i,case in enumerate(CASES):
            with np.load(io.BytesIO(z.read(RUN+'/'+case+'.npz'))) as f:
                np.testing.assert_array_equal(f['center_index'],np.asarray(ROWS)[CASE_INDEX==i,1])
                for patch in f['short_rates']:
                    fields.append(moments(patch,sv)[0])
                    activity.append(patch.sum(-1))
    j = np.stack(fields)
    u,q,valid = solve(j.mean(2))
    q *= valid & (np.mean(activity,axis=2)>=1e-6)
    with np.load(samples) as d:
        np.testing.assert_array_equal(d['frame'],ROWS)
        np.testing.assert_array_equal(d['centers'],xy[:,4])
        np.testing.assert_allclose(u/.026,d['short_flow'],rtol=0,atol=1e-7)
        np.testing.assert_allclose(q,d['short_q'],rtol=0,atol=1e-7)
    out = ROOT/'experiments/validation'/(stamp()+'__road090__mtshort4104__v01')
    out.mkdir(parents=True)
    np.savez_compressed(out/'fields.npz',moments=j,activity=activity,coordinates=xy,frame=ROWS)
    dump(out/'config.json',dict(cases=CASES,grid=[160,48],step_ms=26,interval_ms=26,frames=9,
         units='native px/step',numpy=np.__version__,backend='numpy CPU',seed=None))
    files = [archive,samples,Path(__file__),ROOT/'tools/recover_mt_4103.py',ROOT/'src/mstd/v1_tensor_probe.py',
             ROOT/'src/mstd/constraint_direction_readout.py',ROOT/'tools/score_cadence_v1_v01.py',
             ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    register(out,'validation',[RUN,source.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/recover_short_4104.py | reproduce short energy flow and q')
    print(out)

if __name__=='__main__':
    main()
