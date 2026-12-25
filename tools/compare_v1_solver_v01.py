"""Same saved V1 samples, reference or predicted depth, two frozen solvers."""
from score_stage48_v01 import baseline, solve, stats, centers, CASE_INDEX
from stage48_v01 import DATA, ROWS, CASES, CAP, RUN, MODELS
from stage49_v01 import velocity,POINTS
from airsim_depth_common_v01 import ROOT,sha,stamp,register,np,Path,csv,load

def main():
    folder=ROOT/'exports'/DATA
    pred=ROOT/'exports/20261223_190137_905395__stage48_metric3d_full__v01'
    k,rows,data=baseline(folder)
    np.testing.assert_array_equal(centers,POINTS)
    path=pred/'full.npz'
    if sha(path)!=load(pred/'checksums.json')[path.name]:
        raise ValueError(path)
    with np.load(path) as f:
        np.testing.assert_array_equal(f['rows'],ROWS)
        np.testing.assert_equal(f['state_sha256'].item(),MODELS['metric3d'])
        z=f['depth'][:,centers[:,1],centers[:,0]]
    gt=[np.array([float(r[key]) for r in rows]) for key in ('vz_gt','omega_gt')]
    p=(centers+.5)*4-.5
    table=[]
    detail=[]
    for source,d in [('metric3d',z),('airsim',data['depth'])]:
        a=solve(k,data,d)
        results={'frozen':(a['short_vz'],a['long_omega'])}
        for mode in ('same_support','all32'):
            pair=[]
            for branch,axis in [('short',0),('long',1)]:
                values=[]
                for flow,q,depth in zip(data[branch+'_flow'],data[branch+'_q'],d):
                    mask=q>0 if mode=='same_support' else np.ones(32,bool)
                    values.append(velocity(p[mask],flow[mask]*4,depth[mask])[axis])
                pair.append(np.array(values))
            results[mode]=pair
        for mode,(v,w) in results.items():
            for label,mask in [('all',CASE_INDEX>=0),('straight',np.isin(CASE_INDEX,[1,2,3,4])),
                               ('mixed',np.isin(CASE_INDEX,[7,8,9,10])),('pure',np.isin(CASE_INDEX,[5,6])),
                               ('near33',np.isin(CASE_INDEX,[3,4,11])&(abs(data['offset']-33)<=1))]:
                table.append(stats(source+'_'+mode,label,mask,v,w,*gt,None))
            detail.extend((source,mode,CASES[i],j,v[t],w[t],gt[0][t],gt[1][t]) for t,(i,j) in enumerate(ROWS))
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__v1_solver__v01')
    out.mkdir(parents=True)
    with (out/'summary.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with (out/'continuous.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('depth mode case frame vz omega vz_gt omega_gt'.split())
        w.writerows(detail)
    files=[folder/'results.zip',folder/'capture.zip',path,Path(__file__),ROOT/'tools/score_stage48_v01.py',
           ROOT/'tools/stage49_v01.py',ROOT/'tools/prototypes/planar_motion_v01.py']
    register(out,'comparison',[CAP,RUN,pred.name],{f.relative_to(ROOT).as_posix():sha(f) for f in files},
             'python -B tools/compare_v1_solver_v01.py | same_support uses q>0, all32 diagnostic only')
    print(out)

if __name__=='__main__':
    main()
