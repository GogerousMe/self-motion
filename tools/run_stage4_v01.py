"""Portable CPU replay. No labels, poses, or baseline predictions required."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys, json, argparse, csv, time, platform, hashlib
ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(inputs,out,smoke):
    from airsim_depth_common_v01 import np,dump
    from dual_planar_v01 import predict, SOURCES, windows, cv2
    data=np.load(inputs,allow_pickle=False)
    gray=data['gray']
    times=data['times_ms']
    cases=data['case']
    centers=data['center_ms']
    if gray.shape!=(216,17,48,160) or len(set(cases))!=216:
        raise ValueError('unexpected sequences')
    k=json.loads(data['intrinsics'].item())
    depths={(str(c),int(t),source):z for source in SOURCES
            for c,t,z in zip(data['depth_case'],data['depth_center_ms'],data[source])}
    if len(depths)!=216*len(SOURCES):
        raise ValueError('duplicate or missing depth keys')
    branches,paired=[],[]
    raw={}
    wall=[]
    for i in ([0,1,3,4,213,215] if smoke else range(len(cases))):
        c=str(cases[i])
        t=int(centers[i])
        start=time.perf_counter()
        m,b,j=predict(c,gray[i],times[i],t,depths,k)
        wall.append(time.perf_counter()-start)
        for label,w in windows(c,times[i],t).items():
            raw.setdefault(label+'_indices',[]).append(w.indices)
            for key in ('rates','flow','q','elapsed_s'):
                raw.setdefault(label+'_'+key,[]).append(m[label][key])
            branches.extend(b[label].values())
        paired.extend(dict(config=n,**r) for n,r in j.items())
        if len(wall)%36==0:
            print(len(wall),'cases',flush=True)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('branches',branches),('dual',paired)]:
        with (out/(name+'.csv')).open('x',encoding='utf-8',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(out/'v1.npz',**raw,case_seconds=wall)
    dump(out/'run.json',dict(n=len(wall),valid=sum(r['valid'] for r in paired),pairs=len(paired),
        python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,opencv=cv2.__version__,
        input_sha256=digest(inputs),runner_sha256=digest(Path(__file__)),device='CPU',
        timing='assigned ms per case, ready_ms excludes compute. seconds measured separately, precomputed depth',
        median_all_seconds=float(np.median(wall)),median_v1_seconds={k:float(np.median(raw[k+'_elapsed_s'])) for k in m}))
    print(out,len(paired),'pairs',sum(r['valid'] for r in paired),'valid',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','smoke','full'])
    a=parser.parse_args()
    manifest=ROOT/'manifest.json'
    for n,h in json.loads(manifest.read_text()).items():
        if digest(ROOT/n)!=h:
            raise ValueError('changed '+n)
    from airsim_depth_common_v01 import stamp,dump
    import dual_planar_v01
    print('Verified bundle',digest(manifest),flush=True)
    if a.stage=='check':
        return
    out=ROOT/'returns'/(stamp()+'__stage4_'+a.stage+'__py_rate_cpu__r01')
    run(ROOT/'inputs.npz',out,a.stage=='smoke')
    dump(out/'checksums.json',{f.name:digest(f) for f in out.iterdir()})


if __name__=='__main__':
    main()
