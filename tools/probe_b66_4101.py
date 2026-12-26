"""Independent B6.6 replay on AirSim. Run in code/ with the unmodified pinned cache checkout."""
import os,sys,zipfile,subprocess,csv
os.environ['OPENBLAS_NUM_THREADS']='1'
from airsim_depth_common_v01 import ROOT,np,Path,sha,stamp,dump
from continuous_air_common_v01 import artifact
from stage48_v01 import DATA,HASH,CAP,FX,CASES,LENGTHS
import cv2
repo=ROOT/'cache/v1mt_b66_review'
rev='fae2b0e8df4d087e6e83a9cc94412b5042066a47'

def main():
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=rev or subprocess.check_output(['git','status','--porcelain'],cwd=repo):
        raise ValueError('use clean pinned B6.6 checkout')
    sys.path.insert(0,str(repo/'src'))
    import v1mt_b66 as net
    cv2.setNumThreads(1)
    src=ROOT/'exports'/DATA/'capture.zip'
    if sha(src)!=HASH:raise ValueError(src)
    camera=(FX/2,FX*97/192,160.,48.5)
    out=ROOT/'experiments/validation'/(stamp()+'__road090_320x97_f002685__b66_cpu__r01')
    files=[src,Path(__file__).resolve(),ROOT/'tools/stage48_v01.py',*(repo/'src/v1mt_b66').glob('*.py')]
    print(out,flush=True)
    with artifact(out,'validation',[CAP],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
                  'python -B tools/probe_b66_4101.py | 104 ms, four independent phases'),zipfile.ZipFile(src) as z:
        dump(out/'config.json',dict(rev=rev,camera=camera,seed=7291,step=4,warmup=8,opencv=cv2.__version__,numpy=np.__version__,resize='INTER_AREA, pixel edges'))
        with (out/'layers.csv').open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow('sequence frame phase v1_mean drive_x current_x spike_x static_share yaw no_static scale1 scale2 scale4 scale8'.split())
            for case,n in zip(CASES,LENGTHS):
                for phase in range(4):
                    ids=list(range(phase,n,4))
                    def image(i):
                        raw=z.read(f'{CAP}/{case}/frames/f{i:06d}/scene.png')
                        bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
                        return cv2.resize(bgr,(320,97),interpolation=cv2.INTER_AREA)[:,:,::-1]
                    frames=np.stack([image(i) for i in ids])
                    est=net.B66Estimator(camera,seed=7291)
                    drives=[]
                    means=[]
                    for enc,fac in zip(est.encs,net.SCALES_B66):
                        rates=net.v1_extract_tiles(frames,fac)
                        means.append(rates.mean((1,2,3)))
                        drives.append(enc.step_batch(rates))
                        del rates
                    dr=np.stack(drives,axis=1)[8:]
                    cur=np.stack([est.circuit._effective_current(d) for d in dr])
                    counts,_=est.circuit.step_batch(dr)
                    dt=np.full(len(dr),.104)
                    yaw=net.decode_b66(counts,camera,dt)
                    if case=='static' and phase==0:
                        actual=net.B66Estimator(camera).push(frames,np.full(len(ids),.104))
                        np.testing.assert_allclose(yaw,[r['yaw_deg_s'] for r in actual],atol=1e-6)
                    controls=[net.decode_b66(counts,camera,dt,st_scale=0.)]
                    controls.extend(net.decode_b66(counts[:,i:i+1],camera,dt,scales=(fac,)) for i,fac in enumerate(net.SCALES_B66))
                    def signed(a):
                        return -(a[...,1:]@np.tile(net.UNITS_16.real,5)).mean((1,2))/80
                    share=counts[...,0].sum((1,2))/np.maximum(counts.sum((1,2,3)),1)
                    for row in zip(np.array(ids[8:])-2,np.mean(means,axis=0)[8:],signed(dr),signed(cur),signed(counts),share,yaw,*controls):
                        w.writerow([case,row[0],phase,*row[1:]])
                    np.savez_compressed(out/f'{case}_{phase}.npz',frames=ids[8:],v1_mean=means,drives=dr,counts=counts)
                print(case,flush=True)

if __name__=='__main__':
    main()
