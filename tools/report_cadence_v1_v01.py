from airsim_depth_common_v01 import *
p=next((ROOT/'experiments/validation').glob('20261219_233522*'))
assert all(sha(p/n)==h for n,h in load(p/'checksums.json').items())
f=np.load(p/'records.npz')
y,l=f['yaw'],f['local']
plan=load(p/'plan.json')
s=np.array([c['kmh'] for c in plan['cases']])
t=np.array([c['yaw'] for c in plan['cases']])

assert np.isfinite(y).all() and abs(y[:,:,1]-y[:,:,0]).max()<1e-5
assert sha(ROOT/'tools/airsim_depth_common_v01.py')==load(p/'artifact.json')['input_sha256']['tools/airsim_depth_common_v01.py']
extra=np.empty((len(s),3))
for j,ms in enumerate(plan['intervals_ms']):
    for i in range(len(s)):
        extra[i,j]=fit(l[i,j,:,2:4]*int(ms)/1000,l[i,j,:,7],f['xy'][:,4],plan['intrinsics'],1/f['depth'][i])*104/int(ms)
assert np.isfinite(extra).all()
pred=np.concatenate([y,extra[...,None]],axis=2)
rows=[]
for speed in [0,1,5,10,20,30,-1]:
 z=(s==speed) if speed!=-1 else (s>0)
 a=z&(t==0); b=z&(t!=0)
 for j,ms in enumerate(plan['intervals_ms']):
  m=l[z,j]
  mae=abs(m[:,:,3:6:2]-m[:,:,1:2])[m[:,:,6]>0].mean(0)
  for k,name in enumerate(plan['yaw_columns']+['original_half_weights']):
   if k==0:continue
   err=abs(pred[b,j,k]-y[b,j,0])
   rows.append(dict(kmh=speed,dt_ms=ms,method=name,false=int((abs(pred[a,j,k])>=.3).sum()),zero_n=int(a.sum()),mae=float(err.mean()),p95=float(np.percentile(err,95)),sign=int((pred[b,j,k]*t[b]>0).sum()),turn_n=int(b.sum()),original_v_mae=mae[0],half_v_mae=mae[1]))
   if speed in (-1,30,0) and k==6: print(speed,ms,rows[-1]['false'],round(err.mean(),3),rows[-1]['sign'])
out=p.parent/(stamp()+'__cadence_weights_160x48_f000648__numpy_cpu__r01')
out.mkdir()
with (out/'scores.csv').open('w',newline='',encoding='utf-8-sig') as stream:
 writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
 writer.writeheader()
 writer.writerows(rows)
np.save(out/'original_half_weights.npy',extra)
register(out,'validation',[p.name],{n.relative_to(ROOT).as_posix():sha(n) for n in [Path(__file__),p/'records.npz',p/'plan.json']},'kmh=-1 pools moving cases; signed yaw MAE deg/s. Paired original flow + half quality.')
print(out)
