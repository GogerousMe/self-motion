"""Read-only verification and paired breakdown. Pass validation run ID."""
import sys
from check_yaw_vertical_v01 import ROOT,load,digest,np


def main(run):
    root = ROOT/'experiments/validation'/run
    assert all(digest(root/k)==h for k,h in load(root/'checksums.json').items())
    rows = load(root/'endpoints.json')
    summary = load(root/'summary.json')
    with np.load(root/'local.npz') as f:
        truth,v,pred,w,imp,factor,ratio,res,depth = f['points'].transpose(1,0,2)
        channels = f['channels']
        sv = f['scale_v']
    print('max share delta',load(root/'recording_metadata.json')['max_share_difference'])
    focus = [r['seq']=='difference_noise_stripes4_10_translation' for r in rows]
    print('scale v MAE, max delta',abs(sv-truth[focus,None]).mean((0,2)),abs(sv-sv[:,:1]).max())
    for motion in ('yaw','mixed'):
        moving = [r for r in rows if r['motion']==motion and abs(r['gt'])>=1e-5]
        y = np.array([r['gt'] for r in moving])
        for k in ('base','spatial','combined'):
            a = np.array([r[k] for r in moving])
            print('moving',motion,k,len(y),abs(a-y).mean(),(a*y>0).sum(),(a@y)/(y@y))
    err = abs(v-truth)
    for key in ['translation','yaw','mixed','static','difference_noise_stripes4_10_translation',
                'difference_noise_plane4p5_translation','crossed_grid_stripes4_10_translation']:
        idx = np.array([key in (r['motion'],r['seq']) for r in rows])
        print(key)
        print('false/longest/mae/p95/gain')
        for k,d in summary[key].items():
            print(k,d['false'],d['longest'],*[round(d[a] or 0,5) for a in ('mae','p95','gain')])
        a = channels[idx[::8]]
        print('channel MAE full/-x/-y/-t',abs(a[:,1:]-a[:,:1]).mean((0,2)),
              'max change',abs(a[:,2:]-a[:,1:2]).max((0,2)))
        print('v MAE local/pred/zero/median',*[abs(z[idx]-truth[idx]).mean()
              for z in (v,pred,0*v,v*0+np.median(v,axis=1,keepdims=True))])
        hit = abs(v-pred).argsort(1)[:,-4:]
        print('mean err top4',np.take_along_axis(err,hit,axis=1)[idx].mean())
        if 'translation' in key:
            for label,mask in [('edge',depth<.99),('inside',depth>=.99),('low',w<=.1),('higher',w>.1)]:
                m = idx[:,None]&mask
                if m.any():
                    print(label,m.sum(),err[m].mean(),np.percentile(err[m],95))
        for k in ('spatial','combined'):
            s = [r for r,b in zip(rows,idx) if b and abs(r['gt'])<1e-5]
            print(k,'zero/rescued/new',len(s),sum(abs(r['base'])>=.3>abs(r[k]) for r in s),
                  sum(abs(r[k])>=.3>abs(r['base']) for r in s))
    for key,d in summary.items():
        if key.endswith('_mixed'):
            print(key,[(k,d[k]['false'],round(d[k]['mae'],4)) for k in ('base','combined')])
    for k in ('base','spatial','combined'):
        print(k,'63-74',sum(abs(r[k])>=.3 for r in rows if r['seq']=='difference_noise_stripes4_10_translation' and 63<=r['frame']<=74))


if __name__=='__main__':
    main(sys.argv[1])
