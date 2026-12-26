"""Descriptive sequence gains on 4.8 centers. B6.6 means are transcribed, not paired."""
from airsim_depth_common_v01 import ROOT,Path,sha,register,stamp,np,csv,load

source=ROOT/'outputs/comparisons/airsim/20261223_214059_103783__road090__stage48__v01'
# User's B6.6 104 ms table. Columns left, right and no yaw.
reported={0:(-1.267,1.321,None),10:(-.408,.228,-.033),30:(-.260,.114,-.097)}

def main():
    path=source/'continuous.csv'
    if sha(path)!=load(source/'checksums.json')[path.name]:
        raise ValueError(path)
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__yaw_gain__v01')
    out.mkdir(parents=True)
    with (out/'gain.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('source speed_kmh left right gain midpoint zero_mean zero_mae zero_false_rate signed_hit_rate'.split())
        for model in ['airsim','metric3d','depthpro','da3','pi3','split','b66_reported']:
            for speed in reported:
                if model=='b66_reported':
                    l,r,z=reported[speed]
                    gain=(r-l)/2
                    rest=[None]*3
                else:
                    def get(seq,key='omega'):
                        vals=[float(x[key]) for x in rows if x['model']==model and x['sequence']==seq and x['paired']=='True']
                        if len(vals)!=161 or not np.isfinite(vals).all():
                            raise ValueError(seq)
                        return np.array(vals)
                    a,b=[f'turn_{speed}_{side}' for side in ('left','right')]
                    left,right=get(a),get(b)
                    l,r=left.mean(),right.mean()
                    gain=(r-l)/(get(b,'omega_gt').mean()-get(a,'omega_gt').mean())
                    zero=get(f'straight_{speed}' if speed else 'static')
                    z=zero.mean()
                    rest=[abs(zero).mean(),(abs(zero)>=.3).mean(),(np.r_[-left,right]>=.3).mean()]
                w.writerow([model,speed,l,r,gain,(l+r)/2,z,*rest])
    register(out,'comparison',[source.name],{p.relative_to(ROOT).as_posix():sha(p) for p in [path,Path(__file__).resolve()]},
             'python -B tools/audit_air_yaw_gain_v01.py | B6.6 reported means at nominal +/-1 only, no aligned B6.6 series')
    print(out)

if __name__=='__main__':
    main()
