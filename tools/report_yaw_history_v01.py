"""Post hoc audit of correction size, no change to stored predictions."""
import sys
from statistics import mean
from check_yaw_history_v01 import ROOT, load, digest, np


def main(run):
    path = ROOT/'experiments/validation'/run
    for key,h in load(path/'checksums.json').items():
        assert digest(path/key)==h
    rows = load(path/'endpoints.json')
    assert np.load(path/'features.npy').shape==(len(rows),9)
    def large(r):
        return abs(r['corrected']-r['base'])>=.2
    def show(label,rr):
        print(label,len(rr),sum(map(large,rr)))
        for key in ('base','corrected','large_only'):
            a = [r['corrected' if large(r) else 'base'] if key=='large_only' else r[key] for r in rr]
            print(key,round(mean(abs(v-r['gt']) for r,v in zip(rr,a)),5),
                  sum(abs(r['gt'])<1e-5 and abs(v)>=.3 for r,v in zip(rr,a)))
    for flag in (True,False):
        show('residual>=.2 '+str(flag),[r for r in load(path/'risk.json') if (r['residual']>=.2)==flag])
    for paired in (True,False):
        subset = [r for r in rows if r['paired']==paired]
        for flag in (True,False):
            show(('paired' if paired else 'transfer')+' change '+str(flag),
                 [r for r in subset if (r['label']!='steady')==flag])
        for mode in sorted({r['mode'] for r in subset}):
            show(mode,[r for r in subset if r['mode']==mode])


if __name__=='__main__':
    main(sys.argv[1])
