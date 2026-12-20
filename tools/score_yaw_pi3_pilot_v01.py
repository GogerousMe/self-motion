"""Paired scoring of the 3x3 Pi3 input pilot on frozen motion estimates."""
from check_yaw_depth_bridge_v01 import (ROOT,PARENT,np,load,dump,digest,verify_freeze,
    evaluate,SAMPLE_XY,append_registry,datetime,timezone,timedelta,Path)
from infer_yaw_pi3_pilot_v01 import windows


def main():
    prep=PARENT.parent/'20261219_125120__yaw_pi3_pilot_mixed_f000768__numpy_cpu__r01'
    src=ROOT/'exports/yaw_pi3_pilot__20261219_125120__v01/run_v01'
    old=ROOT/'cache/yaw_pi3_probe_ioEaB1Q1/pi3_full.npz'
    manifest=load(prep/'manifest.json')
    verify_freeze(load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'])
    for k,h in manifest['sha256'].items():
        assert digest(ROOT/k)==h
        if (src/Path(k).name).exists():
            assert digest(src/Path(k).name)==h
    pred=PARENT/'predictions.json'
    assert digest(pred)==load(PARENT/'checksums.json')[pred.name]
    result=src/'pi3_pilot_results.npz'
    f=np.load(result)
    prev=np.load(old)
    assert str(f['input_sha256'])==digest(prep/'pilot_inputs.npz')
    assert str(f['weights_sha256'])==str(prev['weight_sha256'])
    jobs=[[w,d,s,t,*idx.tolist()] for w,d,s,t,idx in windows()]
    assert jobs==manifest['rows']==f['rows'].tolist()
    maps=f['depth']
    assert maps.shape==(576,48,160) and np.isfinite(maps).all() and maps.min()>0
    allrows=[r for r in load(pred) if not r['old']]
    lookup={(r['seq'],r['p']):i for i,r in enumerate(allrows)}
    ids=[lookup[name,t+4] for name in manifest['scenes'][:6] for t in range(20,28)]
    rows=[allrows[i] for i in ids]
    np.testing.assert_array_equal(prev['frame'][ids],np.tile(np.arange(20,28),6))
    delta=float(abs(prev['depths'][ids]-maps[:48]).max())
    xy=np.array(SAMPLE_XY).reshape(32,9,2)[:,4]
    np.testing.assert_array_equal(prev['xy'],xy)
    inv=np.array([r['reference_scale'] for r in rows])
    near=inv>1
    summary=dict(max_baseline_difference=delta,weights=str(f['weights_sha256']),
        shapes=np.unique(f['preprocessed_shape'],axis=0).tolist(),seconds=float(np.median(f['seconds'])),
        scenes=manifest['scenes'],groups={})
    values={}
    for start in range(0,576,64):
        w,d=jobs[start][:2]
        key=f'w{w}_d{d}'
        group=maps[start:start+64]
        z=group[:48,xy[:,1],xy[:,0]].astype(float)
        out,v=evaluate(z,rows)
        values[key]=v['raw']
        ratios=[np.median(x[~n])/np.median(x[n]) for x,n in zip(z,near)]
        out['ratio']=float(np.median(ratios))
        out['textures']={}
        for j in range(0,48,16):
            m,_=evaluate(z[j:j+16],rows[j:j+16])
            out['textures'][rows[j]['family']]=[m['near_far_accuracy'],float(np.median(ratios[j:j+16])),m['raw']]
        out['spread']=[]
        for block in (group[:48],group[48:56],group[56:]):
            lo,hi=np.percentile(block,[10,90],axis=(1,2))
            out['spread'].append(float(np.median(hi/lo)))
        out['road']=[]
        for block in (group[48:56],group[56:]):
            ratio=np.median(block[:,22:26,74:86],axis=(1,2))/np.median(block[:,41:46,74:86],axis=(1,2))
            out['road'].append([float(ratio.min()),float(np.median(ratio)),float(ratio.max())])
        summary['groups'][key]=out
        print(key,*[round(x,5) for x in [out['near_far_accuracy'],out['ratio'],out['relative_depth_mae'],
            out['raw']['false'],out['raw']['mae'],out['raw']['zero_mae'],*out['spread'],*[a[1] for a in out['road']]]])
    summary['reference']=evaluate(1/inv,rows)[0]['raw']
    summary['uniform']=out['uniform']
    print(delta,summary['reference'],summary['uniform'])
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=stamp+'__yaw_pi3_pilot_scores_160x48_f000576__numpy_cpu__r01'
    folder=PARENT.parent/rid
    folder.mkdir()
    dump(folder/'summary.json',summary)
    np.savez_compressed(folder/'yaw.npz',**values,gt=v['gt'],uniform=v['uniform'],parent_indices=ids)
    parents=[prep.name,PARENT.name,'20261219_123508__yaw_depth_scores_160x48_f000864__numpy_cpu__r01']
    stimuli=load(prep/'artifact.json')['stimulus_ids']
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in
        [result,old,pred,prep/'manifest.json',prep/'pilot_inputs.npz',Path(__file__),
         ROOT/'tools/check_yaw_depth_bridge_v01.py',ROOT/'tools/check_yaw_depth_tolerance_v01.py']}
    note='Paired pilot. Spread is median frame P90/P10 for synthetic, KITTI00, KITTI04. Road is center/bottom min, median, max. No real depth labels.'
    dump(folder/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',
         parent_run_ids=parents,stimulus_ids=stimuli,input_paths=list(hashes),input_sha256=hashes,notes=note))
    dump(folder/'checksums.json',{p.name:digest(p) for p in folder.iterdir()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',status='completed',
        path=folder.relative_to(ROOT).as_posix(),legacy_path='',parent_run_ids=';'.join(parents),
        stimulus_ids=';'.join(stimuli),notes=note))
    print(rid)


if __name__=='__main__':
    main()
