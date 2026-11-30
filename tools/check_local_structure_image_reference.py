"""Read-only matched image/V1-decoder diagnostic on already failed35002."""
import sys,argparse,json,shutil
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from localize_ground_error import image_window,angular,corner
from mstd.calibration import file_sha256
from mstd.v1_recording import iter_stimulus,dump_json
from mstd.direction_field_audit import partition
from mstd.selfmotion import Camera,Motion
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
METHODS=['image_lk9','image_fb9','historical8','pooled_refit','native_refit']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--comparison',required=True);args=ap.parse_args()
    run=ROOT/'experiments/validation'/args.run;out=ROOT/'outputs/comparisons/localization'/args.comparison
    assert load(run/'completion.json')['complete'] and not (out/'matched_image_reference.json').exists()
    checks=[];rng=np.random.default_rng(41001);base=cv2.GaussianBlur(rng.integers(0,256,(120,120),dtype='u1'),(3,3),.6)[20:100,20:100]
    for speed in [.25,1.]:
        for angle in range(0,360,45):
            unit=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]);images=[]
            for i in range(9):
                dx,dy=(i-4)*speed*unit;images.append(cv2.warpAffine(base,np.array([[1,0,dx],[0,1,dy]],dtype='f4'),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101))
            lk,fb,valid=image_window(images);ratio,contrast=corner(base);y,x=np.indices((80,80));mask=(x>=6)&(x<74)&(y>=6)&(y<74)&(ratio>=.02)&(contrast>=5)
            checks.append(dict(speed=speed,angle=angle,n=int(mask.sum()),lk_mae=float(angular(lk,speed*unit)[mask].mean()),fb_mae=float(angular(fb,speed*unit)[mask].mean())))
    assert all(c['lk_mae']<22.5 and c['fb_mae']<22.5 for c in checks)
    records=[];cases=[];camera=Camera()
    for r in load(run/'summary.json'):
        c=r['case']
        if c['split']!='regression_texture':continue
        dat=ROOT/c['stimulus'];assert file_sha256(dat)==c['sha256'];images=np.stack([im for _,im in iter_stimulus(dat)]);a=np.load(run/c['name']/'frame30.npz')
        assert np.array_equal(images[26],a['input'])
        lk,fb,consistent=image_window(images[22:31]);flow=a['gt'];mask=a['defined'].copy();motion=Motion(speed_mps=c['speed'],heading_deg=c['heading']);steady=0.
        for t in [22,30]:
            labels=partition(camera,motion,t);common=mask&labels['defined'];steady=max(steady,float(abs(labels['gt'][common]-flow[common]).max()));mask&=labels['defined']
        assert steady<1e-9
        errors=np.stack([angular(v,flow) for v in [lk,fb,a['historical8'],a['pooled_refit'],a['native_refit']]],axis=-1)
        ratio,contrast=corner(images[26]);gx=flow[:,:,0]/np.maximum(np.linalg.norm(flow,axis=-1),1e-12)
        yy,xx=np.indices((80,80));values=np.column_stack([np.full(mask.sum(),c['index']),xx[mask],yy[mask],a['region'][mask],a['amplitude'][mask]>1e-12,gx[mask],ratio[mask],contrast[mask],consistent[mask],np.linalg.norm(fb,axis=-1)[mask],errors[mask]])
        records.append(values);cases.append(dict(seed=c['seed'],heading=c['heading'],speed=c['speed'],path=c['stimulus'],sha256=c['sha256'],processed_frame=30,center_frame=26,image_frames=[22,30],steady_gt_max_delta=steady,n=int(mask.sum())))
    assert len(cases)==9;values=np.concatenate(records)
    columns=['case_index','x','y','region','gate_kept','gt_unit_x','tensor_ratio','contrast','fb_consistent_fraction','fb_magnitude']+METHODS
    strata=dict(all=np.ones(len(values),bool),core=values[:,3]==1,outside_core=values[:,3]!=1,gate_kept=values[:,4]>0,gate_deleted=values[:,4]==0,horizontal_component=abs(values[:,5])>=.2,texture_eligible=(values[:,6]>=.02)&(values[:,7]>=5))
    stats={}
    for name,mask in strata.items():
        error=values[:,10:];both_good=mask&(error[:,0]<10)&(error[:,1]<10)&(values[:,8]>=.75)&(values[:,9]>.01)
        stats[name]=dict(n=int(mask.sum()),mae={k:float(error[mask,j].mean()) if mask.any() else None for j,k in enumerate(METHODS)},
            both_image_good_n=int(both_good.sum()),model_wrong_on_both_image_good={k:int((both_good&(error[:,j]>22.5)).sum()) for j,k in enumerate(METHODS) if j>=2},
            model_mae_on_both_image_good={k:float(error[both_good,j].mean()) if both_good.any() else None for j,k in enumerate(METHODS) if j>=2})
    dump_json(out/'matched_image_reference.json',dict(cases=cases,scored='One fixed frame30 per9conditions; not all20stable frames; all errors share identical pixels/time window',
        timing='V1 p30 uses frames22..30; image references median8adjacent Eulerian flows on same9frames; analytic ground flow steady checked',
        scope='GT masks/texture labels only offline scoring. No mask changes to actual inference; failed image reference does not prove absence of information.',
        self_check=checks,stats=stats,columns=columns,selection='Both-image-good subgroup is offline diagnostic only; full and gate-deleted errors also retained'))
    np.savez_compressed(out/'matched_image_reference.npz',values=values);shutil.copy2(__file__,out/'image_reference_source.py')
    allstats=stats['all'];good=allstats['both_image_good_n'];native_wrong=allstats['model_wrong_on_both_image_good']['native_refit']
    rows='\n'.join(f'| {name} | {v["n"]} | '+' | '.join(f'{v["mae"][k]:.2f}°' if v['mae'][k] is not None else '—' for k in METHODS)+' |' for name,v in stats.items())
    appendix=f'''

## 35002同位置、同九帧窗口的图像参考诊断

复用已完成输入，不新增模型拟合。每个35002条件只取固定第30帧，共9条件；V1窗口22–30帧、中心26；LK/FB也在相同9帧上取8个相邻图像运动的中位数。解析固定像素运动场在窗口内恒定已核对。参考方法先在16个独立随机纹理平移夹具通过22.5°方向检查。两方法是诊断参照，不代替解析真值。

| 评分分组 | 同批位置数 | 图像LK9 | 图像FB9 | 上轮8纹理 | 配对平均 | 配对原始点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

两个图像方法均<10°且FB往返一致性达标的位置有{good}个；其中原始点读出仍>22.5°的有{native_wrong}个。该子集仅用于离线定位，不用于实际门控、替换或重新计算完整场输出。完整位置、门控删除位置及有明显水平分量的位置均另行报告，没有只挑图像方法容易的位置作为全局成绩。

这些数据可确认“具体哪些位置图像参考读对、当前V1读出没读对”。仍不能区分全部V1编码、只保留五点的特征限制与解码器能力；两个图像方法也错的位置，不能据此证明原图没有运动信息。本诊断只有固定单帧，不能替代75条件完整20帧验收，也不用于调参。

逐像素证据、分组和参考自检见matched_image_reference.json/npz，源码快照image_reference_source.py。
'''
    report=out/'REPORT.md';report.write_text(report.read_text(encoding='utf-8')+appendix,encoding='utf-8')
    artifact=load(out/'artifact.json');artifact['image_reference_evidence']=['matched_image_reference.json','matched_image_reference.npz','image_reference_source.py'];dump_json(out/'artifact.json',artifact)
    print(json.dumps(dict(all=allstats,horizontal=stats['horizontal_component'],reference_self_checks=len(checks)),ensure_ascii=False))


if __name__=='__main__':main()
