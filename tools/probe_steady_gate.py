"""Offline attribution of missing ground directions; no runtime gate change."""
import argparse,sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.direction_reliability import observable_fields
from mstd.constraint_direction_readout import RateConstraints,head_from_v1
from mstd.v1_recording import iter_raw,dump_json
from mstd.calibration import file_sha256
from run_residual_entry_controls import load

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--case',default='c0041_test_ground');p.add_argument('--output',required=True);args=p.parse_args()
    run=ROOT/args.run;out=Path(args.output);out=out if out.is_absolute() else ROOT/out
    if out.exists():raise FileExistsError(out)
    case=next(c for c in load(run/'plan.json')['cases'] if c['name']==args.case);assert case['scene']=='ground'
    folder=run/args.case;a=np.load(folder/'local_samples.npz')['values'];cfg=load(folder/'model_config.json')
    model=load(ROOT/'configs/readouts/constraint_residual_v01.json');gate=load(ROOT/'configs/readouts/motion_gate_v01.json');solver=RateConstraints()
    im=np.memmap(ROOT/case['stimulus'],dtype='u1',offset=25,mode='r',shape=(40,case['height'],case['width']));allrows=[];delta=0.
    for i,raw in enumerate(iter_raw(folder/'monitors/v1')):
        if i<20:continue
        selected=a[a[:,0]==i];xy=selected[:,1:3].astype(int);x,y=xy.T
        f,original,mask=observable_fields(raw,im[i-4],gate);pre=np.linalg.norm(original[y,x],axis=1)
        h=head_from_v1(model,raw,solver,positions=xy);u=h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-12)
        err=np.degrees(np.arccos(np.clip(np.sum(u*selected[:,6:8],axis=1),-1,1)))
        emitted=selected[:,4]>=.02
        if emitted.any():delta=max(delta,float(np.max(abs(u[emitted]-selected[emitted,8:10]))))
        allrows.append(np.column_stack([selected[:,3],selected[:,4],selected[:,11],pre,mask[y,x],err]))
    assert delta<3e-5
    b=np.concatenate(allrows);groups=[]
    for lo,hi in [(0,.25),(.25,.5),(.5,1),(1,2),(2,4)]:
        v=b[(b[:,0]>=lo)&(b[:,0]<hi)];closed=v[:,4]==0;strong=v[:,3]>=.02
        target=closed&strong
        groups.append(dict(displacement=[lo,hi],samples=len(v),actual_coverage=float((v[:,1]>=.02).mean()) if len(v) else None,
          gate_closed_with_strong_original_evidence_fraction=float(target.mean()) if len(v) else None,
          gate_open_but_weak_fraction=float(((~closed)&(~strong)).mean()) if len(v) else None,
          gate_closed_and_weak_fraction=float((closed&(~strong)).mean()) if len(v) else None,
          missed_strong_samples=int(target.sum()),ungated_new_direction_mae_on_missed=float(v[target,5].mean()) if target.any() else None,
          ungated_new_direction_correct22p5_on_missed=float((v[target,5]<=22.5).mean()) if target.any() else None))
    dump_json(out,dict(run=run.relative_to(ROOT).as_posix(),case=args.case,GT_for_offline_scoring_only=True,no_actual_output_modified=True,diagnostic_head='exact same frozen residual head before original motion gate',diagnostic_vs_recorded_emitted_max_unit_delta=delta,gate_sha256=file_sha256(ROOT/'configs/readouts/motion_gate_v01.json'),groups=groups))
    print(json.dumps(groups,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
