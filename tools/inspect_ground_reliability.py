"""Calibration-only ground-field audit. GT is used for scoring, never decoding."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,GATE
from mstd.v1 import MotionEnergyV1
from mstd.direction_reliability import observable_fields,confidence
from mstd.reliability_scenes import camera_for,fixed_world,samples
from mstd.selfmotion import Motion
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run

def main():
    study=ROOT/'experiments/validation/20261119_183732_929__direction_reliability_study__py_rate_cpu__r01'
    state=load(study/'state.json');manifest=ROOT/state['calibration_manifest'];suite=load(manifest)
    case=next(c for c in suite['cases'] if c['scene']=='ground' and c['speed_mps']==3 and c['heading_deg']==0 and c['seed']==14001)
    pixels=np.memmap(manifest.parent/case['stimulus'],mode='r',dtype='u1',offset=25,shape=(40,80,80))
    v1=MotionEnergyV1(80,80,.05,'numpy','cpu');gate=load(ROOT/GATE)
    for i in range(31):raw=v1.step(pixels[i],i*.05)
    features,field,mask=observable_fields(raw,pixels[26],gate);prob=confidence(load(study/'confidence.json'),features)
    camera=camera_for();xy,flow,_=samples(camera,'ground',Motion(speed_mps=3,heading_deg=0),26,50)
    keep=(xy[:,0]>=6)&(xy[:,0]<74)&(xy[:,1]>=6)&(xy[:,1]<74)&(np.linalg.norm(flow,axis=1)>=.05)
    xy=xy[keep].astype(int);flow=flow[keep];pred=field[xy[:,1],xy[:,0]]
    def comparison(take):
        p=pred[take];f=flow[take];pu=p/np.maximum(np.linalg.norm(p,axis=1)[:,None],1e-12);fu=f/np.maximum(np.linalg.norm(f,axis=1)[:,None],1e-12)
        error=np.degrees(np.arccos(np.clip(np.sum(pu*fu,axis=1),-1,1)))
        return dict(samples=int(take.sum()),mean_direction_error_deg=float(error.mean()),
            predicted_unit_resultant=float(np.linalg.norm(pu.mean(axis=0))),gt_unit_resultant=float(np.linalg.norm(fu.mean(axis=0))))
    accepted=mask[xy[:,1],xy[:,0]]
    headingrun=ROOT/state['calibration_heading_run'];rows=[json.loads(s) for s in (headingrun/case['name']/'estimates.jsonl').read_text().splitlines()]
    result=dict(case=case,processed_frame=30,feature_center_frame=26,gt_used_only_for_scoring=True,
        all_truth_positions=comparison(np.ones(len(xy),bool)),gate_kept_truth_positions=comparison(accepted),
        gate_retained_truth_fraction=float(accepted.mean()),mstd_state=rows[30]['branches']['native'])
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__ground_reliability_audit__v01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'metrics.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].imshow(pixels[26],cmap='gray',vmin=0,vmax=255);axes[0,0].set_title('Actual input, center frame26')
    for ax,title,v,color in [(axes[0,1],'Frozen MT direction, gate kept',pred,'#00aaaa'),(axes[0,2],'Analytic motion GT: scoring only',flow,'#b58a00')]:
        ax.imshow(pixels[26],cmap='gray',vmin=0,vmax=255);select=((xy[:,0]%4)==0)&((xy[:,1]%4)==0)
        if color=='#00aaaa':select&=accepted
        unit=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-12)
        ax.quiver(xy[select,0],xy[select,1],unit[select,0],unit[select,1],color=color,angles='xy',scale_units='xy',scale=.3,width=.004)
        ax.set_title(title,fontsize=10)
    im=axes[1,0].imshow(prob,vmin=0,vmax=1,cmap='viridis');axes[1,0].set_title('New reliability probability');fig.colorbar(im,ax=axes[1,0],shrink=.7)
    im=axes[1,1].imshow(mask,cmap='gray',vmin=0,vmax=1);axes[1,1].set_title('Frozen motion gate')
    error=np.degrees(np.arccos(np.clip(np.sum(pred*flow,axis=1)/np.maximum(np.linalg.norm(pred,axis=1)*np.linalg.norm(flow,axis=1),1e-12),-1,1)))
    errors=np.full((80,80),np.nan);errors[xy[:,1],xy[:,0]]=error
    im=axes[1,2].imshow(errors,vmin=0,vmax=180,cmap='magma');axes[1,2].set_title('Local GT angular error');fig.colorbar(im,ax=axes[1,2],shrink=.7)
    fig.suptitle('Calibration ground, 0 deg, 3m/s | GT never enters prediction | fixed 4-frame center')
    fig.savefig(out/'ground_field.png',dpi=170);plt.close(fig);shutil.copy2(__file__,out/'analysis_snapshot.py')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[headingrun.name],
        stimulus_ids=[manifest.parent.name],input_paths=[state['calibration_manifest']],input_sha256=case['stimulus_sha256'],
        notes='Ground direction-field audit, calibration only. GT used solely for external scoring, never fed into model.'))
    print(out);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
