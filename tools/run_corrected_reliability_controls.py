"""Frozen three-way same-V1 trial, no test fitting or threshold selection."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.simulation import simulate
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_motion_rescue_controls import resolved_cfg
from run_steady_translation_scope import recorded
from run_residual_entry_controls import load,read_rows,score
from run_mt_spatial_controls import register_run
SOURCE='experiments/validation/20261124_125104_875__steady_scope_pilot_80x80_f000480__py_rate_cpu__r01'
UNGATED='experiments/validation/20261124_134836_096__no_gate_controls_80x80_f000480__py_rate_cpu__r01'

def main():
    source=ROOT/SOURCE;ungated=ROOT/UNGATED;plan=load(ungated/'plan.json');cases=plan['cases']
    frozen={f:file_sha256(ROOT/f) for f in ['configs/readouts/constraint_residual_v01.json','configs/readouts/motion_gate_v01.json','configs/readouts/legacy_reliability_v01.json','configs/readouts/corrected_reliability_candidate_v01.json','src/mstd/v1.py','src/mstd/tensor_pipeline.py']}
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];out=ROOT/'experiments/validation'/f'{stamp}__corrected_reliability_controls_80x80_f000480__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'plan.json',dict(cases=cases,source=SOURCE,ungated=UNGATED,frozen=frozen,training=False,test_used_for_selection=False,changed='only soft reliability; native vectors identical to no-gate reference',warmup_frames=20));shutil.copy2(__file__,out/'runner_snapshot.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[source.name,ungated.name,'20261124_140931_823__corrected_reliability_fit__py_rate_cpu__r01'],stimulus_ids=[],input_paths=[SOURCE,UNGATED],input_sha256=file_sha256(out/'plan.json'),notes='Frozen current-direction soft reliability vs both old-gated and ungated-old-weight controls; no test tuning; not promoted.')
    summaries=[]
    try:
        for j,c in enumerate(cases):
            print('[case]',j+1,len(cases),c['name'],flush=True);base=source/c['name'];oldfull=ungated/c['name']/'no_gate';folder=out/c['name']
            assert file_sha256(ROOT/c['stimulus'])==c['stimulus_sha256']
            cfg=resolved_cfg('configs/model_corrected_reliability_candidate_v01.json',c,'numpy','cpu');cfg['layers']['v1']=False;cfg['monitors']['v1']=False;cfg['heading_weighting']['stimulus_path']=str(ROOT/c['stimulus']);cfg.update(input=dict(kind='v1_recording',path=str(base/'monitors/v1')),output=str(folder));simulate(cfg)
            a=recorded(oldfull,'mt_vectors');b=recorded(folder,'mt_vectors');delta=float(np.max(np.abs(a-b)));assert delta==0; a._mmap.close();b._mmap.close()
            rows={k:read_rows(p/'estimates.jsonl') for k,p in [('old_gate',base),('no_gate_old_weight',oldfull),('no_gate_new_weight',folder)]};assert all(len(v)==40 for v in rows.values())
            truth=None if c['static'] else np.full(40,c['heading_deg']);metrics={k:score(v,truth,20,c['static']) for k,v in rows.items()}
            common=[i for i in range(20,40) if all(v[i]['bearing_valid'] for v in rows.values())]
            item=dict(case=c,branches=metrics,native_vector_max_delta=delta,common_valid_frames=len(common),common_valid_mae={k:float(np.mean([abs(v[i]['alpha_x_deg']-truth[i]) for i in common])) if common and truth is not None else None for k,v in rows.items()},static_false_all={k:sum(v['bearing_valid'] for v in rr) for k,rr in rows.items()} if c['static'] else None,local_directions='unchanged from no-gate trial; not re-labelled or smoothed')
            summaries.append(item);dump_json(folder/'paired_metrics.json',item);dump_json(out/'summary.json',summaries);print('[result]',c['name'],json.dumps(metrics),flush=True)
        assert all(file_sha256(ROOT/f)==h for f,h in frozen.items());dump_json(out/'completion.json',dict(complete=True,cases=12,promoted=False));artifact['status']='completed'
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
