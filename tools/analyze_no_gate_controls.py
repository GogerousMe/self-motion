"""Export fixed no-gate results and a paired figure, without parameter selection."""
import argparse,sys,shutil,csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    assert load(run/'completion.json')['complete'];plan=load(run/'plan.json');assert all(file_sha256(ROOT/f)==h for f,h in plan['frozen'].items())
    items=load(run/'summary.json');rows=[]
    for s in items:
        c=s['case'];a,b=s['heading']['old'],s['heading']['no_gate'];x,y=s['local']['old'],s['local']['no_gate']
        rows.append(dict(scene=c['scene'],heading_deg=c['heading_deg'],static=c['static'],old_candidate_mae=a['candidate_mae_deg'],no_gate_candidate_mae=b['candidate_mae_deg'],old_formal_mae=a['formal_mae_deg'],no_gate_formal_mae=b['formal_mae_deg'],old_valid=a['valid_frames'],no_gate_valid=b['valid_frames'],old_coverage=x['coverage'],no_gate_coverage=y['coverage'],old_local_mae=x['direction_mae_deg'],no_gate_local_mae=y['direction_mae_deg'],old_horizontal_slope=x['horizontal_slope'],no_gate_horizontal_slope=y['horizontal_slope'],old_common_mae=s['common_valid_mae_deg']['old'],no_gate_common_mae=s['common_valid_mae_deg']['no_gate']))
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__no_gate_controls__v01';out.mkdir(parents=True,exist_ok=False)
    for f in ['REPORT.md','aggregate.json','summary.json']:shutil.copy2(run/f,out/f)
    dump_json(out/'per_condition.json',rows)
    with (out/'per_condition.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    moving=[r for r in rows if not r['static']];index=np.arange(len(moving));fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,constrained_layout=True)
    for ax,key,title,scale in zip(axes,['candidate_mae','coverage','local_mae'],['All-frame candidate heading MAE / deg','Local output coverage / %','Local direction MAE / deg'],[1,100,1]):
        for offset,branch,color,label in [(-.18,'old','#637ea4','Old gate'),(.18,'no_gate','#df8c40','Hard gate OFF')]:
            ax.bar(index+offset,[r[branch+'_'+key]*scale for r in moving],.36,color=color,label=label)
        ax.set_ylabel(title);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    for i,r in enumerate(moving):axes[0].text(i+.18,r['no_gate_candidate_mae']+.05,f'{r["no_gate_valid"]}/20',ha='center',fontsize=8)
    axes[0].set_ylim(top=max(max(r['old_candidate_mae'],r['no_gate_candidate_mae']) for r in moving)+.7);axes[0].legend()
    axes[1].axhline(95,color='gray',ls='--',lw=1);axes[2].axhline(22.5,color='gray',ls='--',lw=1);axes[2].set_xticks(index,[f'{r["scene"]}\n{r["heading_deg"]:+d} deg' for r in moving]);fig.suptitle('Old hard motion gate ON vs OFF: same V1 / frozen amplitude recipe, reliability and MSTd\n80x80 / 50ms / 3m/s / seed13001; evaluate frames20-39')
    fig.savefig(out/'paired_metrics.png',dpi=150);plt.close(fig)
    with (out/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\n\n![前后对照](paired_metrics.png)\n')
    shutil.copy2(__file__,out/'analysis_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],stimulus_ids=[],input_paths=[str(run.relative_to(ROOT))],input_sha256=file_sha256(run/'summary.json'),notes='Hard motion mask OFF paired comparison; all-frame candidates, formal coverage, static false publications and local structure; no test tuning.'))
    print('OUTPUT',out,flush=True);print(load(out/'aggregate.json'),flush=True)

if __name__=='__main__':main()
