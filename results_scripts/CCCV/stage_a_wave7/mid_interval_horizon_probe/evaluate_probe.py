#!/usr/bin/env python3
"""Evaluate Wave 7 Track 7B using only the four registered pure-dev cells."""
from __future__ import annotations
import argparse, json, statistics, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
ROOT=Path('/home/zxsun/BetaBattery')
PROBE=ROOT/'results/CCCV/stage_a_wave7/mid_interval_horizon_probe'
ANC=ROOT/'results/CCCV/stage_a_wave3/seven_d_pool_extended_dsei'
SPLIT=ROOT/'configs/internal/sbi_0p1c_real_split.json'
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from identification_7d.cccv_interval_model import EXTENDED_ANCHOR_D_SEI_LOG10, extended_dsei_log10_to_u
from scripts import joule_mj1_cccv_interval as cli

def load(p): return json.loads(Path(p).read_text())
def sacct(job):
 out=subprocess.check_output(['sacct','-j',str(job),'--parsable2','--noheader','-o','JobID,State,ExitCode,Elapsed,NodeList'],text=True)
 rows=[]
 for line in out.splitlines():
  x=line.split('|')
  if len(x)>=5 and '.' not in x[0]: rows.append(dict(job_id=x[0],state=x[1],exit_code=x[2],elapsed=x[3],node=x[4]))
 return {'slurm_job_id':str(job),'task_count':sum('_' in r['job_id'] for r in rows),'completed_0_0_count':sum('_' in r['job_id'] and r['state']=='COMPLETED' and r['exit_code']=='0:0' for r in rows),'tasks':rows}
def static_curve(prefix,cid,rpt):
 vals=[]
 for a in range(6):
  rep=load(ANC/f'{prefix}_cell_{cid}_rpt_{rpt}_anc_{a}'/'cccv_interval_report.json')
  ps=rep['capacity_probes']; vals.append((float(ps[0]['capacity_ah'])-float(ps[100]['capacity_ah']))*1000)
 us=np.asarray([extended_dsei_log10_to_u(d) for d in EXTENDED_ANCHOR_D_SEI_LOG10],dtype=float)
 return CubicSpline(us,np.asarray(vals,dtype=float),extrapolate=True)
def cons_details(cycles,start):
 li={}; pv={}
 for c in cycles:
  off=int(c['cycle_number'])-int(start); x=c.get('whole_cell_lithium_balance_residual_mol')
  if isinstance(x,(int,float)): li[off]=abs(float(x))
  bu=c.get('boundary_update') or {}; dg=bu.get('diagnostics') or {}; x=dg.get('physical_pore_volume_conservation_residual_m3')
  if isinstance(x,(int,float)): pv[off]=abs(float(x))
 return li,pv

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--job-id',required=True); ap.add_argument('--manifest',type=Path,default=PROBE/'probe_manifest.json'); ap.add_argument('--output',type=Path,default=PROBE/'probe_report.json'); a=ap.parse_args()
 man=load(a.manifest); split=load(SPLIT)['cell_ids']; dev=set(map(int,split['development'])); val=set(map(int,split['validation'])); test=set(map(int,split['test']))
 sl=sacct(a.job_id); sb={int(r['job_id'].split('_')[-1]):r for r in sl['tasks'] if '_' in r['job_id']}; rows=[]
 for t in man['tasks']:
  cid=int(t['cell_id']); assert cid in {29,47,60,69} and cid in dev and cid not in val|test
  rep=load(Path(t['output_dir'])/'cccv_interval_report.json'); gate=rep.get('m1_gate') or (load(Path(t['output_dir'])/'m1_gate.json') if (Path(t['output_dir'])/'m1_gate.json').is_file() else {}); probes=rep.get('capacity_probes') or rep.get('partial_capacity_probes') or []
  cap={int(p['cycle_index']):float(p['capacity_ah']) for p in probes if p.get('capacity_ah') is not None}
  cycles=rep.get('cycle_records') or rep.get('partial_cycle_records') or []
  handoffs=rep.get('handoff_records') or rep.get('partial_handoffs') or []
  hb={int(h['handoff_cycle_k']):h for h in handoffs}
  diffs=[(cap[k+1]-cap[k])*1000 for k in range(100) if k in cap and k+1 in cap]
  m2=len(cap)==101 and len(diffs)==100 and all(d<0 for d in diffs)
  li,pv=cons_details(cycles,int(t['start_rpt']))
  tol=rep.get('conservation_tolerances') or {}; cont=False
  if cycles and len(cycles)==100:
   try: cont=bool(cli._continuous_conservation_pass(rep,lithium_tolerance_mol=float(tol.get('lithium_mol',1e-12)),volume_tolerance_m3=float(tol.get('pore_volume_m3',0.0))) and max(li.values(),default=float('inf'))<=1e-12 and max(pv.values(),default=float('inf'))==0.0)
   except Exception: cont=False
  upd=list(t['updates']); k2=int(t['analysis_k2']); dsei=float(t['analysis_d_sei_log10']); alpha=static=None; dq0k=dqk100=dqtotal=None
  if all(k in cap for k in (0,k2,100)):
   static=float(static_curve(t['anchor_prefix'],cid,int(t['start_rpt']))(extended_dsei_log10_to_u(dsei)))
   dq0k=(cap[0]-cap[k2])*1000; dqk100=(cap[k2]-cap[100])*1000; dqtotal=(cap[0]-cap[100])*1000
   alpha=dqk100/static if static!=0 else None
  boundaries=[]
  for u in upd:
   k=int(u['cycle']); boundaries.append({'k':k,'qk_minus_prev_mah':(cap[k]-cap[k-1])*1000 if k in cap and k-1 in cap else None,'qnext_minus_qk_mah':(cap[k+1]-cap[k])*1000 if k+1 in cap and k in cap else None})
  rows.append({'task_index':int(t['task_index']),'run_id':t['run_id'],'arm':t['arm'],'cell_id':cid,'protocol_code':t['protocol_code'],'k2':k2,'updates':upd,'run_status':rep.get('status'),'failure_message':rep.get('failure_message'),'slurm':sb.get(int(t['task_index'])),'m1_error_mah':gate.get('e0_mAh'),'m1_pass':gate.get('m1_pass'),'m2_strict_steps':sum(d<0 for d in diffs),'m2_pass':m2,'boundaries':boundaries,'max_li_residual_mol':max(li.values()) if li else None,'li_k20':li.get(20),'li_k21':li.get(21),'li_k2':li.get(k2),'li_k2p1':li.get(k2+1),'max_pore_volume_residual_m3':max(pv.values()) if pv else None,'pv_k20':pv.get(20),'pv_k21':pv.get(21),'pv_k2':pv.get(k2),'pv_k2p1':pv.get(k2+1),'continuous_conservation_pass':cont,'handoff_invariants_pass':bool(handoffs) and all(all(h.get('invariants',{}).values()) for h in handoffs),'handoff_scheduled_count':len(upd),'handoff_executed_count':len(handoffs),'all_scheduled_handoffs_reached':len(handoffs)==len(upd),'handoffs':handoffs,'dq_0_k2_mah':dq0k,'dq_k2_100_mah':dqk100,'dq_total_mah':dqtotal,'static_dq_0_100_cubic_mah':static,'alpha_k2':alpha,'wall_time_s':rep.get('wall_time_s')})
 alpha_means={}
 for k in (30,40,50):
  xs=[r['alpha_k2'] for r in rows if r['arm']=='arm1_alpha' and r['k2']==k and r['alpha_k2'] is not None]
  alpha_means[k]=statistics.mean(xs) if xs else None
 for r in rows:
  if r['arm'].startswith('arm2') and r['dq_total_mah'] is not None and r['static_dq_0_100_cubic_mah'] is not None:
   am=alpha_means.get(r['k2']); linear=(100-r['k2'])/100
   r['superposition']={'alpha_arm1_mean':am,'pred_arm1_mean_mah':r['dq_0_k2_mah']+am*r['static_dq_0_100_cubic_mah'] if am is not None else None,'err_arm1_mean_mah':r['dq_total_mah']-(r['dq_0_k2_mah']+am*r['static_dq_0_100_cubic_mah']) if am is not None else None,'pred_linear_mah':r['dq_0_k2_mah']+linear*r['static_dq_0_100_cubic_mah'],'err_linear_mah':r['dq_total_mah']-(r['dq_0_k2_mah']+linear*r['static_dq_0_100_cubic_mah'])}
  else:r['superposition']=None
 for r in rows: r['objective_run_complete']=bool(r['m1_pass'] is True and r['m2_pass'] is True and r['continuous_conservation_pass'] is True and r['handoff_invariants_pass'] is True and r['m2_strict_steps']==100)
 complete=all(r['objective_run_complete'] and r.get('slurm',{}).get('state')=='COMPLETED' and r.get('slurm',{}).get('exit_code')=='0:0' for r in rows)
 out={'status':'completed' if complete else 'incomplete','purpose':man['purpose'],'slurm':sl,'dev_cells_only':True,'development_cells_read':sorted({r['cell_id'] for r in rows}),'validation_cells_read':0,'test_cells_read':0,'roster_json_read':False,'cleaned_data_read':False,'parameter_truth_available':False,'verdict_emitted':False,'exact_waveform_match':False,'release_ready':False,'arm1_alpha_means':alpha_means,'aggregate':{'task_count':len(rows),'slurm_completed_0_0':sl['completed_0_0_count'],'run_completed':sum(r['objective_run_complete'] for r in rows),'m1_pass':sum(r['m1_pass'] is True for r in rows),'m2_pass':sum(r['m2_pass'] for r in rows),'conservation_pass':sum(r['continuous_conservation_pass'] for r in rows),'handoff_invariants_pass':sum(r['handoff_invariants_pass'] for r in rows),'all_scheduled_handoffs_reached':sum(r['all_scheduled_handoffs_reached'] for r in rows),'max_li_residual_mol':max((r['max_li_residual_mol'] or 0 for r in rows),default=None),'max_pore_volume_residual_m3':max((r['max_pore_volume_residual_m3'] or 0 for r in rows),default=None)},'runs':rows}
 a.output.write_text(json.dumps(out,indent=2)+'\n')
 lines=['# Wave 7 Track 7B：纯开发集控制权与双更新探针','',f"- Slurm array JobID `{a.job_id}`：`{sl['completed_0_0_count']}/{sl['task_count']} COMPLETED 0:0`；完整物理运行 `{out['aggregate']['run_completed']}/{len(rows)}`。",'- 合规：`dev_cells_only=true, validation_cells_read=0, test_cells_read=0, roster_json_read=false, cleaned_data_read=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false, release_ready=false`。',f"- 汇总：M1 `{out['aggregate']['m1_pass']}/{len(rows)}`，M2 `{out['aggregate']['m2_pass']}/{len(rows)}`，全程守恒 `{out['aggregate']['conservation_pass']}/{len(rows)}`，已执行 handoff invariants `{out['aggregate']['handoff_invariants_pass']}/{len(rows)}`，所有预定 handoff 均到达 `{out['aggregate']['all_scheduled_handoffs_reached']}/{len(rows)}`。",'', '| Task | Run | Slurm | M1 (mAh) | M2 | 边界 ΔQ (mAh) | max Li (mol) | max pore (m³) | 守恒 / handoff | αK | 双更新叠加误差：Arm1均值 / 线性 (mAh) |','|---:|---|---|---:|---:|---|---:|---:|---|---:|---:|']
 fmt=lambda x,n=3: '—' if x is None else f'{x:.{n}f}'
 sci=lambda x: '—' if x is None else f'{x:.2e}'
 for r in rows:
  b='; '.join(f"{x['k']}→{x['k']+1}:{fmt(x['qnext_minus_qk_mah'])}" for x in r['boundaries']) or '—'; sp=r['superposition'] or {}; serr=f"{fmt(sp.get('err_arm1_mean_mah'))} / {fmt(sp.get('err_linear_mah'))}" if sp else '—'; slr=r.get('slurm') or {}
  lines.append(f"| {r['task_index']} | {r['run_id']} | {slr.get('state','—')} {slr.get('exit_code','—')} ({slr.get('elapsed','—')}) | {fmt(r['m1_error_mah'],2)} ({r['m1_pass']}) | {r['m2_strict_steps']}/100 ({r['m2_pass']}) | {b} | {sci(r['max_li_residual_mol'])} | {sci(r['max_pore_volume_residual_m3'])} | {r['continuous_conservation_pass']} / {r['handoff_invariants_pass']} ({r['handoff_executed_count']}/{r['handoff_scheduled_count']}) | {fmt(r['alpha_k2'],4)} | {serr} |")
 lines+=['',f"Arm 1 mean α: K=30 `{fmt(alpha_means[30],4)}`, K=40 `{fmt(alpha_means[40],4)}`, K=50 `{fmt(alpha_means[50],4)}`。",'']
 (a.output.with_name(a.output.stem+'_summary.md')).write_text('\n'.join(lines))
 print('\n'.join(lines))
if __name__=='__main__': main()
