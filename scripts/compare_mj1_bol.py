#!/usr/bin/env python
"""Compare fixed SBI centres with canonical CC measurements and run BOL legs."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import traceback

import numpy as np
import pandas as pd
import pybamm

from calibration.mj1_pretrained_model import _sha256
from calibration.mj1_direct_validation import write_json
from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
from data_ingestion.vito_compact import measurement_curves
from degradation.initialization import (
    CasadiSafeMj1BolRunner, CoulombLeg, decode_mj1_intrinsic_sample,
    execute_bol_initialization,
)

CELLS = [78, 79, 82, 83, 85, 86, 87, 88, 89, 91]


def comparison_metrics(t_exp, v_exp, t_sim, v_sim):
    """No time stretching or extrapolation; report overlap and endpoint error."""
    mask = (t_exp >= t_sim[0]) & (t_exp <= t_sim[-1])
    if mask.sum() < 2:
        raise ValueError('fewer than two overlapping measurement points')
    residual = np.interp(t_exp[mask], t_sim, v_sim) - v_exp[mask]
    return dict(
        rmse_mv=float(np.sqrt(np.mean(residual**2)) * 1000),
        mae_mv=float(np.mean(abs(residual)) * 1000),
        max_abs_error_mv=float(np.max(abs(residual)) * 1000),
        compared_points=int(mask.sum()), experimental_points=len(t_exp),
        time_coverage_fraction=float(max(0, min(t_sim[-1], t_exp[-1]) - max(t_sim[0], t_exp[0])) / (t_exp[-1] - t_exp[0])),
        experimental_duration_s=float(t_exp[-1] - t_exp[0]),
        simulated_duration_s=float(t_sim[-1] - t_sim[0]),
        duration_error_s=float((t_sim[-1] - t_sim[0]) - (t_exp[-1] - t_exp[0])),
    )


def step_frame(solution):
    step = solution.cycles[-1].steps[-1]
    t = np.asarray(step['Time [s]'].entries).ravel()
    return pd.DataFrame(dict(
        time_s=t - t[0], voltage_v=np.asarray(step['Terminal voltage [V]'].entries).ravel(),
        current_a=-np.asarray(step['Current [A]'].entries).ravel(),
    ))


def final_state_vector(solution):
    """Serialize only the final model state when an experiment used mixed controls."""
    last_state = getattr(solution, "last_state", solution)
    return np.asarray(last_state.y[:, -1]).ravel()


def run_cell(args):
    baseline = args.cell_id == 0
    cell = 78 if baseline else args.cell_id
    target = args.output_dir / ('prior_center_baseline' if baseline else f'cell_{cell}')
    target.mkdir(parents=True, exist_ok=False)
    prep = args.prepared_root / f'cell_{cell}'
    binding = json.loads((prep / 'report.json').read_text())
    center_path = args.centers_root / f'cell_{cell}' / 'center_11.npy'
    center_report = json.loads((center_path.parent / 'report.json').read_text())
    assert _sha256(prep / 'observation_100.npy') == center_report['input_sha256']
    sample = np.load(center_path, allow_pickle=False)
    if baseline:
        prior = json.loads((args.project_root / 'results/sbi_lg_mj1/direct_validation/cell_78/20260921T145556760102Z/seed_0/result.json').read_text())
        sample = (np.asarray(prior['prior_low']) + np.asarray(prior['prior_high'])) / 2
    params = get_base_params_mj1(decode_mj1_intrinsic_sample(sample))
    directory = args.data_root / 'cleaned' / f'cell_{cell}'
    meta = json.loads((directory / 'metadata.json').read_text())
    assert meta['preprocessing']['source_sha256'] == binding['source_sha256']
    ids = [binding[role]['measurement_id'] for role in ('inference', 'blind')]
    curves = measurement_curves(directory, ids)
    capacities = pd.read_csv(directory / 'capacity_measurements.csv').set_index('measurement_id')
    report = dict(cell_id=cell, kind='pickle_prior_center_baseline' if baseline else 'sbi_raw_flow_center',
                  center_sha256=None if baseline else _sha256(center_path),
                  center_model_coordinates=sample.tolist(), input_binding=binding,
                  model_sha256=center_report['model_sha256'], pybamm_version=pybamm.__version__,
                  solver='Casadi safe', rtol=1e-3, atol=1e-3, temperature_k=298.15,
                  degradation='constant SEI; no ageing calibration', comparisons=[], bol_legs=[],
                  started_utc=datetime.now(timezone.utc).isoformat(), slurm_job=os.getenv('SLURM_JOB_ID'),
                  source_sha256={str(p.relative_to(args.project_root)): _sha256(p) for p in
                     [Path(__file__).resolve(), args.project_root/'src/degradation/initialization.py', args.project_root/'configs/cell_specs/lg_mj1_spec.py']})
    write_json(target / 'report.json', report)
    runner = CasadiSafeMj1BolRunner()
    for role, mid in zip(('inference', 'held_out'), ids):
        c = curves[mid]
        expected = binding['inference' if role == 'inference' else 'blind']['source_rows']
        assert c.source_row.tolist() == list(range(expected[0], expected[1]+1))
        c[['time_s', 'voltage_v', 'current_a', 'source_row', 'measurement_id']].to_csv(target / f'{role}_measured.csv', index=False)
        current = abs(float(c.current_a.median()))
        row = dict(role=role, measurement_id=int(mid), current_a=current,
                   experimental_capacity_cc_ah=float(capacities.loc[mid, 'capacity_cc_ah']))
        try:
            leg = CoulombLeg(role, 'discharge', current / 3.5, -current, None, 0, 2.5)
            result = runner(params, leg, None)
            sim = step_frame(result.state)
            sim.to_csv(target / f'{role}_simulated.csv', index=False)
            row.update(comparison_metrics(c.time_s.to_numpy(), c.voltage_v.to_numpy(), sim.time_s.to_numpy(), sim.voltage_v.to_numpy()))
            row.update(status='completed', simulated_capacity_ah=result.delivered_ah,
                       capacity_error_pct=100*(result.delivered_ah / row['experimental_capacity_cc_ah']-1),
                       termination=result.state.cycles[-1].steps[-1].termination,
                       voltage_cutoff_reached=result.voltage_limit_reached)
        except Exception:
            trace = traceback.format_exc()
            (target / f'{role}_error.txt').write_text(trace)
            row.update(status='error', error=trace.splitlines()[-1])
        report['comparisons'].append(row)
        write_json(target / 'report.json', report)

    def record_leg(values, leg, previous):
        result = runner(values, leg, previous)
        frame = step_frame(result.state)
        frame.to_csv(target / f'bol_{leg.name}.csv', index=False)
        report['bol_legs'].append(dict(**asdict(leg), delivered_ah=result.delivered_ah,
            duration_s=float(frame.time_s.iloc[-1]), final_voltage_v=float(frame.voltage_v.iloc[-1]),
            voltage_cutoff_reached=result.voltage_limit_reached,
            current_limit_reached=result.current_limit_reached,
            charge_target_reached=result.charge_target_reached,
            termination=result.state.cycles[-1].steps[-1].termination))
        write_json(target / 'report.json', report)
        return result

    try:
        bol = execute_bol_initialization(sample, record_leg)
        np.save(target / 'final_state.npy', final_state_vector(bol.final_state))
        report['bol'] = dict(
            status='completed', effective_capacity_ah=bol.effective_capacity_ah,
            charge_cc_ah=bol.charge_cc_ah, charge_cv_ah=bol.charge_cv_ah,
            charge_end_soc=bol.charge_end_soc, reached_90pct=bol.reached_90pct,
            charge_termination=bol.charge_termination, final_soc=bol.final_soc,
        )
    except Exception:
        trace = traceback.format_exc()
        (target / 'bol_error.txt').write_text(trace)
        report['bol'] = dict(status='error', error=trace.splitlines()[-1])
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(target / 'report.json', report)
    print(json.dumps(dict(output=str(target), comparisons=report['comparisons'], bol=report['bol'])), flush=True)


def summarize(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reports = [json.loads(p.read_text()) for p in sorted(root.glob('*/report.json'))]
    rows = [dict(cell_id=r['cell_id'], kind=r['kind'], **c) for r in reports for c in r['comparisons']]
    pd.DataFrame(rows).to_csv(root/'comparison_summary.csv', index=False)
    bol_rows = []
    for r in reports:
        b = dict(cell_id=r['cell_id'], kind=r['kind'], **r['bol'])
        legs = r['bol_legs']
        if legs:
            b['anchor_capacity_ah'] = legs[0]['delivered_ah']
        if b['status'] == 'completed':
            b['outcome'] = (
                'completed_to_10pct_from_90pct'
                if b['reached_90pct']
                else 'completed_to_10pct_after_cv_current_cutoff'
            )
        elif 'before 80% SOC' in b.get('error', ''):
            b['outcome'] = 'charge_voltage_cutoff_before_80pct'
        b.setdefault('outcome', b['status'])
        bol_rows.append(b)
    pd.DataFrame(bol_rows).to_csv(root/'bol_summary.csv', index=False)
    bol_outcome = {b['cell_id']: b['outcome'] for b in bol_rows if b['kind']=='sbi_raw_flow_center'}
    cells = [r for r in reports if r['kind']=='sbi_raw_flow_center']
    for role in ('inference', 'held_out'):
        fig, axes = plt.subplots(5, 2, figsize=(12, 17), constrained_layout=True)
        for ax, r in zip(axes.flat, cells):
            d=root/f"cell_{r['cell_id']}"
            obs=pd.read_csv(d/f'{role}_measured.csv')
            ax.plot(obs.time_s, obs.voltage_v, color='black', label='Measured CC')
            if (d/f'{role}_simulated.csv').exists():
                sim=pd.read_csv(d/f'{role}_simulated.csv')
                ax.plot(sim.time_s, sim.voltage_v, label='SBI-centre DFN')
            metric=next(c for c in r['comparisons'] if c['role']==role)
            title=f"Cell {r['cell_id']} | " + (f"RMSE {metric['rmse_mv']:.1f} mV; coverage {metric['time_coverage_fraction']:.1%}" if 'rmse_mv' in metric else metric['status'])
            ax.set(title=title, xlabel='Time (s)', ylabel='Voltage (V)')
            ax.grid(alpha=.2); ax.legend()
        fig.suptitle(f'VITO MJ1 25 C: {role} CC replay (no time rescaling)')
        fig.savefig(root/f'{role}_comparison.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(12, 17), constrained_layout=True)
    for ax, r in zip(axes.flat, cells):
        elapsed = 0.0
        for leg in r['bol_legs']:
            frame = pd.read_csv(root/f"cell_{r['cell_id']}"/f"bol_{leg['name']}.csv")
            ax.plot((frame.time_s + elapsed)/3600, frame.voltage_v, label=leg['name'])
            elapsed += float(frame.time_s.iloc[-1])
        ax.axhline(4.2, ls=':', color='gray'); ax.axhline(2.5, ls=':', color='gray')
        ax.set(title=f"Cell {r['cell_id']}: {bol_outcome[r['cell_id']]}", xlabel='Cumulative time (h)', ylabel='Voltage (V)')
        ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.suptitle('BOL conditioning: 0.5C anchor, CC-CV charge, discharge to 10%')
    fig.savefig(root/'bol_conditioning.png', dpi=160)
    plt.close(fig)
    lines=['# MJ1 SBI-centre DFN versus measured CC', '',
           'All runs use the saved cell centres, Casadi safe, constant SEI and no degradation fitting.',
           'Inference is the conditioning measurement; held_out is the separate repeated CC discharge, not external validation.',
           'The experimental reference is first_observed_not_proven_bol. Each replay starts independently from the saved SBI electrode state; no initial_soc reset or theta clipping is applied.',
           'RMSE uses only common physical time at experimental sample times; no extrapolation or time stretching.',
           'Experimental capacity is canonical CC counter increment (not CC+CV). The 0.5C BOL anchor has no matched measured reference here.', '',
           '| Cell | Role | RMSE mV | Coverage | Capacity error % |', '|---|---|---:|---:|---:|']
    for c in rows:
        if c['kind']=='sbi_raw_flow_center':
            lines.append(f"| {c['cell_id']} | {c['role']} | {c.get('rmse_mv', float('nan')):.2f} | {c.get('time_coverage_fraction', 0):.1%} | {c.get('capacity_error_pct', float('nan')):.2f} |")
    lines += ['', '## BOL conditioning', '',
              '| Cell | Anchor Ah | CC Ah | CV Ah | Charge end SOC | Reached 90% | Outcome |',
              '|---|---:|---:|---:|---:|---|---|']
    for b in bol_rows:
        name = str(b['cell_id']) if b['kind']=='sbi_raw_flow_center' else 'shared prior centre (Cell78 protocol)'
        lines.append(
            f"| {name} | {b.get('anchor_capacity_ah', float('nan')):.4f} | "
            f"{b.get('charge_cc_ah', float('nan')):.4f} | {b.get('charge_cv_ah', float('nan')):.4f} | "
            f"{b.get('charge_end_soc', float('nan')):.1%} | {b.get('reached_90pct', False)} | {b['outcome']} |"
        )
    lines += ['', '## Shared prior-centre baseline', '',
              'Baseline is evaluated on the Cell78 protocol only; it is not a cell-level SBI estimate.', '']
    for c in rows:
        if c['kind'] != 'sbi_raw_flow_center':
            lines.append(f"- {c['role']}: RMSE {c.get('rmse_mv', float('nan')):.2f} mV, coverage {c.get('time_coverage_fraction', 0):.1%}, capacity error {c.get('capacity_error_pct', float('nan')):.2f}%.")
    lines += ['', 'The experimental CC trace ends near 2.51 V; simulations use the prescribed 2.5 V event.',
              'Casadi safe locates voltage events with a 1e-5 residual offset. Cutoff is recognized from the named event, not a strict float comparison.',
              'All reported voltages/capacities use the saved SBI centres without fitting to either comparison curve.']
    (root/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cell-id', type=int, choices=[0]+CELLS)
    p.add_argument('--data-root', type=Path, default=root/'data/VITO_MJ1')
    p.add_argument('--centers-root', type=Path, default=root/'results/sbi_lg_mj1/sbi_raw_flow_centers/20260922T154500Z')
    p.add_argument('--prepared-root', type=Path, default=root/'results/sbi_lg_mj1/unbounded_flow_centers/20260922T153000Z/prepared')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--summarize', action='store_true')
    args=p.parse_args(); args.project_root=root
    if args.summarize:
        summarize(args.output_dir)
    elif args.cell_id is not None:
        run_cell(args)
    else:
        p.error('--cell-id or --summarize required')


if __name__=='__main__':
    main()
