#!/usr/bin/env python
"""Plot a saved DVA trial against measured curves; never refits or publishes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data_ingestion.vito_compact import measurement_curves
from degradation.mj1_dva import mj1_ocps, voltage_curve


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cell',type=int,default=78)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1/cleaned')
    p.add_argument('--output-dir',type=Path,default=root/'results/vito_mj1/dva_trial')
    a=p.parse_args()
    report=json.loads((a.output_dir/f'cell_{a.cell}.json').read_text())
    records=report['results']
    curves=measurement_curves(a.data_root/f'cell_{a.cell}',[r['measurement_id'] for r in records])
    neg,pos=mj1_ocps()
    fig,axes=plt.subplots(len(records),2,figsize=(10,3*len(records)),squeeze=False)
    for ax,record in zip(axes,records):
        fit=record['fit'];curve=curves[record['measurement_id']]
        q=curve.discharge_capacity_ah.to_numpy();q=q-q[0]
        v=curve.voltage_v.to_numpy()
        pred=voltage_curve(q,fit['q_ne_ah'],fit['q_pe_ah'],fit['x_full'],fit['y_full'],neg,pos)
        error=pred-v
        assert np.isclose(np.sqrt(np.mean(error**2)),fit['rmse_v'],rtol=1e-8)
        ax[0].plot(q,v,label='Measured C/20',color='black')
        ax[0].plot(q,pred,label='Fixed-OCP fit',color='tab:red')
        ax[0].set(title=f"Cell {a.cell}, RPT {record['rpt_id']}",ylabel='Voltage / V',xlabel='Discharged capacity / Ah')
        ax[0].legend()
        ax[1].plot(q,error*1000,color='tab:blue');ax[1].axhline(0,color='gray',lw=.7)
        ax[1].set(title=f"RMSE {fit['rmse_v']*1000:.1f} mV — TRIAL ONLY",ylabel='Fit - measured / mV',xlabel='Discharged capacity / Ah')
        for item in ax:item.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(a.output_dir/f'cell_{a.cell}_fit.png',dpi=140)
    plt.close(fig)


if __name__=='__main__': main()
