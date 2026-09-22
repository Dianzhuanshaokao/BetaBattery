#!/usr/bin/env python
"""Verify supplemental archives and compare Fig2 OCP points without changing models."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pybamm

from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1,cathode_ocp_mj1
from data_ingestion.mj1_ocp_source_audit import parse_curve,compare_ocp_points
from degradation.mj1_dva import DOMAIN_N,DOMAIN_P
from scripts.data_processing.download_vito_mj1 import verify_file


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1')
    p.add_argument('--output-dir',type=Path,default=root/'results/vito_mj1/ocp_source_audit')
    p.add_argument('--plot',action='store_true',help='save source/local comparison figure')
    a=p.parse_args();manifest=json.loads((a.data_root/'manifests/ocp_supplements.json').read_text())
    integrity=[]
    for entry in manifest['files']:
        verified=verify_file(a.data_root/'raw'/entry['name'],entry['md5'],entry['size_bytes'])
        if not verified['valid']:raise ValueError(f"unverified supplement: {entry['name']}")
        integrity.append(dict(name=entry['name'],record_doi=entry['record_doi'],**verified))
    comparisons=[]
    with ZipFile(a.data_root/'raw/sturm_fast_charging.zip') as z:
        if z.testzip() is not None:raise ValueError('archive CRC failure')
        for member,function,domain,direction in [
            ('Fig2/Fig2a_Data1.txt',anode_ocp_mj1,DOMAIN_N,'SiC_lithiation'),
            ('Fig2/Fig2b_Data1.txt',cathode_ocp_mj1,DOMAIN_P,'NMC811_delithiation')]:
            raw=z.read(member);points=parse_curve(raw)
            local=lambda x:function(pybamm.Vector(x)).evaluate().ravel()
            comparisons.append(dict(member=member,member_sha256=hashlib.sha256(raw).hexdigest(),
                direction_from_source=direction,**compare_ocp_points(points,local,domain)))
        members=z.namelist()
    with ZipFile(a.data_root/'raw/sturm_model_suitability.zip') as z:
        if z.testzip() is not None:raise ValueError('archive CRC failure')
        validation_members=z.namelist()
    code=root/'configs/cell_specs/lg_mj1_spec.py'
    report=dict(integrity=integrity,comparisons=comparisons,
        source_members=members,validation_members=validation_members,
        local_ocp_code_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
        limitations=['identity_coordinate_mapping_not_yet_proven',
                     'source_lithiation_delithiation_pair_is_charge_direction',
                     'comparison_does_not_authorize_OCP_or_domain_replacement',
                     'not_current_VITO_cell_RPT_measurements'],publication_authorized=False)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    target=a.output_dir/'audit.json';stage=target.with_suffix('.partial')
    stage.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');stage.replace(target)
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        with ZipFile(a.data_root/'raw/sturm_fast_charging.zip') as z:
            for col,(item,function) in enumerate(zip(comparisons,[anode_ocp_mj1,cathode_ocp_mj1])):
                points=parse_curve(z.read(item['member']));x,y=points.T;lo,hi=item['local_domain']
                grid=np.linspace(lo,hi,1000)
                axes[0,col].plot(x,y,color='black',lw=1,label='Official Fig2 source')
                axes[0,col].plot(grid,function(pybamm.Vector(grid)).evaluate().ravel(),color='tab:red',label='Local analytic OCP')
                mask=(x>=lo)&(x<=hi)
                error=function(pybamm.Vector(x[mask])).evaluate().ravel()-y[mask]
                axes[1,col].plot(x[mask],1000*error,color='tab:blue')
                axes[1,col].axhline(0,color='black',lw=.5)
                axes[0,col].set_title(item['direction_from_source'])
                axes[0,col].set_ylabel('Potential / V');axes[0,col].legend()
                axes[1,col].set_ylabel('Local - source / mV')
                for ax in axes[:,col]:ax.set_xlabel('Lithiation coordinate (identity assumed)');ax.grid(alpha=.2)
        fig.suptitle('Source audit only: no coordinate refit or OCP replacement')
        fig.tight_layout();fig.savefig(a.output_dir/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(integrity_pass=len(integrity),comparisons=comparisons),indent=2))


if __name__=='__main__':main()
