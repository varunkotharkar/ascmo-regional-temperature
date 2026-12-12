#!/usr/bin/env python3
"""Render selected saved numerical score maps; no model fitting or raw data needed."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from rwg_revision.verification import Verifier


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-dir',type=Path,required=True)
    p.add_argument('--models',default='M1,Hybrid_M1,PP_Hybrid_M1,CLIM_ADJ,PP_CLIM_ADJ')
    p.add_argument('--leads',default='1,7,30,120')
    args=p.parse_args()
    with np.load(args.task_dir/'spatial_scores.npz',allow_pickle=False) as f:
        names=f['models'].tolist()
        selected=[name for name in args.models.split(',') if name in names]
        if not selected:
            p.error('None of the requested models are present')
        score=f['scores'][[names.index(name) for name in selected]]
        horizons=f['horizons'].tolist()
    plot=object.__new__(Verifier)
    plot.data=json.loads((args.task_dir/'grid_metadata.json').read_text())
    plot.cfg=SimpleNamespace(verification_map_horizons=[int(h) for h in args.leads.split(',')],plot_dpi=130)
    plot.models=selected
    plot.horizons=horizons
    plot.out=args.task_dir/'selected_figures'
    plot.out.mkdir(exist_ok=True)
    plot.origins=range(json.loads((args.task_dir/'COMPLETED.json').read_text())['n_origins'])
    plot._maps(score)
    print('Figures:',plot.out/'maps')


if __name__=='__main__':
    main()
