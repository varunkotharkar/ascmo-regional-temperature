#!/usr/bin/env python3
"""Export complete score tables, fitted metadata, and compact numeric diagnostics.

Independent ZIP parts contain gzip CSVs and compressed NPZs. Raw forecasts,
checkpoints and full spatial sufficient statistics remain in the results tree.
No rerunning models, recompressing PNGs, or binary splitting of ZIP files.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import numpy as np
from manage_final import validate_completion, task_directory
from rwg_revision.runner import read_config, task_list
from rwg_revision.common import source_fingerprint, write_json


def array_summary(x):
    x=np.asarray(x)
    result=dict(shape=list(x.shape),dtype=str(x.dtype))
    if np.issubdtype(x.dtype,np.number):
        finite=np.isfinite(x)
        result['nonfinite']=int(x.size-finite.sum())
        y=x[finite]
        if y.size:
            result['quantiles_0_1_5_50_95_99_100']=np.quantile(y,[0,.01,.05,.5,.95,.99,1]).tolist()
            result['mean']=float(y.mean(dtype=np.float64))
    return result


class Parts:
    def __init__(self, folder, maximum):
        self.folder,self.maximum=folder,maximum
        self.archive=None
        self.paths=[]
        self.entries=[]
        self.size=0

    def add(self,name,payload):
        cost=len(payload)+2*len(name.encode())+256
        if cost>self.maximum:
            raise ValueError(f'Item too large for --part-mib: {name}. Increase that option.')
        if self.archive is None or self.size+cost+4096>self.maximum:
            self.close()
            path=self.folder/f'final_review_part_{len(self.paths)+1:03d}.zip'
            self.paths.append(path)
            self.archive=ZipFile(path,'x',ZIP_STORED,allowZip64=True)
            self.size=0
        self.archive.writestr(name,payload)
        self.size+=cost
        self.entries.append(dict(part=self.paths[-1].name,path=name,bytes=len(payload),
                                 sha256=hashlib.sha256(payload).hexdigest()))

    def close(self):
        if self.archive is not None:
            self.archive.close()
            self.archive=None


def npz_bytes(**arrays):
    b=io.BytesIO()
    np.savez_compressed(b,**arrays)
    return b.getvalue()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--part-mib',type=int,default=100)
    p.add_argument('--include-full-maps',action='store_true',help='Also export float32 score maps for every model/target/lead; larger upload.')
    args=p.parse_args()
    if args.part_mib<10:
        p.error('--part-mib must be at least 10')
    root=Path(__file__).resolve().parent
    config=read_config(args.config)
    source=source_fingerprint(root)
    tasks=task_list(config)
    for task in tasks:
        if not validate_completion(task_directory(args.results,task),task,config,source):
            raise RuntimeError('Refusing a partial final export: '+str(task))
    folder=args.results/('REVIEW_EXPORT_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir()
    parts=Parts(folder,args.part_mib*1024**2)
    inventory=[]
    try:
        for task in tasks:
            directory=task_directory(args.results,task)
            rel=directory.relative_to(args.results).as_posix()
            for path in sorted(directory.rglob('*')):
                if not path.is_file():
                    continue
                name='results/'+path.relative_to(args.results).as_posix()
                exported=path.suffix in {'.csv','.json'}
                inventory.append(dict(path=name,bytes=path.stat().st_size,exported_original=exported))
                if exported:
                    payload=path.read_bytes()
                    if path.suffix=='.csv':
                        payload=gzip.compress(payload,compresslevel=1,mtime=0)
                        name+='.gz'
                    parts.add(name,payload)
            # Cellwise error/coverage heterogeneity for ALL models and leads,
            # without transferring the much larger redundant statistic cube.
            with np.load(directory/'spatial_scores.npz',allow_pickle=False) as f:
                scores=f['scores']
                rows=[]
                for mi,model in enumerate(f['models']):
                    for ti,target in enumerate(f['targets']):
                        for hi,horizon in enumerate(f['horizons']):
                            for si,metric in enumerate(f['metrics']):
                                values=scores[mi,ti,hi,si]
                                rows.append(dict(model=str(model),target=str(target),horizon=int(horizon),
                                    metric=str(metric),**array_summary(values)))
                parts.add('diagnostics/'+rel+'/spatial_distribution.json',json.dumps(rows,allow_nan=False).encode())
                if args.include_full_maps:
                    arrays={k:f[k] for k in ['models','targets','horizons','metrics','pixel_subset','temporal_subset']}
                    arrays['scores']=scores.astype(np.float32)
                    parts.add('diagnostics/'+rel+'/score_maps_float32.npz',npz_bytes(**arrays))
            # Fitted state arrays include a documented NaN GRU warm-up prefix.
            fitted={}
            with np.load(directory/'fitted/fitted_arrays.npz',allow_pickle=False) as f:
                for key in f.files:
                    fitted[key]=array_summary(f[key])
            parts.add('diagnostics/'+rel+'/fitted_array_summaries.json',json.dumps(fitted,allow_nan=False).encode())
            # All saved ensemble files are read and checked; moments across
            # members/leads/PCs, not a huge duplicate of latent trajectories.
            latent=[]
            for path in sorted((directory/'coefficient_ensembles').glob('origin_*.npz')):
                with np.load(path,allow_pickle=False) as f:
                    for model in f.files:
                        if model in {'origin_t','dates'}:
                            continue
                        x=np.asarray(f[model],float)
                        if not np.isfinite(x).all():
                            raise ValueError('Nonfinite saved ensemble: '+str(path)+' '+model)
                        latent.append(dict(file=path.name,model=model,shape=list(x.shape),
                            mean_by_lead_pc=x.mean(axis=0).tolist(),
                            variance_by_lead_pc=x.var(axis=0,ddof=1).tolist(),
                            minimum_by_pc=x.min(axis=(0,1)).tolist(),maximum_by_pc=x.max(axis=(0,1)).tolist()))
            parts.add('diagnostics/'+rel+'/coefficient_moments.json.gz',gzip.compress(json.dumps(latent).encode(),compresslevel=1,mtime=0))
            print(f'Exported {task["task_id"]+1}/{len(tasks)}',flush=True)
        # Aggregate tables only; per-origin tables above already contain all rows.
        for path in sorted((args.results/'SUMMARY').glob('*')):
            if path.suffix in {'.csv','.json','.md'} and not path.name.startswith('all_'):
                payload=path.read_bytes();name='SUMMARY/'+path.name
                if path.suffix=='.csv':
                    payload=gzip.compress(payload,compresslevel=1,mtime=0);name+='.gz'
                parts.add(name,payload)
        for path in sorted(root.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py','.sh','.json','.md','.txt'} and '.pytest_cache' not in path.parts:
                parts.add('code/'+path.relative_to(root).as_posix(),path.read_bytes())
        for name in ['LAUNCH.json','PREFLIGHT.json','FROZEN_CONFIG.json','TASKS.json']:
            path=args.results/name
            if path.exists():
                parts.add(name,path.read_bytes())
        parts.add('OUTPUT_INVENTORY.json.gz',gzip.compress(json.dumps(inventory).encode(),compresslevel=1,mtime=0))
        parts.add('SNAPSHOT.json',json.dumps(dict(completed_tasks=len(tasks),source_sha256=source,
            full_maps_included=args.include_full_maps,
            omitted='Raw latent ensembles, fitted/checkpoint binaries, full spatial sufficient statistics and PNGs remain on scratch. Every saved latent ensemble is checked; compact moments and fitted-state summaries included.')).encode())
    finally:
        parts.close()
    hashes=[]
    for path in parts.paths:
        if path.stat().st_size>args.part_mib*1024**2:
            raise RuntimeError('Archive unexpectedly exceeds requested size: '+str(path))
        hashes.append(dict(path=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write_json(folder/'EXPORT_MANIFEST.json',dict(parts=hashes,entries=parts.entries))
    print('Upload these independent ZIP files and EXPORT_MANIFEST.json:',folder,flush=True)


if __name__=='__main__':
    main()
