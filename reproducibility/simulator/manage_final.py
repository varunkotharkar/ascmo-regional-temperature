#!/usr/bin/env python3
"""Submit, inspect, or retry the frozen Amarel suite; no fitting on login nodes."""
from __future__ import annotations
import argparse
import getpass
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from rwg_revision.runner import read_config, task_list
from rwg_revision.common import source_fingerprint, write_json

ROOT = Path(__file__).resolve().parent


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')


def task_directory(out, task):
    return out/task['experiment']/task['region']/f"fold_{task['fold_index']:02d}"


def validate_completion(folder, task, config, source):
    marker = folder/'COMPLETED.json'
    if not marker.exists():
        return False
    complete=json.loads(marker.read_text())
    manifest=json.loads((folder/'run_manifest.json').read_text())
    if (complete.get('status')!='complete' or complete.get('task')!=task
        or manifest.get('config')!=config or manifest.get('task')!=task
        or complete.get('source_sha256')!=source or manifest.get('source_sha256')!=source
        or manifest.get('fingerprint')!=complete.get('fingerprint')):
        raise ValueError(f'Completion/provenance mismatch: {folder}')
    for name in ['scores_by_origin.csv','temporal_scores_by_origin.csv','spatial_scores.npz',
                 'fitted/fitted_model.json','verification_metadata.json','hybrid_tau.json']:
        if not (folder/name).is_file():
            raise ValueError(f'Completed task is missing {folder/name}')
    return True


def submit_job(state, mode, array=None, dependency=None):
    out=Path(state['output'])
    args=['sbatch','--parsable', '--partition='+state['partition'], '--gres=gpu:1',
          '--nodes=1','--ntasks=1','--cpus-per-task='+str(state['cpus']),
          '--mem='+state['memory'],'--time='+state['time'], '--job-name=ascmo_final_'+mode,
          '--output='+str(out/'logs'/('%x_%A_%a.out')), '--error='+str(out/'logs'/('%x_%A_%a.err'))]
    if array:
        args += ['--array='+array]
    if dependency:
        args += ['--dependency=afterok:'+dependency, '--kill-on-invalid-dep=yes']
    args += [str(ROOT/'slurm_final_worker.sh'), mode, state['config'],state['data'],
             state['output'],state['python'],str(ROOT)]
    job=subprocess.check_output(args,text=True).strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unrecognized sbatch job ID: '+job)
    state.setdefault('jobs',[]).append(dict(id=job,mode=mode,array=array))
    write_json(out/'LAUNCH.json',state)
    print(f'Submitted {mode}: {job}',flush=True)
    return job


def active_jobs(state):
    ids={j['id'] for j in state.get('jobs',[])}
    if not ids:
        return ''
    # Query the user's live queue so purged completed job IDs cannot make
    # squeue reject an otherwise legitimate status/retry check.
    rows=subprocess.check_output(['squeue','-h','-r','-u',getpass.getuser(),
                                  '-o','%i|%T|%M|%R'],text=True)
    return '\n'.join(line for line in rows.splitlines()
                     if line.partition('|')[0].strip().split('_',1)[0] in ids)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['submit','status','retry'])
    p.add_argument('--output',type=Path)
    p.add_argument('--data',type=Path,default=Path('/cache/home/vsk34/GridSimulation/five_regions'))
    p.add_argument('--python',default='/home/vsk34/venvs/ascmo_revision_py312/bin/python')
    p.add_argument('--config',type=Path,default=ROOT/'configs/final_amarel.json')
    p.add_argument('--parallel',type=int,default=24)
    p.add_argument('--partition',default='gpu-redhat')
    p.add_argument('--memory',default='48G')
    p.add_argument('--cpus',type=int,default=4)
    p.add_argument('--time',default='12:00:00')
    args=p.parse_args()
    if args.command=='submit':
        if args.parallel<1 or args.cpus<1:
            p.error('--parallel and --cpus must be positive')
        if not shutil.which('sbatch'):
            p.error('sbatch is unavailable; run this command in an Amarel terminal')
        if not Path(args.python).is_file():
            p.error('Python environment missing: '+args.python)
        config=read_config(args.config)
        from rwg_stage1.io import REGION_FILE_MAP
        required=[args.data/REGION_FILE_MAP[r] for r in config['regions']]
        if any(s.get('cov_mode','both')!='none' for s in config['experiments']):
            required.append(args.data/config.get('covariate_file','covariates_monthly_merged.csv'))
        for path in required:
            if not path.is_file():
                p.error('Missing input: '+str(path))
        out=(args.output or Path('/scratch/vsk34')/('ascmo_final_'+stamp())).resolve()
        if out.exists():
            p.error('Output already exists; use a new directory or the retry command: '+str(out))
        out.mkdir(parents=True)
        (out/'logs').mkdir()
        state=dict(output=str(out),data=str(args.data.resolve()),config=str(args.config.resolve()),
                   # Resolving a venv executable symlink would bypass that
                   # environment and run the system Python on compute nodes.
                   python=str(Path(args.python).absolute()),package=str(ROOT),parallel=args.parallel,
                   partition=args.partition,memory=args.memory,cpus=args.cpus,time=args.time,
                   source_sha256=source_fingerprint(ROOT),created_utc=stamp(),jobs=[])
        write_json(out/'LAUNCH.json',state)
        (ROOT/'LAST_RUN.txt').write_text(str(out)+'\n')
        shutil.copy2(args.config,out/'FROZEN_CONFIG.json')
        write_json(out/'TASKS.json',task_list(config))
        # One complete representative task must pass on the GPU compute node
        # before remaining jobs become eligible. A failed dependency is canceled.
        preflight=submit_job(state,'preflight')
        n=len(task_list(config))
        last=submit_job(state,'array',f'1-{n-1}%{args.parallel}',preflight) if n>1 else preflight
        submit_job(state,'finish',dependency=last)
    else:
        out=args.output
        if out is None:
            if not (ROOT/'LAST_RUN.txt').exists():
                p.error('Pass --output /scratch/vsk34/ascmo_final_...')
            out=Path((ROOT/'LAST_RUN.txt').read_text().strip())
        state=json.loads((out/'LAUNCH.json').read_text())
        if source_fingerprint(ROOT)!=state['source_sha256']:
            p.error('Package source/configs changed after launch. Restore the frozen package before status/retry.')
        config=read_config(out/'FROZEN_CONFIG.json')
        missing=[t for t in task_list(config) if not validate_completion(task_directory(out,t),t,config,state['source_sha256'])]
        print(f'Validated complete: {len(task_list(config))-len(missing)}/{len(task_list(config))}')
        running=active_jobs(state)
        if args.command=='status':
            print(running or 'No pipeline jobs remain in the queue.')
            if missing:
                print('Missing task IDs:', ','.join(str(t['task_id']) for t in missing))
        else:
            if running:
                p.error('Pipeline jobs are still queued/running; retry requires them to finish.\n'+running)
            if missing:
                backup=out/('PRESERVED_BEFORE_RETRY_'+stamp())
                for task in missing:
                    folder=task_directory(out,task)
                    if folder.exists():
                        destination=backup/folder.relative_to(out)
                        destination.parent.mkdir(parents=True,exist_ok=True)
                        shutil.move(str(folder),str(destination))
                ids=','.join(str(t['task_id']) for t in missing)
                last=submit_job(state,'array',ids+'%'+str(state['parallel']))
                submit_job(state,'finish',dependency=last)
            else:
                submit_job(state,'finish')
    print('Results:',state['output'])
    print('Status: bash status_final.sh')
    print('Submission does not require this terminal to remain open.')


if __name__=='__main__':
    main()
