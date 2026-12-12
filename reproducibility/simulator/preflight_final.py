#!/usr/bin/env python3
"""Run on a compute node. Validate every input and record content hashes once."""
import argparse
import hashlib
from pathlib import Path
from rwg_revision.runner import read_config, check_data, validate_device
from rwg_revision.common import runtime_versions, write_json, source_fingerprint
from rwg_stage1.io import REGION_FILE_MAP


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    config=read_config(args.config)
    validate_device('cuda',True)
    info=check_data(config,args.data_dir)
    names=[REGION_FILE_MAP[r] for r in config['regions']]
    names.append(config.get('covariate_file','covariates_monthly_merged.csv'))
    metadata_name=config.get('region_metadata_file','region_metadata.json')
    if (args.data_dir/metadata_name).exists():
        names.append(metadata_name)
    inputs=[]
    for name in names:
        path=args.data_dir/name
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024**2),b''):
                digest.update(block)
        inputs.append(dict(path=str(path.resolve()),bytes=path.stat().st_size,
                           mtime_ns=path.stat().st_mtime_ns,sha256=digest.hexdigest()))
    import torch
    write_json(args.output/'PREFLIGHT.json',dict(inputs=inputs,data=info,runtime=runtime_versions(),
        gpu=torch.cuda.get_device_name(0),source_sha256=source_fingerprint(Path(__file__).resolve().parent)))
    print('All configured input regions and CUDA checked. Starting the first full task.',flush=True)


if __name__=='__main__':
    main()
