"""Prepare and verify an inference model under project/models on the Linux server."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def inside(path, root):
    resolved=path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'Path is outside project: {resolved}')
    return resolved


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    args=parser.parse_args()
    project=args.project.resolve()
    models=inside(project/'models',project)
    source=inside(project/'vla/checkpoints/pi05_piper_lora_30k/piper_20261202_lora_30k_run_20261207/29999',project)
    destination=inside(models/'pi05_piper_lora_30k/piper_20261202_lora_30k_run_20261207/29999',project)
    if not (source/'params/_METADATA').is_file() or not (source/'assets/piper/norm_stats.json').is_file():
        raise FileNotFoundError('Training checkpoint is incomplete')
    if destination.exists():
        raise FileExistsError(destination)
    staging=destination.with_name('29999.staging')
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True)
    for name in ('params','assets'):
        shutil.copytree(source/name,staging/name)
    if (source/'_CHECKPOINT_METADATA').is_file():
        shutil.copy2(source/'_CHECKPOINT_METADATA',staging/'_CHECKPOINT_METADATA')
    files=[]
    for copied in sorted(staging.rglob('*')):
        if not copied.is_file():continue
        relative=copied.relative_to(staging)
        sha=digest(copied)
        if sha!=digest(source/relative):raise ValueError(f'Copy checksum mismatch: {relative}')
        files.append(dict(path=relative.as_posix(),bytes=copied.stat().st_size,sha256=sha))
    staging.rename(destination)
    legacy=inside(project/'vla/pretrained',project)
    target=inside(models/'pretrained',project)
    if legacy.exists():
        if target.exists():raise FileExistsError(target)
        legacy.rename(target)
    report=dict(status='passed',config='pi05_piper_lora_30k',num_train_steps=30000,
                checkpoint=str(destination),source_training_checkpoint=str(source),
                optimizer_state_copied=False,training_checkpoint_preserved=True,
                checkpoint_bytes=sum(item['bytes'] for item in files),files=files,
                pretrained=str(target))
    (models/'catalog.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2),flush=True)


if __name__=='__main__':main()
