"""Record the standalone image environment and detect /share runtime dependencies."""
import importlib.metadata as md
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
prefix=Path(sys.prefix)
site=prefix/'lib/python3.11/site-packages'
report={'python':sys.version,'executable':sys.executable,'prefix':str(prefix),
        'environment_kind':'conda' if (prefix/'conda-meta/history').exists() else 'venv',
        'base_prefix':sys.base_prefix,'sys_path':sys.path,'share_dependencies':[],
        'versions':{},'editable_sources':{},'legacy_environment_references':[]}
for name in ['openpi','openpi-client','torch','torchvision','jax','jaxlib','jax-cuda12-plugin',
             'jax-cuda12-pjrt','flax','optax','orbax-checkpoint','transformers','lerobot','numpy','pip']:
    report['versions'][name]=md.version(name)
    dist=md.distribution(name)
    direct=dist.read_text('direct_url.json')
    if direct:
        entry=json.loads(direct)
        if entry.get('dir_info',{}).get('editable'):
            report['editable_sources'][name]=entry.get('url')
            if '/share/' in entry.get('url',''): report['share_dependencies'].append(name)
for p in site.glob('*.pth'):
    text=p.read_text(errors='replace')
    if '/share/' in text: report['share_dependencies'].append(str(p))
    if '/root/openpi-venv' in text and str(prefix)!='/root/openpi-venv': report['legacy_environment_references'].append(str(p))
for p in [prefix,Path(sys.base_prefix),ROOT]:
    if str(p.resolve()).startswith('/share/'): report['share_dependencies'].append(str(p))
for path in sys.path:
    if path.startswith('/share/'): report['share_dependencies'].append(path)
    if path.startswith('/root/openpi-venv') and str(prefix)!='/root/openpi-venv': report['legacy_environment_references'].append(path)
import openpi.models.pi0_config as config
report['model_source']=config.__file__
report['training_modules']={}
report['training_import_errors']={}
for name in ['openpi.training.data_loader','openpi.training.config','openpi.training.checkpoints','train']:
    try: report['training_modules'][name]=importlib.import_module(name).__file__
    except Exception as error: report['training_import_errors'][name]=repr(error)
check=subprocess.run([sys.executable,'-m','pip','check'],text=True,capture_output=True)
report['pip_check']={'returncode':check.returncode,'output':check.stdout+check.stderr}
report['status']='passed' if not report['share_dependencies'] and not report['legacy_environment_references'] and not report['training_import_errors'] and check.returncode==0 else 'failed'
out=ROOT/'reports/image_environment.json';out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(report,indent=2))
freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
(ROOT/'reports/image-requirements.freeze.txt').write_text(freeze)
print(json.dumps(report,indent=2))
if report['status']!='passed': raise SystemExit(1)
