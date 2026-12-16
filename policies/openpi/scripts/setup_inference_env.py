"""Create a project interpreter reusing a compatible OpenPI dependency directory."""
import argparse
import json
from pathlib import Path
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dependencies', type=Path, required=True)
args = parser.parse_args()
if sys.version_info[:2] != (3, 11):
    parser.error('Use Python 3.11 to match the existing binary dependencies')
dependencies = args.dependencies.resolve()
if not (dependencies/'jax').is_dir() or not (dependencies/'flax').is_dir():
    parser.error('Expected the compatible OpenPI site-packages directory')
environment = ROOT/'.venv-infer'
if environment.exists():
    raise FileExistsError(f'Environment already exists: {environment}')
venv.EnvBuilder(with_pip=False).create(environment)
site = environment/'lib/python3.11/site-packages'
(site/'openpi_shared_dependencies.pth').write_text(
    f'import site; site.addsitedir({str(dependencies)!r})\n', encoding='utf-8')
report = dict(python=str(environment/'bin/python'), dependencies=str(dependencies),
              dependency_files_modified=False, source_python=sys.executable)
(ROOT/'reports/inference_environment.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
