from pathlib import Path
import json, hashlib, os
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
_model_override = os.environ.get('MOLASTRIA_MODEL_DIR')
# Hub snapshots store model files at the root. GitHub uses .models/.
_default_models = ROOT if (ROOT/'artifacts/model.json').is_file() else ROOT/'.models'
MODEL_DIR = Path(_model_override).expanduser().resolve() if _model_override else _default_models
ART = MODEL_DIR / 'artifacts'
PRE = MODEL_DIR / 'pretrained'
CACHE = ROOT / 'cache'
RESULTS = ROOT / 'results'
VENDOR=ROOT/'vendor'
SEED = 20261220
FOLDS = 5
def sha256(file):
    with Path(file).open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()
def dump(file, obj):
    Path(file).parent.mkdir(exist_ok=True, parents=True)
    Path(file).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + '\n',encoding='utf-8')
def load(file):
    return json.loads(Path(file).read_text(encoding='utf-8'))
