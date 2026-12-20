from pathlib import Path
import json, hashlib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / '.models'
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
