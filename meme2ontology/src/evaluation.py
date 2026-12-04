import json
import platform
from datetime import datetime, timezone
from uuid import uuid4
from importlib.metadata import version
from .models import ROOT, ONTOLOGY


def save_run(payload):
    folder = ROOT / 'outputs/runs'
    folder.mkdir(parents=True, exist_ok=True)
    record = {'at': datetime.now(timezone.utc).isoformat(), 'ontology_version': ONTOLOGY['version'],
              'python': platform.python_version(), 'packages': {m:version(m) for m in ['streamlit','networkx','pydantic','pillow','spacy','en-core-web-sm']}, **payload}
    path = folder / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid4().hex[:8] + '.json')
    path.write_text(json.dumps(record, indent=2))
    return path
