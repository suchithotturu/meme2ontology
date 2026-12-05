"""Save reproducible local run artifacts for Meme2Ontology v1.0."""
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from uuid import uuid4
from .models import ROOT
from .ontology_loader import load_ontology


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def save_run(payload: dict):
    folder = ROOT / "outputs/runs"
    folder.mkdir(parents=True, exist_ok=True)
    ontology = load_ontology()
    record = {
        "at": datetime.now(timezone.utc).isoformat(),
        "ontology_version": ontology.version,
        "python": platform.python_version(),
        "packages": {m: _pkg_version(m) for m in ["streamlit", "pydantic", "pillow", "trafilatura", "googlenewsdecoder"]},
        **payload,
    }
    path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8] + ".json")
    path.write_text(json.dumps(record, indent=2, default=str))
    return path
