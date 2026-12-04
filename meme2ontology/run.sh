#!/bin/sh
set -eu
APP_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON="$APP_DIR/../.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "Create the virtual environment in the workspace, then install meme2ontology/requirements.txt. See README.md."
  exit 1
fi
cd "$APP_DIR"
exec "$PYTHON" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --server.runOnSave true --browser.gatherUsageStats false
