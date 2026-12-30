#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export COQUI_TOS_AGREED="${COQUI_TOS_AGREED:-1}"
export PYTHONPATH="$DIR/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -x "$DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$DIR/.venv/bin/python"
elif [[ -x "$DIR/tts-local-ptbr/venv_xtts/bin/python" ]]; then
  PYTHON_BIN="$DIR/tts-local-ptbr/venv_xtts/bin/python"
else
  echo "Ambiente virtual não encontrado. Execute './setup_env.sh' primeiro." >&2
  exit 1
fi

exec "$PYTHON_BIN" "$DIR/app.py" "$@"
