#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="auto"

for arg in "$@"; do
  case "$arg" in
    --cpu) MODE="cpu" ;;
    --cuda) MODE="cuda" ;;
    -h|--help)
      echo "Uso: ./setup_env.sh [--cpu|--cuda]"
      echo "  Sem argumentos: detecta GPU NVIDIA automaticamente via nvidia-smi."
      exit 0
      ;;
    *)
      echo "Argumento desconhecido: $arg (use --cpu, --cuda ou --help)" >&2
      exit 1
      ;;
  esac
done

if [[ "$MODE" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    MODE="cuda"
  else
    MODE="cpu"
  fi
fi

if [[ "$MODE" == "cuda" ]]; then
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"
else
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
fi

VENV_DIR="$DIR/.venv"
echo "[setup] Modo selecionado: $MODE ($TORCH_INDEX_URL)"

if command -v uv >/dev/null 2>&1 || [[ -x "$HOME/.local/bin/uv" ]]; then
  UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"
  echo "[setup] Usando uv: $UV_BIN"
  "$UV_BIN" venv --python 3.12 "$VENV_DIR"
  "$UV_BIN" pip install --python "$VENV_DIR/bin/python" torch torchaudio torchcodec --index-url "$TORCH_INDEX_URL"
  "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -r "$DIR/requirements.txt"
  "$UV_BIN" pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps -e "$DIR"
else
  PYTHON_BIN="$(command -v python3.12 || command -v python3.11 || true)"
  if [[ -z "$PYTHON_BIN" ]]; then
    echo "[setup] Erro: instale 'uv' (recomendado) ou Python 3.11/3.12." >&2
    exit 1
  fi
  echo "[setup] Usando $PYTHON_BIN"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install torch torchaudio torchcodec --index-url "$TORCH_INDEX_URL"
  "$VENV_DIR/bin/pip" install -r "$DIR/requirements.txt"
  "$VENV_DIR/bin/pip" install --no-build-isolation --no-deps -e "$DIR"
fi

echo "[setup] Ambiente pronto em $VENV_DIR"
echo "[setup] Execute './run.sh' para iniciar a interface web."
