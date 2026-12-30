#!/usr/bin/env python3
"""Ponto de entrada principal da aplicação TTS Local PT-BR."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tts_ptbr.config import inicializar_ambiente_runtime

inicializar_ambiente_runtime()

from tts_ptbr.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
