"""Configurações globais, diretórios e afinidade de CPU para o TTS Local PT-BR."""

from __future__ import annotations

import os
from pathlib import Path


def descobrir_cores_fisicos() -> list[int]:
    """Descobre a primeira CPU lógica de cada núcleo físico disponível."""
    if not hasattr(os, "sched_getaffinity"):
        return []
    try:
        permitidos = sorted(os.sched_getaffinity(0))
    except OSError:
        return []
    if not permitidos:
        return []

    vistos: set[tuple[str, str]] = set()
    fisicos: list[int] = []
    for cpu in permitidos:
        pkg_path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id")
        core_path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id")
        if pkg_path.is_file() and core_path.is_file():
            try:
                chave = (pkg_path.read_text().strip(), core_path.read_text().strip())
            except OSError:
                chave = ("0", str(cpu))
        else:
            chave = ("0", str(cpu))
        if chave not in vistos:
            vistos.add(chave)
            fisicos.append(cpu)
    return fisicos


def aplicar_afinidade_cpu(fisicos: list[int] | None = None) -> int | None:
    """Fixa o processo/thread atual nos núcleos físicos para evitar contenção SMT."""
    if os.environ.get("XTTS_DISABLE_AFFINITY") == "1":
        return None
    if not hasattr(os, "sched_setaffinity"):
        return None
    cores = fisicos if fisicos is not None else descobrir_cores_fisicos()
    try:
        permitidos = sorted(os.sched_getaffinity(0))
    except OSError:
        return None
    if len(cores) > 1 and len(cores) <= len(permitidos):
        try:
            os.sched_setaffinity(0, set(cores))
            return len(cores)
        except OSError:
            return None
    return None


CORES_FISICOS: list[int] = descobrir_cores_fisicos()
NUM_THREADS_PADRAO: int = (
    len(CORES_FISICOS) if len(CORES_FISICOS) > 1 else max(1, (os.cpu_count() or 4) // 2)
)


def inicializar_ambiente_runtime() -> None:
    """Define variáveis de ambiente antes de importar PyTorch ou Coqui TTS.

    Ao usar o modelo XTTS-v2, o usuário concorda com os termos da licença
    não-comercial CPML: https://tts-hub.github.io/cpml
    """
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    os.environ.setdefault("OMP_NUM_THREADS", str(NUM_THREADS_PADRAO))
    os.environ.setdefault("MKL_NUM_THREADS", str(NUM_THREADS_PADRAO))


ROOT_DIR = Path(__file__).resolve().parents[2]
VOZES_DIR = Path(os.environ.get("TTS_PTBR_VOICES_DIR", ROOT_DIR / "vozes_referencia"))
SAIDAS_DIR = Path(os.environ.get("TTS_PTBR_OUTPUT_DIR", ROOT_DIR / "saidas"))
CACHE_SENTENCAS_DIR = SAIDAS_DIR / ".cache_sentencas"

VOZES_DIR.mkdir(parents=True, exist_ok=True)
SAIDAS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_SENTENCAS_DIR.mkdir(parents=True, exist_ok=True)

EXTENSOES_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

MODO_UPLOAD = "Clonar Voz (Upload / Microfone)"
MODO_PASTA = "Voz da Pasta (vozes_referencia/)"
MODO_NATIVO = "Voz Nativa XTTS-v2 (Sem Áudio de Referência)"

VOZES_PTBR_PRIORITARIAS = [
    "Gilberto Mathias",
    "Ana Florence",
    "Camilla Holmström",
]

MIN_DURACAO_REF_SEG = 3.0
MAX_CHARS_SEGMENTO_PT = 200  # Limite interno do XTTS para 'pt' é 203 caracteres.
MAX_CACHE_SENTENCAS = 300
TAXA_INICIAL_TOK_S = 4.4
MIN_PROGRESS_INTERVAL_SEG = 0.20

PAUSAS_PROSODICAS_SEG = {
    "clause": 0.17,
    "sentence": 0.38,
    "paragraph": 0.70,
    "final": 0.25,
}

CONECTIVOS_CORTE_PT = [
    " impedindo que ",
    " permitindo que ",
    " antes que ",
    " a fim de ",
    " além de ",
    " portanto ",
    " contudo ",
    " porém ",
    " embora ",
    " quando ",
    " onde ",
    " para ",
    " mas ",
    " e ",
]

ETAPAS_PADRAO = [
    ("Preparação e segmentação prosódica", "Aguardando início"),
    ("Preparação / Clonagem de voz", "Aguardando início"),
    ("Síntese neural single-pass (GPT + HiFi-GAN 24 kHz)", "Aguardando início"),
    ("Montagem prosódica e gravação WAV", "Aguardando início"),
]
