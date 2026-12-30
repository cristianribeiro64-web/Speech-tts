"""Pós-processamento de áudio, pausas hierárquicas, cache float32 e utilitários de referência."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import (
    CACHE_SENTENCAS_DIR,
    MAX_CACHE_SENTENCAS,
    MIN_DURACAO_REF_SEG,
    MODEL_NAME,
    PAUSAS_PROSODICAS_SEG,
)
from .models import SegmentoTexto


def pos_processar_segmento_wav(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    """Remove silêncio morto excessivo nas pontas e aplica micro-fade anti-clique."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    ativos = np.flatnonzero(np.abs(arr) >= 0.0025)
    if ativos.size > 0:
        margem = int(0.025 * sample_rate)  # Preserva 25 ms naturais nas extremidades
        inicio = max(0, int(ativos[0]) - margem)
        fim = min(arr.size, int(ativos[-1]) + 1 + margem)
        arr = arr[inicio:fim].copy()
    else:
        arr = arr.copy()

    fade_len = min(int(0.010 * sample_rate), arr.size // 4)  # 10 ms fade-in / fade-out
    if fade_len > 1:
        rampa = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
        arr[:fade_len] *= rampa
        arr[-fade_len:] *= rampa[::-1]
    return arr


def montar_audio_com_pausas(
    segmentos: list[SegmentoTexto],
    wavs_segmentos: list[np.ndarray],
    sample_rate: int,
) -> np.ndarray:
    """Concatena segmentos aplicando pausas hierárquicas entre orações/frases/parágrafos."""
    partes: list[np.ndarray] = []
    total = len(wavs_segmentos)
    for i, wav_bruto in enumerate(wavs_segmentos):
        wav_limpo = pos_processar_segmento_wav(wav_bruto, sample_rate)
        partes.append(wav_limpo)
        if i == total - 1:
            pausa_seg = PAUSAS_PROSODICAS_SEG["final"]
        else:
            pausa_seg = PAUSAS_PROSODICAS_SEG.get(segmentos[i].tipo_pausa, 0.38)
        partes.append(np.zeros(int(pausa_seg * sample_rate), dtype=np.float32))
    return np.concatenate(partes, axis=0) if partes else np.zeros(0, dtype=np.float32)


def chave_cache_segmento(voice_id: str, velocidade: float, texto_seg: str) -> str:
    """Gera chave SHA-256 determinística (v3 inclui sanitização anti-'ponto')."""
    payload = f"v3|{MODEL_NAME}|{voice_id}|spd={velocidade:.3f}|{texto_seg}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def carregar_segmento_cache(chave: str, cache_dir: Path | None = None) -> np.ndarray | None:
    """Carrega um segmento em cache float32 (24 kHz) se existir e for válido."""
    diretorio = cache_dir if cache_dir is not None else CACHE_SENTENCAS_DIR
    caminho = diretorio / f"{chave}.wav"
    if not caminho.is_file():
        return None
    try:
        data, sr = sf.read(str(caminho), dtype="float32")
        if sr != 24000 or data.size == 0:
            return None
        return np.asarray(data, dtype=np.float32).reshape(-1)
    except Exception:
        return None


def salvar_segmento_cache(
    chave: str,
    wav: np.ndarray,
    sample_rate: int,
    cache_dir: Path | None = None,
) -> None:
    """Salva segmento em WAV float32 lossless e poda entradas antigas além do limite."""
    diretorio = cache_dir if cache_dir is not None else CACHE_SENTENCAS_DIR
    try:
        diretorio.mkdir(parents=True, exist_ok=True)
        caminho = diretorio / f"{chave}.wav"
        sf.write(str(caminho), np.asarray(wav, dtype=np.float32), sample_rate, subtype="FLOAT")

        arquivos = sorted(
            diretorio.glob("*.wav"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for antigo in arquivos[MAX_CACHE_SENTENCAS:]:
            antigo.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[CACHE] Aviso ao gravar segmento em cache: {exc}")


def obter_duracao_audio(caminho: str | Path) -> float:
    """Obtém a duração do áudio em segundos via soundfile ou ffprobe."""
    caminho_str = str(caminho)
    try:
        return float(sf.info(caminho_str).duration)
    except Exception:
        pass

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        resultado = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                caminho_str,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if resultado.returncode == 0 and resultado.stdout.strip():
            return float(resultado.stdout.strip())

    raise ValueError(f"Não foi possível ler a duração do áudio: {caminho_str}")


def validar_duracao_referencia(caminho: str | Path) -> float:
    """Garante que o áudio de referência tenha duração mínima para clonagem."""
    try:
        duracao = obter_duracao_audio(caminho)
    except Exception as exc:
        raise ValueError(
            f"Não foi possível ler o áudio de referência ({Path(caminho).name}): {exc}"
        ) from exc

    if duracao < MIN_DURACAO_REF_SEG:
        raise ValueError(
            f"O áudio de referência tem apenas {duracao:.1f}s. "
            f"Envie um arquivo com pelo menos {MIN_DURACAO_REF_SEG:.0f}s "
            "(ideal: 6 a 15 segundos de fala limpa)."
        )
    return duracao


def calcular_voice_id(caminho: str | Path) -> str:
    """Gera um ID determinístico baseado no hash SHA-256 do arquivo de voz."""
    h = hashlib.sha256()
    with open(caminho, "rb") as arq:
        for bloco in iter(lambda: arq.read(1024 * 1024), b""):
            h.update(bloco)
    return f"cloned_{h.hexdigest()[:12]}"
