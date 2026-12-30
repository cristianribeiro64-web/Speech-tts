"""Modelos de dados e exceções compartilhados pelo pipeline de síntese."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import ETAPAS_PADRAO


class SynthesisCancelledError(RuntimeError):
    """Exceção levantada quando o usuário cancela a síntese em andamento."""


@dataclass
class SegmentoTexto:
    indice: int
    paragrafo: int
    texto: str
    tipo_pausa: str  # clause | sentence | paragraph
    fim_paragrafo: bool


@dataclass
class SentenceStatus:
    indice: int
    paragrafo: int
    texto: str
    tipo_pausa: str = "sentence"
    estado: str = "pending"  # pending | gpt | vocoder | cached | done
    duracao_audio: float = 0.0
    tempo_gasto: float = 0.0
    tokens: int = 0


@dataclass
class ProgressSnapshot:
    status: str = "idle"  # idle | running | done | cancelled | error
    porcentagem: float = 0.0
    etapa_atual: int = 0  # 0 idle, 1..4 active, 5 done
    titulo_etapa: str = "Aguardando solicitação"
    detalhe_subetapa: str = (
        "Clique em Gerar Áudio para acompanhar porcentagem, etapas, segmentos, cache e ETA em tempo real."
    )
    decorrido_seg: float = 0.0
    eta_seg: float | None = None
    etapas_info: list[dict[str, str]] = field(
        default_factory=lambda: [
            {"titulo": t, "estado": "pending", "detalhe": d}
            for t, d in ETAPAS_PADRAO
        ]
    )
    sentencas_status: list[SentenceStatus] = field(default_factory=list)


@dataclass
class SynthesisResult:
    caminho_saida: Path
    ultimo_resultado: Path
    duracao_audio: float
    samplerate: int
    tempo_execucao: float
    rtf: float
    origem_voz: str
    usou_cache: bool
    texto_final: str
    texto_normalizado_mudou: bool
    num_segmentos: int
    num_paragrafos: int
    segmentos_em_cache: int
    total_tokens: int
    previa_gerada: bool
