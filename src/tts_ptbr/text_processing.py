"""Pré-processamento linguístico PT-BR, segmentação prosódica e sanitização anti-'ponto'."""

from __future__ import annotations

import math
import re
import textwrap
from typing import Any, Callable

from num2words import num2words

from .config import CONECTIVOS_CORTE_PT, MAX_CHARS_SEGMENTO_PT
from .models import SegmentoTexto

ABREVIACOES_PT = [
    "art.",
    "inc.",
    "n.º",
    "nº",
    "dr.",
    "dra.",
    "sr.",
    "sra.",
    "prof.",
    "pág.",
    "ex.",
]

MAPA_ABREVIACOES_PT: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"(?<!\w){padrao}", re.IGNORECASE), subst)
    for padrao, subst in [
        (r"arts\.", "artigos"),
        (r"art\.", "artigo"),
        (r"incs\.", "incisos"),
        (r"inc\.", "inciso"),
        (r"p[áa]gs\.", "páginas"),
        (r"p[áa]g\.", "página"),
        (r"profas\.", "professoras"),
        (r"profa\.", "professora"),
        (r"profs\.", "professores"),
        (r"prof\.", "professor"),
        (r"n\.?\s*[º°]", "número"),
        (r"n[úu]m\.", "número"),
        (r"ex\.", "exemplo"),
        (r"obs\.", "observação"),
        (r"etc\.", "etcétera"),
        (r"dra\.", "doutora"),
        (r"dr\.", "doutor"),
        (r"sra\.", "senhora"),
        (r"sr\.", "senhor"),
        (r"cel\.", "coronel"),
        (r"ten\.", "tenente"),
        (r"cap\.", "capitão"),
        (r"sgt\.", "sargento"),
        (r"maj\.", "major"),
        (r"gen\.", "general"),
        (r"gov\.", "governador"),
        (r"dep\.", "deputado"),
        (r"min\.", "ministro"),
    ]
]


def formatar_tempo(segundos: float | None) -> str:
    """Formata segundos em string amigável (ex.: 12s, 1m 05s)."""
    if segundos is None or math.isnan(segundos) or math.isinf(segundos):
        return "--"
    total = max(0, int(round(segundos)))
    if total < 60:
        return f"{total}s"
    minutos, seg = divmod(total, 60)
    return f"{minutos}m {seg:02d}s"


def truncar_texto(texto: str, limite: int = 84) -> str:
    """Encurta texto mantendo palavras em uma única linha."""
    limpo = " ".join((texto or "").split())
    if len(limpo) <= limite:
        return limpo
    return limpo[: limite - 1].rstrip() + "…"


def normalizar_moeda_brl(texto: str) -> str:
    """Converte valores em reais (R$ 1.500,50) para extenso antes do cleaner do XTTS."""

    def _substituir_brl(match: re.Match[str]) -> str:
        raw = match.group(1)
        try:
            limpo = raw.replace(".", "").replace(",", ".")
            valor = float(limpo)
            extenso = num2words(valor, to="currency", lang="pt_BR")
            if valor.is_integer():
                extenso = re.sub(r"\s+(?:e|,)\s+zero\s+centavos?$", "", extenso)
            return extenso
        except Exception:
            return match.group(0)

    return re.sub(r"R\$\s*(\d+(?:\.\d{3})*(?:,\d+)?)", _substituir_brl, texto)


def normalizar_numeros_ptbr(texto: str) -> str:
    """Converte inteiros e decimais para escrita por extenso em PT-BR."""

    def _substituir(match: re.Match[str]) -> str:
        raw = match.group(0)
        try:
            if "," in raw:
                valor = float(raw.replace(",", "."))
                return num2words(valor, lang="pt_BR")
            if "." in raw:
                partes = raw.split(".")
                if len(partes) == 2 and len(partes[1]) == 3:
                    return num2words(int(raw.replace(".", "")), lang="pt_BR")
                return num2words(float(raw), lang="pt_BR")
            return num2words(int(raw), lang="pt_BR")
        except Exception:
            return raw

    return re.sub(r"\b\d+(?:[.,]\d+)?\b", _substituir, texto)


def expandir_abreviacoes_ptbr(texto: str) -> str:
    """Expande abreviações PT-BR, remove pontos de iniciais e normaliza reticências."""
    t = texto
    for regex, subst in MAPA_ABREVIACOES_PT:
        t = regex.sub(subst, t)

    # Remove pontos em iniciais/siglas maiúsculas seguidas de outra maiúscula ("P.M." -> "P M.", "W. Rocha" -> "W Rocha").
    t = re.sub(r"\b([A-ZÁÉÍÓÚÂÊÔÃÕÇ])\.(?=\s*[A-ZÁÉÍÓÚÂÊÔÃÕÇ])", r"\1 ", t)

    # Reticências seguidas de minúscula: pausa interna suave; demais casos: fim de frase.
    t = re.sub(r"(?:\.{2,}|…)\s*(?=[a-záéíóúâêôãõç])", ", ", t)
    t = re.sub(r"(?:\.{2,}|…)", ".", t)
    return t


def sanitizar_segmento_xtts_ptbr(texto_seg: str) -> str:
    """Remove '.' literal para impedir o bug do XTTS-v2 em PT-BR ler 'ponto' em voz alta."""
    t = (texto_seg or "").strip()
    if not t:
        return ""

    # 1. Protege eventuais pontos numéricos residuais (quando converter_numeros=False).
    t = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", t)
    t = re.sub(r"(?<=\d)\.(?=\d)", ",", t)

    # 2. Remove pontos/vírgulas antes de '?' ou '!' ("Será...?" -> "Será?").
    t = re.sub(r"[.,;:…]+([?!]+)", r"\1", t)

    # 3. Remove pontuação terminal não-expressiva no fim (preserva '?' e '!').
    t = re.sub(r"[.,;:—–\-…\s]+$", "", t)

    # 4. Qualquer '.', ';', ':' ou '…' residual no meio vira vírgula (evita vocalizar 'ponto').
    t = re.sub(r"[.;:…]+", ",", t)

    # 5. Limpa vírgulas/espaços duplicados e eventuais resíduos nas extremidades.
    t = re.sub(r"\s*,\s*", ", ", t)
    t = re.sub(r"(?:,\s*){2,}", ", ", t)
    t = re.sub(r"^[,\s]+|[.,;:\s]+$", "", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def limpar_texto_longo_ptbr(texto: str, converter_numeros: bool) -> str:
    """Limpa artefatos comuns de textos longos copiados de PDF/editor em PT-BR."""
    t = (texto or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    # Corrige colagem típica de título/parágrafo (ex.: "Crime OrganizadoA sofisticação").
    t = re.sub(
        r"([a-záéíóúâêôãõç]{3,})([A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]|(?:A|O|As|Os|Um|Uma|Em|No|Na|De|Do|Da|Ao|À|É)\s)",
        r"\1.\n\n\2",
        t,
    )
    # Corrige ponto final grudado na próxima frase ("democrática.Sob").
    t = re.sub(r"([.!?])([A-ZÁÉÍÓÚÂÊÔÃÕÇ])", r"\1 \2", t)

    # Normaliza travessões explicativos (" —, " e " — ") em pausas limpas de vírgula.
    t = re.sub(r"\s*[—–]\s*,\s*", ", ", t)
    t = re.sub(r"\s+[—–]\s+", ", ", t)

    # Expande abreviações PT-BR, iniciais com ponto e reticências antes da segmentação.
    t = expandir_abreviacoes_ptbr(t)

    # Remove espaços horizontais duplicados preservando quebras de parágrafo.
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)

    if converter_numeros:
        t = normalizar_moeda_brl(t)
        t = normalizar_numeros_ptbr(t)

    return t.strip()


def _escolher_ponto_corte(sentenca: str, max_chars: int) -> tuple[str, str]:
    """Escolhe o corte sintaticamente mais natural próximo ao meio da sentença."""
    n = len(sentenca)
    meio = n / 2.0
    min_idx = max(35, int(n * 0.30))
    max_idx = min(n - 35, int(n * 0.75))

    def _melhor(candidatos: list[int]) -> int | None:
        validos = [i for i in candidatos if min_idx <= i <= max_idx]
        if not validos:
            return None
        return min(validos, key=lambda i: abs(i - meio))

    # Prioridade 1: após ';' ou ':' seguido de espaço.
    cand_ponto_virg = [m.end() - 1 for m in re.finditer(r"[;:]\s+", sentenca)]
    idx = _melhor(cand_ponto_virg)
    if idx is not None:
        return sentenca[:idx].strip(), sentenca[idx:].strip()

    # Prioridade 2: após ',' seguido de espaço (evitando cortes desequilibrados).
    cand_virg = [m.end() - 1 for m in re.finditer(r",\s+", sentenca)]
    idx = _melhor(cand_virg)
    if idx is not None:
        return sentenca[:idx].strip(), sentenca[idx:].strip()

    # Prioridade 3: antes de conectivos sintáticos naturais em PT-BR (janela 35%–75%).
    min_con = max(35, int(n * 0.35))
    cand_con: list[int] = []
    sent_low = sentenca.lower()
    for con in CONECTIVOS_CORTE_PT:
        start = 0
        while True:
            pos = sent_low.find(con, start)
            if pos == -1:
                break
            if min_con <= pos <= max_idx:
                cand_con.append(pos)
            start = pos + 1
    if cand_con:
        idx = min(cand_con, key=lambda i: abs(i - meio))
        esq = sentenca[:idx].rstrip()
        dir_ = sentenca[idx:].lstrip()
        return esq, dir_

    # Fallback: espaço mais próximo do meio respeitando limite.
    limite_busca = min(max_chars, n - 1)
    espacos = [i for i, ch in enumerate(sentenca) if ch == " " and 1 <= i <= limite_busca]
    if espacos:
        idx = min(espacos, key=lambda i: abs(i - meio))
        return sentenca[:idx].strip(), sentenca[idx:].strip()

    envoltas = textwrap.wrap(
        sentenca,
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if len(envoltas) >= 2:
        return envoltas[0].strip(), " ".join(envoltas[1:]).strip()
    return sentenca[:max_chars].strip(), sentenca[max_chars:].strip()


def subdividir_sentenca_longa_ptbr(
    sentenca: str,
    max_chars: int = MAX_CHARS_SEGMENTO_PT,
) -> list[str]:
    """Subdivide recursivamente sentenças longas para ficarem <= max_chars (limite XTTS PT = 203)."""
    limpa = " ".join((sentenca or "").split()).strip()
    if not limpa:
        return []
    if len(limpa) <= max_chars:
        return [limpa]

    esq, dir_ = _escolher_ponto_corte(limpa, max_chars=max_chars)
    if not esq or not dir_:
        return [limpa]
    return subdividir_sentenca_longa_ptbr(esq, max_chars=max_chars) + subdividir_sentenca_longa_ptbr(
        dir_, max_chars=max_chars
    )


def _proteger_abreviacoes(texto: str) -> tuple[str, dict[str, str]]:
    """Protege abreviações PT-BR antes do segmentador para evitar quebras indevidas."""
    ocorrencias: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        idx = len(ocorrencias)
        ocorrencias.append(match.group(0))
        return f"\u0000AB{idx}\u0000"

    padrao_unido = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(a) for a in ABREVIACOES_PT) + r")",
        re.IGNORECASE,
    )
    protegido = padrao_unido.sub(_sub, texto)
    mapa = {f"\u0000AB{idx}\u0000": orig for idx, orig in enumerate(ocorrencias)}
    return protegido, mapa


def _restaurar_abreviacoes(texto: str, mapa: dict[str, str]) -> str:
    resultado = texto
    for tk, orig in mapa.items():
        resultado = resultado.replace(tk, orig)
    return resultado


def _segmentar_sentencas_basico(texto: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", texto) if s.strip()]


def preparar_segmentos_ptbr(
    splitter_or_tts: Any,
    texto_limpo: str,
    dividir_sentencas: bool,
    max_chars: int = MAX_CHARS_SEGMENTO_PT,
) -> list[SegmentoTexto]:
    """Divide texto em parágrafos, sentenças e orações seguras (<= max_chars).

    `splitter_or_tts` pode ser uma instância de `TTS` (com `.synthesizer.split_into_sentences`),
    um callable `fn(texto) -> list[str]` ou `None` (usa segmentação regex simples).
    """
    if not texto_limpo.strip():
        return []

    if callable(splitter_or_tts):
        split_fn: Callable[[str], list[str]] = splitter_or_tts
    elif splitter_or_tts is not None and hasattr(splitter_or_tts, "synthesizer"):
        split_fn = lambda txt: splitter_or_tts.synthesizer.split_into_sentences(txt, "pt")
    else:
        split_fn = _segmentar_sentencas_basico

    blocos_brutos = re.split(r"\n\s*\n+", texto_limpo.strip())
    paragrafos: list[str] = []
    for bloco in blocos_brutos:
        # Trata também títulos isolados em linha única sem ponto final seguidos de '\n'.
        linhas = [ln.strip() for ln in bloco.split("\n") if ln.strip()]
        if not linhas:
            continue
        buffer = linhas[0]
        for ln in linhas[1:]:
            if buffer and buffer[-1] not in ".!?:;" and len(buffer) < 100:
                paragrafos.append(buffer + ".")
                buffer = ln
            else:
                buffer = f"{buffer} {ln}"
        if buffer:
            paragrafos.append(buffer)

    segmentos: list[SegmentoTexto] = []
    idx_global = 1

    for p_idx, paragrafo in enumerate(paragrafos, start=1):
        if dividir_sentencas:
            protegido, mapa_abrev = _proteger_abreviacoes(paragrafo)
            sentencas_raw = split_fn(protegido)
            sentencas = [
                _restaurar_abreviacoes(s.strip(), mapa_abrev)
                for s in sentencas_raw
                if s.strip()
            ]
        else:
            sentencas = [paragrafo.strip()]

        if not sentencas:
            continue

        for s_idx, sent in enumerate(sentencas):
            eh_ultima_sent_paragrafo = s_idx == len(sentencas) - 1
            subpartes = subdividir_sentenca_longa_ptbr(sent, max_chars=max_chars)
            for c_idx, sub in enumerate(subpartes):
                eh_ultima_subparte = c_idx == len(subpartes) - 1
                if not eh_ultima_subparte:
                    tipo_pausa = "clause"
                    fim_paragrafo = False
                elif eh_ultima_sent_paragrafo:
                    tipo_pausa = "paragraph"
                    fim_paragrafo = True
                else:
                    tipo_pausa = "sentence"
                    fim_paragrafo = False

                sub_limpa = sanitizar_segmento_xtts_ptbr(sub)
                if not sub_limpa:
                    continue

                segmentos.append(
                    SegmentoTexto(
                        indice=idx_global,
                        paragrafo=p_idx,
                        texto=sub_limpa,
                        tipo_pausa=tipo_pausa,
                        fim_paragrafo=fim_paragrafo,
                    )
                )
                idx_global += 1

    return segmentos
