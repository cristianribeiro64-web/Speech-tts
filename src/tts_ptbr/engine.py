"""Motor de síntese Coqui XTTS-v2 com GPT single-pass, cache e prévia por parágrafo."""

from __future__ import annotations

import copy
import math
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

from .config import (
    CORES_FISICOS,
    ETAPAS_PADRAO,
    EXTENSOES_AUDIO,
    MAX_CHARS_SEGMENTO_PT,
    MIN_PROGRESS_INTERVAL_SEG,
    MODEL_NAME,
    MODO_PASTA,
    MODO_UPLOAD,
    NUM_THREADS_PADRAO,
    SAIDAS_DIR,
    TAXA_INICIAL_TOK_S,
    VOZES_DIR,
    VOZES_PTBR_PRIORITARIAS,
    aplicar_afinidade_cpu,
    inicializar_ambiente_runtime,
)

# Deve rodar antes de importar torch e TTS para respeitar CPML e threads físicas.
inicializar_ambiente_runtime()

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from TTS.api import TTS

from .audio_post import (
    calcular_voice_id,
    carregar_segmento_cache,
    chave_cache_segmento,
    montar_audio_com_pausas,
    salvar_segmento_cache,
    validar_duracao_referencia,
)
from .models import (
    ProgressSnapshot,
    SentenceStatus,
    SynthesisCancelledError,
    SynthesisResult,
)
from .text_processing import (
    formatar_tempo,
    limpar_texto_longo_ptbr,
    preparar_segmentos_ptbr,
    sanitizar_segmento_xtts_ptbr,
    truncar_texto,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_TTS_INSTANCE: TTS | None = None
_CLONED_LATENTS_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_SYNTH_LOCK = threading.Lock()
_CANCEL_EVENT = threading.Event()


def configurar_threads_cpu() -> tuple[int | None, bool, int | None]:
    """Configura afinidade em cores físicos, threads e flush_denormal em CPU."""
    if DEVICE != "cpu":
        return None, False, None

    pinned_cores = aplicar_afinidade_cpu(CORES_FISICOS)
    env_threads = os.environ.get("OMP_NUM_THREADS")
    if env_threads and env_threads.isdigit() and int(env_threads) > 0:
        num_threads = int(env_threads)
    else:
        num_threads = NUM_THREADS_PADRAO
    torch.set_num_threads(num_threads)
    try:
        flush_ok = bool(torch.set_flush_denormal(True))
    except Exception:
        flush_ok = False
    return num_threads, flush_ok, pinned_cores


def get_tts() -> TTS:
    """Carrega e mantém em memória uma única instância do modelo XTTS-v2."""
    global _TTS_INSTANCE
    if _TTS_INSTANCE is None:
        num_threads, flush_ok, pinned_cores = configurar_threads_cpu()
        extra = ""
        if DEVICE == "cpu":
            extra = (
                f" ({num_threads} threads"
                + (f", afinidade {pinned_cores} cores físicos" if pinned_cores else "")
                + f", flush_denormal={flush_ok})"
            )
        print(f"[XTTS-v2] Carregando modelo '{MODEL_NAME}' em dispositivo: {DEVICE.upper()}{extra}")
        print(
            "[XTTS-v2] Aviso de licença: uso não-comercial sujeito à CPML "
            "(https://tts-hub.github.io/cpml)."
        )
        inicio = time.perf_counter()
        _TTS_INSTANCE = TTS(MODEL_NAME).to(DEVICE)
        decorrido = time.perf_counter() - inicio
        print(f"[XTTS-v2] Modelo carregado em {decorrido:.1f}s.")
    return _TTS_INSTANCE


def listar_vozes_locais() -> list[str]:
    """Lista arquivos de áudio disponíveis em vozes_referencia/."""
    if not VOZES_DIR.exists():
        return []
    return sorted(
        p.name
        for p in VOZES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES_AUDIO
    )


def listar_vozes_nativas(tts: TTS | None = None) -> list[str]:
    """Retorna as vozes embutidas do XTTS-v2, priorizando vozes boas para PT-BR."""
    modelo = tts or get_tts()
    speakers = list(getattr(modelo, "speakers", None) or [])
    prioritarias = [v for v in VOZES_PTBR_PRIORITARIAS if v in speakers]
    restantes = [v for v in speakers if v not in prioritarias]
    return prioritarias + restantes


def estimar_eta_global(
    tokens_estimados: list[int],
    idx_atual: int,
    tokens_gerados_atual: int,
    taxa_tok_s: float,
    em_vocoder: bool = False,
) -> float:
    """Estima o tempo restante (s) considerando single-pass GPT e HiFi-GAN."""
    taxa = max(1.0, taxa_tok_s)
    restante_atual = 0 if em_vocoder else max(4, tokens_estimados[idx_atual] - tokens_gerados_atual)
    restante_futuras = sum(tokens_estimados[idx_atual + 1 :])
    fator_vocoder = 1.18
    extra_vocoder_atual = max(1.2, tokens_estimados[idx_atual] / taxa * 0.18) if em_vocoder else 0.0
    if em_vocoder:
        return extra_vocoder_atual + (restante_futuras / taxa) * fator_vocoder + 0.4
    return ((restante_atual + restante_futuras) / taxa) * fator_vocoder + 0.4


def solicitar_cancelamento() -> bool:
    """Sinaliza cancelamento para a síntese em andamento. Retorna True se havia execução ativa."""
    if _SYNTH_LOCK.locked():
        _CANCEL_EVENT.set()
        return True
    return False


def executar_pipeline_sintese(
    texto: str,
    modo_voz: str,
    arquivo_upload: str | None,
    voz_pasta: str | None,
    voz_nativa: str | None,
    velocidade: float,
    converter_numeros: bool,
    dividir_sentencas: bool,
    caminho_saida: Path,
    usar_cache_sentencas: bool = True,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[ProgressSnapshot], None] | None = None,
    on_preview: Callable[[str, int, int], None] | None = None,
) -> SynthesisResult:
    """Executa síntese XTTS-v2 single-pass com otimizações lossless para textos longos."""
    if DEVICE == "cpu":
        aplicar_afinidade_cpu(CORES_FISICOS)

    evento_cancel = cancel_event or threading.Event()
    t_inicio_global = time.perf_counter()

    etapas_info = [
        {"titulo": t, "estado": "pending", "detalhe": d}
        for t, d in ETAPAS_PADRAO
    ]
    sentencas_status: list[SentenceStatus] = []
    pct_max_emitida = 0.0
    ultimo_log_pct = -20.0
    ultima_etapa_log = -1

    def _emitir(
        status: str,
        pct: float,
        etapa_atual: int,
        titulo_etapa: str,
        detalhe_subetapa: str,
        eta_seg: float | None = None,
        forcar_log: bool = False,
    ) -> None:
        nonlocal pct_max_emitida, ultimo_log_pct, ultima_etapa_log
        pct_clamped = max(pct_max_emitida, min(100.0, float(pct)))
        pct_max_emitida = pct_clamped
        snap = ProgressSnapshot(
            status=status,
            porcentagem=pct_clamped,
            etapa_atual=etapa_atual,
            titulo_etapa=titulo_etapa,
            detalhe_subetapa=detalhe_subetapa,
            decorrido_seg=time.perf_counter() - t_inicio_global,
            eta_seg=eta_seg,
            etapas_info=copy.deepcopy(etapas_info),
            sentencas_status=copy.deepcopy(sentencas_status),
        )
        if forcar_log or etapa_atual != ultima_etapa_log or (pct_clamped - ultimo_log_pct) >= 15.0:
            eta_txt = (
                f" | ETA ~{formatar_tempo(eta_seg)}"
                if eta_seg is not None and status == "running"
                else ""
            )
            print(f"[{pct_clamped:5.1f}%] {titulo_etapa} — {detalhe_subetapa}{eta_txt}")
            ultimo_log_pct = pct_clamped
            ultima_etapa_log = etapa_atual
        if on_progress is not None:
            on_progress(snap)

    def _verificar_cancelamento(etapa_idx: int) -> None:
        if evento_cancel.is_set():
            if 0 <= etapa_idx < len(etapas_info):
                etapas_info[etapa_idx]["estado"] = "cancelled"
                etapas_info[etapa_idx]["detalhe"] = "Interrompido pelo usuário"
            _emitir(
                status="cancelled",
                pct=pct_max_emitida,
                etapa_atual=etapa_idx + 1,
                titulo_etapa="Síntese cancelada",
                detalhe_subetapa="Operação interrompida a pedido do usuário.",
                eta_seg=0.0,
                forcar_log=True,
            )
            raise SynthesisCancelledError("Síntese cancelada pelo usuário.")

    # -------------------- ETAPA 1: Pré-processamento e segmentação --------------------
    etapas_info[0]["estado"] = "running"
    etapas_info[0]["detalhe"] = f"Limpando texto e segmentando sentenças/orações (≤ {MAX_CHARS_SEGMENTO_PT} chars)..."
    _emitir(
        status="running",
        pct=1.0,
        etapa_atual=1,
        titulo_etapa="Etapa 1/4 · Preparação e segmentação prosódica",
        detalhe_subetapa="Corrigindo artefatos de texto e respeitando limite nativo PT-BR...",
        forcar_log=True,
    )

    tts = get_tts()
    synthesizer = tts.synthesizer
    xtts = synthesizer.tts_model

    texto_bruto = (texto or "").strip()
    if not texto_bruto:
        raise ValueError("Digite um texto em português para sintetizar.")

    texto_sem_num = limpar_texto_longo_ptbr(texto_bruto, converter_numeros=False)
    texto_final = limpar_texto_longo_ptbr(texto_bruto, converter_numeros=converter_numeros)
    texto_normalizado_mudou = converter_numeros and (texto_final != texto_sem_num)

    segmentos = preparar_segmentos_ptbr(
        tts,
        texto_final,
        dividir_sentencas=dividir_sentencas,
        max_chars=MAX_CHARS_SEGMENTO_PT,
    )
    num_segmentos = len(segmentos)
    num_paragrafos = max((s.paragrafo for s in segmentos), default=1)

    sentencas_status = [
        SentenceStatus(
            indice=seg.indice,
            paragrafo=seg.paragrafo,
            texto=seg.texto,
            tipo_pausa=seg.tipo_pausa,
        )
        for seg in segmentos
    ]

    info_norm = "números/moedas normalizados" if texto_normalizado_mudou else "texto preservado"
    maior_seg = max((len(s.texto) for s in segmentos), default=0)
    etapas_info[0]["estado"] = "done"
    etapas_info[0]["detalhe"] = (
        f"{num_paragrafos} parágrafo(s) · {num_segmentos} segmento(s) "
        f"(máx. {maior_seg} chars) · {info_norm}"
    )

    _verificar_cancelamento(1)

    # -------------------- ETAPA 2: Preparação / Clonagem de voz --------------------
    etapas_info[1]["estado"] = "running"
    t_voz = time.perf_counter()
    usou_cache_voz = False
    precisa_clonar_novo = False

    arquivo_ref: Path | None = None
    duracao_ref = 0.0
    speaker_escolhido: str | None = None

    if modo_voz == MODO_UPLOAD:
        if not arquivo_upload:
            raise ValueError(
                "Envie ou grave um áudio de referência (.wav, .mp3, etc.) de 6 a 15 segundos."
            )
        arquivo_ref = Path(arquivo_upload)
        duracao_ref = validar_duracao_referencia(arquivo_ref)
        voice_id = calcular_voice_id(arquivo_ref)
        precisa_clonar_novo = voice_id not in _CLONED_LATENTS_CACHE
    elif modo_voz == MODO_PASTA:
        if not voz_pasta:
            raise ValueError(
                "Selecione um áudio na pasta vozes_referencia/ ou clique em atualizar."
            )
        arquivo_ref = VOZES_DIR / voz_pasta
        if not arquivo_ref.is_file():
            raise ValueError(f"Arquivo de voz não encontrado: {arquivo_ref}")
        duracao_ref = validar_duracao_referencia(arquivo_ref)
        voice_id = calcular_voice_id(arquivo_ref)
        precisa_clonar_novo = voice_id not in _CLONED_LATENTS_CACHE
    else:
        nativas = listar_vozes_nativas(tts)
        speaker_escolhido = voz_nativa or (nativas[0] if nativas else None)
        if not speaker_escolhido:
            raise ValueError("Nenhuma voz nativa disponível neste modelo XTTS-v2.")
        voice_id = speaker_escolhido

    pct_inicio_sintese = 16.0 if precisa_clonar_novo else 10.0
    tokens_estimados = [max(25, int(len(s.texto) * 1.75)) for s in segmentos]
    eta_inicial = estimar_eta_global(
        tokens_estimados=tokens_estimados,
        idx_atual=0,
        tokens_gerados_atual=0,
        taxa_tok_s=TAXA_INICIAL_TOK_S,
        em_vocoder=False,
    ) + (2.5 if precisa_clonar_novo else 0.0)

    if arquivo_ref is not None:
        if precisa_clonar_novo:
            etapas_info[1]["detalhe"] = f"Extraindo timbre de '{arquivo_ref.name}' ({duracao_ref:.1f}s)..."
            _emitir(
                status="running",
                pct=5.0,
                etapa_atual=2,
                titulo_etapa="Etapa 2/4 · Extraindo perfil vocal de referência",
                detalhe_subetapa=f"Processando áudio '{arquivo_ref.name}' ({duracao_ref:.1f}s) para clonagem...",
                eta_seg=eta_inicial,
                forcar_log=True,
            )
            voice_settings = {
                key: xtts.config[key]
                for key in ["gpt_cond_len", "gpt_cond_chunk_len", "max_ref_len", "sound_norm_refs"]
            }
            voice_settings["max_ref_length"] = voice_settings.pop("max_ref_len")
            with torch.inference_mode():
                voice = xtts.clone_voice(
                    str(arquivo_ref),
                    voice_id,
                    synthesizer.voice_dir,
                    **voice_settings,
                )
            gpt_cond_latent = voice["gpt_conditioning_latents"]
            speaker_embedding = voice["speaker_embedding"]
            _CLONED_LATENTS_CACHE[voice_id] = (gpt_cond_latent, speaker_embedding)
            dt_voz = time.perf_counter() - t_voz
            etapas_info[1]["estado"] = "done"
            etapas_info[1]["detalhe"] = f"Perfil vocal extraído e salvo em cache ({dt_voz:.2f}s)"
            rotulo_fonte = "upload" if modo_voz == MODO_UPLOAD else f"`{arquivo_ref.name}`"
            origem_voz = f"Clonagem ({rotulo_fonte}, ref. {duracao_ref:.1f}s, novo perfil em cache)"
        else:
            _emitir(
                status="running",
                pct=5.0,
                etapa_atual=2,
                titulo_etapa="Etapa 2/4 · Carregando perfil vocal em cache",
                detalhe_subetapa=f"Reaproveitando timbre em memória ({voice_id})...",
                eta_seg=eta_inicial,
                forcar_log=True,
            )
            gpt_cond_latent, speaker_embedding = _CLONED_LATENTS_CACHE[voice_id]
            usou_cache_voz = True
            dt_voz = time.perf_counter() - t_voz
            etapas_info[1]["estado"] = "done"
            etapas_info[1]["detalhe"] = f"Cache SHA-256 reutilizado ({dt_voz:.2f}s)"
            rotulo_fonte = "upload" if modo_voz == MODO_UPLOAD else f"`{arquivo_ref.name}`"
            origem_voz = f"Clonagem ({rotulo_fonte}, ref. {duracao_ref:.1f}s, cache reutilizado)"
    else:
        _emitir(
            status="running",
            pct=5.0,
            etapa_atual=2,
            titulo_etapa="Etapa 2/4 · Carregando voz nativa",
            detalhe_subetapa=f"Selecionando voz embutida: {speaker_escolhido}...",
            eta_seg=eta_inicial,
            forcar_log=True,
        )
        gpt_cond_latent, speaker_embedding = xtts.speaker_manager.speakers[speaker_escolhido].values()
        dt_voz = time.perf_counter() - t_voz
        etapas_info[1]["estado"] = "done"
        etapas_info[1]["detalhe"] = f"Voz nativa: {speaker_escolhido} ({dt_voz:.2f}s)"
        origem_voz = f"Voz nativa (`{speaker_escolhido}`)"

    gpt_cond_latent = gpt_cond_latent.to(xtts.device)
    speaker_embedding = speaker_embedding.to(xtts.device)

    _verificar_cancelamento(2)

    # -------------------- ETAPA 3: Síntese neural single-pass --------------------
    etapas_info[2]["estado"] = "running"
    faixa_total = 95.0 - pct_inicio_sintese
    pesos = [max(10, len(s.texto)) for s in segmentos]
    soma_pesos = float(sum(pesos))

    inicio_fatia = pct_inicio_sintese
    fatias: list[tuple[float, float]] = []
    for peso in pesos:
        largura = faixa_total * (peso / soma_pesos)
        fatias.append((inicio_fatia, inicio_fatia + largura))
        inicio_fatia += largura

    length_scale = 1.0 / max(velocidade, 0.05)
    taxa_medida_tok_s = TAXA_INICIAL_TOK_S
    total_tokens_gerados = 0
    segmentos_em_cache = 0
    wavs_segmentos: list[np.ndarray] = []
    previa_gerada = False
    sample_rate = int(synthesizer.output_sample_rate)

    with torch.inference_mode():
        for idx, seg in enumerate(segmentos):
            _verificar_cancelamento(2)
            sent_start_pct, sent_end_pct = fatias[idx]
            largura_sent = sent_end_pct - sent_start_pct
            est_tok = tokens_estimados[idx]
            sent_status = sentencas_status[idx]
            t_sent_inicio = time.perf_counter()

            chave_seg = chave_cache_segmento(voice_id, velocidade, seg.texto)
            wav_cached = carregar_segmento_cache(chave_seg) if usar_cache_sentencas else None

            if wav_cached is not None:
                segmentos_em_cache += 1
                wav_sent = wav_cached
                dur_sent = len(wav_sent) / float(sample_rate)
                sent_status.estado = "cached"
                sent_status.duracao_audio = dur_sent
                sent_status.tempo_gasto = time.perf_counter() - t_sent_inicio
                wavs_segmentos.append(wav_sent)

                etapas_info[2]["detalhe"] = (
                    f"Segmento {idx + 1}/{num_segmentos} · Reaproveitado do cache ({dur_sent:.1f}s)"
                )
                _emitir(
                    status="running",
                    pct=sent_end_pct,
                    etapa_atual=3,
                    titulo_etapa=f"Etapa 3/4 · Cache reutilizado (Segmento {idx + 1} de {num_segmentos})",
                    detalhe_subetapa=(
                        f"Segmento #{idx + 1} (P{seg.paragrafo}) carregado do cache lossless "
                        f"({dur_sent:.2f}s áudio)."
                    ),
                    eta_seg=estimar_eta_global(
                        tokens_estimados, idx + 1, 0, taxa_medida_tok_s, em_vocoder=False
                    )
                    if idx + 1 < num_segmentos
                    else 0.4,
                    forcar_log=True,
                )
            else:
                sent_status.estado = "gpt"
                etapas_info[2]["detalhe"] = (
                    f"Segmento {idx + 1}/{num_segmentos} (P{seg.paragrafo}) · "
                    "Gerando tokens e latentes GPT (single-pass)..."
                )
                _emitir(
                    status="running",
                    pct=sent_start_pct,
                    etapa_atual=3,
                    titulo_etapa=(
                        f"Etapa 3/4 · Síntese neural "
                        f"(Segmento {idx + 1} de {num_segmentos} · P{seg.paragrafo}/{num_paragrafos})"
                    ),
                    detalhe_subetapa=(
                        f"Iniciando GPT single-pass · «{truncar_texto(seg.texto, 64)}»"
                    ),
                    eta_seg=estimar_eta_global(
                        tokens_estimados, idx, 0, taxa_medida_tok_s, em_vocoder=False
                    ),
                    forcar_log=True,
                )

                texto_para_encode = sanitizar_segmento_xtts_ptbr(seg.texto)
                text_tokens = (
                    torch.IntTensor(xtts.tokenizer.encode(texto_para_encode, lang="pt"))
                    .unsqueeze(0)
                    .to(xtts.device)
                )
                max_tok = int(xtts.args.gpt_max_text_tokens)
                if text_tokens.shape[-1] >= max_tok:
                    raise ValueError(
                        f"O segmento #{idx + 1} excedeu o limite do XTTS "
                        f"({text_tokens.shape[-1]} >= {max_tok} tokens)."
                    )

                ultimo_emit_tok = 0.0
                t_gpt_inicio = time.perf_counter()

                def _emit_token(steps: int) -> None:
                    nonlocal ultimo_emit_tok, taxa_medida_tok_s
                    agora = time.perf_counter()
                    sent_status.tokens = steps
                    if steps > 1 and (agora - ultimo_emit_tok) < MIN_PROGRESS_INTERVAL_SEG:
                        return
                    ultimo_emit_tok = agora

                    dt_gpt = max(0.05, agora - t_gpt_inicio)
                    if steps >= 5:
                        taxa_atual = steps / dt_gpt
                        peso_real = min(0.85, steps / 40.0)
                        taxa_medida_tok_s = (
                            peso_real * taxa_atual + (1.0 - peso_real) * TAXA_INICIAL_TOK_S
                        )

                    if steps <= 0.85 * est_tok:
                        ratio_gpt = steps / float(est_tok)
                    else:
                        ratio_gpt = 0.85 + 0.13 * (
                            1.0 - math.exp(-(steps - 0.85 * est_tok) / (0.35 * est_tok))
                        )
                    ratio_gpt = max(0.0, min(0.98, ratio_gpt))
                    pct_agora = sent_start_pct + largura_sent * (0.82 * ratio_gpt)
                    dur_estim_fala = steps * 0.047
                    eta_agora = estimar_eta_global(
                        tokens_estimados, idx, steps, taxa_medida_tok_s, em_vocoder=False
                    )
                    etapas_info[2]["detalhe"] = (
                        f"Segmento {idx + 1}/{num_segmentos} · GPT single-pass: "
                        f"{steps} tokens (~{dur_estim_fala:.1f}s fala)"
                    )
                    _emitir(
                        status="running",
                        pct=pct_agora,
                        etapa_atual=3,
                        titulo_etapa=(
                            f"Etapa 3/4 · Síntese neural "
                            f"(Segmento {idx + 1} de {num_segmentos} · P{seg.paragrafo}/{num_paragrafos})"
                        ),
                        detalhe_subetapa=(
                            f"GPT single-pass: {steps} tokens (~{dur_estim_fala:.1f}s de fala) · "
                            f"{taxa_medida_tok_s:.1f} tok/s"
                        ),
                        eta_seg=eta_agora,
                    )

                fake_inputs = xtts.gpt.compute_embeddings(gpt_cond_latent, text_tokens)
                gpt_generator = xtts.gpt.get_generator(
                    fake_inputs=fake_inputs,
                    top_k=xtts.config.top_k,
                    top_p=xtts.config.top_p,
                    temperature=xtts.config.temperature,
                    do_sample=True,
                    num_beams=1,
                    num_return_sequences=1,
                    length_penalty=float(xtts.config.length_penalty),
                    repetition_penalty=float(xtts.config.repetition_penalty),
                    output_attentions=False,
                    output_hidden_states=True,
                    return_dict_in_generate=True,
                )

                all_latents: list[torch.Tensor] = []
                steps = 0
                for _tok, latent in gpt_generator:
                    if evento_cancel.is_set():
                        break
                    steps += 1
                    all_latents.append(latent)
                    _emit_token(steps)

                _verificar_cancelamento(2)
                if not all_latents:
                    raise RuntimeError(f"O GPT não gerou tokens para o segmento #{idx + 1}.")

                tokens_sent = len(all_latents)
                sent_status.tokens = tokens_sent
                total_tokens_gerados += tokens_sent

                # Sub-etapa 3b: Vocoder HiFi-GAN direto dos latentes capturados (sem 2º passe GPT).
                sent_status.estado = "vocoder"
                pct_vocoder = sent_start_pct + largura_sent * 0.87
                etapas_info[2]["detalhe"] = (
                    f"Segmento {idx + 1}/{num_segmentos} · Vocoder HiFi-GAN (24 kHz)..."
                )
                _emitir(
                    status="running",
                    pct=pct_vocoder,
                    etapa_atual=3,
                    titulo_etapa=(
                        f"Etapa 3/4 · Vocoder HiFi-GAN "
                        f"(Segmento {idx + 1} de {num_segmentos} · P{seg.paragrafo}/{num_paragrafos})"
                    ),
                    detalhe_subetapa=(
                        f"Convertendo {tokens_sent} latentes em onda sonora 24 kHz (sem 2º passe GPT)..."
                    ),
                    eta_seg=estimar_eta_global(
                        tokens_estimados, idx, tokens_sent, taxa_medida_tok_s, em_vocoder=True
                    ),
                    forcar_log=True,
                )

                gpt_latents = torch.cat(all_latents, dim=0)[None, :]
                if length_scale != 1.0:
                    gpt_latents = F.interpolate(
                        gpt_latents.transpose(1, 2),
                        scale_factor=length_scale,
                        mode="linear",
                    ).transpose(1, 2)

                wav_tensor = xtts.hifigan_decoder(gpt_latents, g=speaker_embedding).cpu().squeeze()
                wav_sent = np.asarray(wav_tensor.numpy(), dtype=np.float32).reshape(-1)
                wavs_segmentos.append(wav_sent)

                if usar_cache_sentencas:
                    salvar_segmento_cache(chave_seg, wav_sent, sample_rate)

                dt_sent = time.perf_counter() - t_sent_inicio
                dur_sent = len(wav_sent) / float(sample_rate)
                sent_status.estado = "done"
                sent_status.duracao_audio = dur_sent
                sent_status.tempo_gasto = dt_sent

                _emitir(
                    status="running",
                    pct=sent_end_pct,
                    etapa_atual=3,
                    titulo_etapa=f"Etapa 3/4 · Segmento {idx + 1} de {num_segmentos} concluído",
                    detalhe_subetapa=(
                        f"Segmento #{idx + 1} (P{seg.paragrafo}) pronto: "
                        f"{dur_sent:.2f}s áudio em {dt_sent:.2f}s ({tokens_sent} tokens)."
                    ),
                    eta_seg=estimar_eta_global(
                        tokens_estimados, idx + 1, 0, taxa_medida_tok_s, em_vocoder=False
                    )
                    if idx + 1 < num_segmentos
                    else 0.5,
                    forcar_log=True,
                )

            # Prévia parcial ao concluir cada parágrafo quando ainda restam segmentos.
            if seg.fim_paragrafo and (idx + 1) < num_segmentos:
                previa_path = SAIDAS_DIR / "previa_parcial.wav"
                wav_previa = montar_audio_com_pausas(
                    segmentos[: idx + 1],
                    wavs_segmentos,
                    sample_rate,
                )
                synthesizer.save_wav(wav=wav_previa, path=str(previa_path))
                previa_gerada = True
                print(
                    f"[PREVIA] Parágrafo {seg.paragrafo}/{num_paragrafos} disponível em "
                    f"{previa_path.name} ({len(wav_previa) / sample_rate:.2f}s áudio)."
                )
                if on_preview is not None:
                    on_preview(str(previa_path), seg.paragrafo, num_paragrafos)

    info_cache_seg = (
        f" · {segmentos_em_cache}/{num_segmentos} do cache"
        if segmentos_em_cache > 0
        else ""
    )
    etapas_info[2]["estado"] = "done"
    etapas_info[2]["detalhe"] = (
        f"{num_segmentos} segmento(s){info_cache_seg} · {total_tokens_gerados} tokens · "
        f"média {taxa_medida_tok_s:.1f} tok/s"
    )

    _verificar_cancelamento(3)

    # -------------------- ETAPA 4: Montagem prosódica e gravação WAV --------------------
    etapas_info[3]["estado"] = "running"
    etapas_info[3]["detalhe"] = "Aplicando trim/fade, pausas hierárquicas e gravando WAV..."
    _emitir(
        status="running",
        pct=97.0,
        etapa_atual=4,
        titulo_etapa="Etapa 4/4 · Montagem prosódica e gravação WAV",
        detalhe_subetapa=f"Concatenando com pausas naturais e salvando em {caminho_saida.name}...",
        eta_seg=0.4,
        forcar_log=True,
    )

    wav_final = montar_audio_com_pausas(segmentos, wavs_segmentos, sample_rate)
    synthesizer.save_wav(wav=wav_final, path=str(caminho_saida))

    ultimo_resultado = SAIDAS_DIR / "ultimo_resultado.wav"
    shutil.copy2(caminho_saida, ultimo_resultado)

    info_saida = sf.info(str(caminho_saida))
    duracao_audio = float(info_saida.duration)
    tempo_execucao = time.perf_counter() - t_inicio_global
    rtf = tempo_execucao / duracao_audio if duracao_audio > 0 else 0.0

    etapas_info[3]["estado"] = "done"
    etapas_info[3]["detalhe"] = (
        f"Salvo em saidas/{caminho_saida.name} ({duracao_audio:.2f}s · {info_saida.samplerate} Hz)"
    )

    _emitir(
        status="done",
        pct=100.0,
        etapa_atual=5,
        titulo_etapa="Concluído · Áudio pronto para reprodução",
        detalhe_subetapa=(
            f"Gerados {duracao_audio:.2f}s de áudio em {tempo_execucao:.2f}s "
            f"(RTF {rtf:.2f}x · {total_tokens_gerados} tokens"
            + (f" · {segmentos_em_cache} do cache" if segmentos_em_cache else "")
            + ")."
        ),
        eta_seg=0.0,
        forcar_log=True,
    )

    return SynthesisResult(
        caminho_saida=caminho_saida,
        ultimo_resultado=ultimo_resultado,
        duracao_audio=duracao_audio,
        samplerate=int(info_saida.samplerate),
        tempo_execucao=tempo_execucao,
        rtf=rtf,
        origem_voz=origem_voz,
        usou_cache=usou_cache_voz,
        texto_final=texto_final,
        texto_normalizado_mudou=texto_normalizado_mudou,
        num_segmentos=num_segmentos,
        num_paragrafos=num_paragrafos,
        segmentos_em_cache=segmentos_em_cache,
        total_tokens=total_tokens_gerados,
        previa_gerada=previa_gerada,
    )
