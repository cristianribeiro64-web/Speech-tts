"""Interface web Gradio e painel HTML de progresso em tempo real."""

from __future__ import annotations

import html
import queue
import threading
import time
from datetime import datetime
from typing import Any

import gradio as gr

from .config import (
    MAX_CHARS_SEGMENTO_PT,
    MODEL_NAME,
    MODO_NATIVO,
    MODO_PASTA,
    MODO_UPLOAD,
    SAIDAS_DIR,
    VOZES_DIR,
)
from .engine import (
    DEVICE,
    _CANCEL_EVENT,
    _SYNTH_LOCK,
    executar_pipeline_sintese,
    get_tts,
    listar_vozes_locais,
    listar_vozes_nativas,
    solicitar_cancelamento,
)
from .models import ProgressSnapshot, SynthesisCancelledError, SynthesisResult
from .text_processing import formatar_tempo, truncar_texto


def renderizar_painel_progresso(snapshot: ProgressSnapshot) -> str:
    """Renderiza painel HTML de progresso compatível com tema claro e escuro."""
    pct = max(0.0, min(100.0, float(snapshot.porcentagem)))

    status_cfg = {
        "idle": ("PRONTO", "#64748b", "rgba(100,116,139,0.14)", "#64748b"),
        "running": ("PROCESSANDO", "#2563eb", "rgba(37,99,235,0.14)", "#2563eb"),
        "done": ("CONCLUÍDO", "#16a34a", "rgba(22,163,74,0.14)", "#16a34a"),
        "cancelled": ("CANCELADO", "#d97706", "rgba(217,119,6,0.14)", "#d97706"),
        "error": ("ERRO", "#dc2626", "rgba(220,38,38,0.14)", "#dc2626"),
    }
    badge_txt, cor_barra, cor_badge_bg, cor_badge_fg = status_cfg.get(
        snapshot.status, status_cfg["idle"]
    )

    tempo_str = formatar_tempo(snapshot.decorrido_seg) if snapshot.status != "idle" else "--"
    if snapshot.status == "running":
        eta_str = (
            f"~{formatar_tempo(snapshot.eta_seg)} restantes"
            if snapshot.eta_seg is not None
            else "calculando…"
        )
    elif snapshot.status == "done":
        eta_str = "finalizado"
    elif snapshot.status == "cancelled":
        eta_str = "interrompido"
    elif snapshot.status == "error":
        eta_str = "falhou"
    else:
        eta_str = "--"

    icones_etapa = {
        "done": "✅",
        "running": "⏳",
        "pending": "⏸️",
        "cancelled": "⏹️",
        "error": "❌",
    }

    etapas_html = []
    for idx, etapa in enumerate(snapshot.etapas_info, start=1):
        estado = etapa.get("estado", "pending")
        icone = icones_etapa.get(estado, "⏸️")
        titulo = html.escape(etapa.get("titulo", f"Etapa {idx}"))
        detalhe = html.escape(etapa.get("detalhe", ""))
        peso_fonte = "600" if estado == "running" else "500"
        opacidade = "1.0" if estado in ("running", "done", "error", "cancelled") else "0.72"
        cor_borda_item = cor_barra if estado == "running" else "var(--border-color-primary)"
        bg_item = (
            "rgba(37,99,235,0.06)"
            if estado == "running" and snapshot.status == "running"
            else "transparent"
        )
        etapas_html.append(
            f"""
            <div style="display:flex;align-items:flex-start;gap:8px;padding:6px 8px;
                        border-radius:8px;border:1px solid {cor_borda_item};
                        background:{bg_item};opacity:{opacidade};">
              <span style="font-size:14px;line-height:1.3;">{icone}</span>
              <div style="flex:1;min-width:0;">
                <div style="font-size:12.5px;font-weight:{peso_fonte};color:var(--body-text-color);">
                  {idx}. {titulo}
                </div>
                <div style="font-size:11.5px;color:var(--body-text-color-subdued);margin-top:1px;">
                  {detalhe}
                </div>
              </div>
            </div>
            """
        )

    sentencas_bloco = ""
    if snapshot.sentencas_status:
        linhas_s = []
        for s in snapshot.sentencas_status:
            if s.estado == "done":
                badge_s = f"✅ {s.duracao_audio:.1f}s áudio · {s.tempo_gasto:.1f}s"
                cor_s = "#16a34a"
            elif s.estado == "cached":
                badge_s = f"⚡ Cache · {s.duracao_audio:.1f}s áudio"
                cor_s = "#0d9488"
            elif s.estado == "vocoder":
                badge_s = "🔊 HiFi-GAN 24 kHz"
                cor_s = "#2563eb"
            elif s.estado == "gpt":
                badge_s = f"⏳ GPT · {s.tokens} tok"
                cor_s = "#2563eb"
            else:
                badge_s = "⏸️ Na fila"
                cor_s = "var(--body-text-color-subdued)"

            previa = html.escape(truncar_texto(s.texto))
            destaque = "font-weight:600;" if s.estado in ("gpt", "vocoder") else ""
            rotulo_idx = f"P{s.paragrafo}·#{s.indice}"
            linhas_s.append(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;
                            padding:4px 8px;border-radius:6px;
                            border:1px solid var(--border-color-primary);font-size:11.5px;">
                  <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;
                               white-space:nowrap;color:var(--body-text-color);{destaque}">
                    <b>{rotulo_idx}</b> {previa}
                  </span>
                  <span style="white-space:nowrap;font-weight:600;color:{cor_s};">{html.escape(badge_s)}</span>
                </div>
                """
            )
        sentencas_bloco = f"""
        <div style="margin-top:10px;">
          <div style="font-size:11.5px;font-weight:600;color:var(--body-text-color-subdued);
                      margin-bottom:5px;text-transform:uppercase;letter-spacing:0.04em;">
            Progresso por segmento ({len(snapshot.sentencas_status)} · limite ≤ {MAX_CHARS_SEGMENTO_PT} chars)
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;max-height:190px;overflow-y:auto;">
            {''.join(linhas_s)}
          </div>
        </div>
        """

    titulo_esc = html.escape(snapshot.titulo_etapa)
    detalhe_esc = html.escape(snapshot.detalhe_subetapa)

    return f"""
    <div style="background:var(--block-background-fill);border:1px solid var(--border-color-primary);
                border-radius:12px;padding:14px 16px;font-family:inherit;">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:10px;">
        <div style="min-width:0;flex:1;">
          <span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;
                       font-weight:700;letter-spacing:0.04em;background:{cor_badge_bg};
                       color:{cor_badge_fg};margin-bottom:4px;">
            {badge_txt}
          </span>
          <div style="font-size:14.5px;font-weight:700;color:var(--body-text-color);line-height:1.3;">
            {titulo_esc}
          </div>
        </div>
        <div style="text-align:right;flex-shrink:0;">
          <div style="font-size:26px;font-weight:800;line-height:1.0;color:{cor_barra};
                      font-variant-numeric:tabular-nums;">
            {pct:.1f}%
          </div>
          <div style="font-size:11.5px;color:var(--body-text-color-subdued);margin-top:4px;
                      font-variant-numeric:tabular-nums;">
            Decorrido: <b>{html.escape(tempo_str)}</b> · ETA: <b>{html.escape(eta_str)}</b>
          </div>
        </div>
      </div>

      <div style="width:100%;height:12px;border-radius:999px;overflow:hidden;
                  background:rgba(148,163,184,0.22);margin-bottom:8px;">
        <div style="height:100%;width:{pct:.1f}%;border-radius:999px;background:{cor_barra};
                    transition:width 0.22s ease-out;"></div>
      </div>

      <div style="font-size:12.5px;color:var(--body-text-color);margin-bottom:12px;
                  padding:6px 10px;border-radius:8px;background:rgba(148,163,184,0.10);">
        {detalhe_esc}
      </div>

      <div style="display:flex;flex-direction:column;gap:6px;">
        {''.join(etapas_html)}
      </div>

      {sentencas_bloco}
    </div>
    """


def renderizar_painel_idle() -> str:
    return renderizar_painel_progresso(ProgressSnapshot())


def formatar_resumo_metricas(resultado: SynthesisResult) -> str:
    """Formata resumo Markdown exibido abaixo do player de áudio."""
    linhas = [
        "### Resumo da Síntese",
        f"- **Arquivo salvo:** `{resultado.caminho_saida.name}` (cópia em `saidas/ultimo_resultado.wav`)",
        f"- **Origem da voz:** {resultado.origem_voz}",
        (
            f"- **Estrutura / Tokens:** `{resultado.num_paragrafos}` parágrafo(s) · "
            f"`{resultado.num_segmentos}` segmento(s) "
            f"(`{resultado.segmentos_em_cache}` do cache) · `{resultado.total_tokens}` tokens GPT"
        ),
        f"- **Duração do áudio:** `{resultado.duracao_audio:.2f}s` ({resultado.samplerate} Hz)",
        f"- **Tempo de síntese:** `{resultado.tempo_execucao:.2f}s` | **RTF:** `{resultado.rtf:.2f}x` ({DEVICE.upper()})",
    ]
    if resultado.texto_normalizado_mudou:
        previa_norm = truncar_texto(resultado.texto_final, 220)
        linhas.append(f"- **Texto normalizado (prévia):** {previa_norm}")
    return "\n".join(linhas)


def cancelar_sintese() -> None:
    """Handler do botão Cancelar na interface Gradio."""
    if solicitar_cancelamento():
        gr.Info("Solicitação de cancelamento enviada. Aguardando interrupção...")
    else:
        gr.Info("Nenhuma síntese em andamento para cancelar.")


def gerar_audio(
    texto: str,
    modo_voz: str,
    arquivo_upload: str | None,
    voz_pasta: str | None,
    voz_nativa: str | None,
    velocidade: float,
    converter_numeros: bool,
    dividir_sentencas: bool,
    usar_cache_sentencas: bool,
    progress=gr.Progress(),
):
    """Generator Gradio com progresso em tempo real e prévia parcial por parágrafo."""
    texto_limpo = (texto or "").strip()
    if not texto_limpo:
        raise gr.Error("Digite um texto em português para sintetizar.")

    if modo_voz == MODO_UPLOAD and not arquivo_upload:
        raise gr.Error(
            "Envie ou grave um áudio de referência (.wav, .mp3, etc.) de 6 a 15 segundos."
        )
    if modo_voz == MODO_PASTA:
        if not voz_pasta:
            raise gr.Error(
                "Selecione um áudio na pasta vozes_referencia/ ou clique em atualizar."
            )
        if not (VOZES_DIR / voz_pasta).is_file():
            raise gr.Error(f"Arquivo de voz não encontrado: {VOZES_DIR / voz_pasta}")

    if not _SYNTH_LOCK.acquire(blocking=False):
        gr.Warning("Já existe uma síntese em andamento. Aguarde ou clique em Cancelar.")
        yield gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return

    try:
        _CANCEL_EVENT.clear()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        caminho_saida = SAIDAS_DIR / f"xtts_{timestamp}.wav"
        t_inicio = time.perf_counter()

        fila: queue.Queue[tuple[str, Any]] = queue.Queue()

        def _worker() -> None:
            try:
                res = executar_pipeline_sintese(
                    texto=texto_limpo,
                    modo_voz=modo_voz,
                    arquivo_upload=arquivo_upload,
                    voz_pasta=voz_pasta,
                    voz_nativa=voz_nativa,
                    velocidade=float(velocidade),
                    converter_numeros=bool(converter_numeros),
                    dividir_sentencas=bool(dividir_sentencas),
                    caminho_saida=caminho_saida,
                    usar_cache_sentencas=bool(usar_cache_sentencas),
                    cancel_event=_CANCEL_EVENT,
                    on_progress=lambda snap: fila.put(("progress", snap)),
                    on_preview=lambda path, p_num, p_tot: fila.put(
                        ("preview", (path, p_num, p_tot))
                    ),
                )
                fila.put(("done", res))
            except Exception as exc:
                fila.put(("error", exc))

        ultimo_snap = ProgressSnapshot(
            status="running",
            porcentagem=1.0,
            etapa_atual=1,
            titulo_etapa="Etapa 1/4 · Preparação e segmentação prosódica",
            detalhe_subetapa="Iniciando pipeline otimizado de síntese local...",
            decorrido_seg=0.0,
            eta_seg=None,
        )
        progress(0.01, desc=ultimo_snap.titulo_etapa)
        yield (
            renderizar_painel_progresso(ultimo_snap),
            None,
            gr.update(value=None, visible=False),
            "⏳ Sintetizando áudio em PT-BR… acompanhe o painel de progresso acima.",
        )

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()

        resultado: SynthesisResult | None = None
        erro: Exception | None = None
        cancelado = False

        while worker.is_alive() or not fila.empty():
            atualizou = False
            nova_previa: tuple[str, int, int] | None = None

            def _processar_evento(tipo: str, payload: Any) -> None:
                nonlocal ultimo_snap, atualizou, resultado, erro, cancelado, nova_previa
                if tipo == "progress":
                    ultimo_snap = payload
                    atualizou = True
                elif tipo == "preview":
                    nova_previa = payload
                elif tipo == "done":
                    resultado = payload
                elif tipo == "error":
                    erro = payload
                    if isinstance(erro, SynthesisCancelledError):
                        cancelado = True

            try:
                tipo, payload = fila.get(timeout=0.25)
                _processar_evento(tipo, payload)
            except queue.Empty:
                pass

            while True:
                try:
                    tipo, payload = fila.get_nowait()
                    _processar_evento(tipo, payload)
                except queue.Empty:
                    break

            if resultado is not None or erro is not None:
                break

            if ultimo_snap.status == "running":
                agora_decorrido = time.perf_counter() - t_inicio
                delta = agora_decorrido - ultimo_snap.decorrido_seg
                if not atualizou and delta > 0:
                    ultimo_snap.decorrido_seg = agora_decorrido
                    if ultimo_snap.eta_seg is not None:
                        ultimo_snap.eta_seg = max(0.0, ultimo_snap.eta_seg - delta)
                progress(
                    ultimo_snap.porcentagem / 100.0,
                    desc=ultimo_snap.titulo_etapa,
                )
                previa_upd = (
                    gr.update(
                        value=nova_previa[0],
                        visible=True,
                        label=(
                            f"Prévia Parcial (até Parágrafo {nova_previa[1]}/{nova_previa[2]} — "
                            "ouça enquanto o restante continua gerando)"
                        ),
                    )
                    if nova_previa is not None
                    else gr.skip()
                )
                yield (
                    renderizar_painel_progresso(ultimo_snap),
                    gr.skip(),
                    previa_upd,
                    gr.skip(),
                )

        worker.join(timeout=5.0)

        if cancelado:
            ultimo_snap.status = "cancelled"
            ultimo_snap.decorrido_seg = time.perf_counter() - t_inicio
            ultimo_snap.eta_seg = 0.0
            progress(1.0, desc="Cancelado")
            yield (
                renderizar_painel_progresso(ultimo_snap),
                None,
                gr.update(visible=False),
                "### Síntese cancelada pelo usuário.",
            )
            return

        if erro is not None:
            ultimo_snap.status = "error"
            ultimo_snap.titulo_etapa = "Falha na síntese"
            ultimo_snap.detalhe_subetapa = str(erro)
            ultimo_snap.decorrido_seg = time.perf_counter() - t_inicio
            ultimo_snap.eta_seg = None
            yield (
                renderizar_painel_progresso(ultimo_snap),
                None,
                gr.update(visible=False),
                f"### Erro na síntese\n{erro}",
            )
            raise gr.Error(str(erro))

        if resultado is not None:
            progress(1.0, desc="Concluído (100%)")
            yield (
                renderizar_painel_progresso(ultimo_snap),
                str(resultado.caminho_saida),
                gr.update(visible=False),
                formatar_resumo_metricas(resultado),
            )
    finally:
        _SYNTH_LOCK.release()


def atualizar_vozes_pasta():
    """Recarrega a lista de arquivos em vozes_referencia/."""
    vozes = listar_vozes_locais()
    return gr.update(choices=vozes, value=vozes[0] if vozes else None)


def alternar_modo_voz(modo: str):
    """Alterna a visibilidade dos controles de entrada de voz."""
    return (
        gr.update(visible=(modo == MODO_UPLOAD)),
        gr.update(visible=(modo == MODO_PASTA)),
        gr.update(visible=(modo == MODO_NATIVO)),
    )


def construir_interface() -> gr.Blocks:
    """Constrói a interface Gradio compatível com Gradio 6.x."""
    tts = get_tts()
    vozes_nativas = listar_vozes_nativas(tts)
    vozes_locais = listar_vozes_locais()
    modo_inicial = MODO_PASTA if vozes_locais else MODO_NATIVO

    with gr.Blocks(title="TTS Local PT-BR - XTTS-v2") as interface:
        gr.Markdown(
            f"# Gerador de Voz Local (Português - Brasil) — XTTS-v2\n"
            f"Dispositivo ativo: **`{DEVICE.upper()}`** · "
            f"Single-pass GPT · Segmentação ≤ `{MAX_CHARS_SEGMENTO_PT}` chars · "
            "Uso não-comercial sujeito à licença "
            "[CPML](https://tts-hub.github.io/cpml)."
        )

        with gr.Row():
            with gr.Column(scale=3):
                texto_input = gr.Textbox(
                    label="Texto para sintetizar (PT-BR — suporta textos longos com múltiplos parágrafos)",
                    lines=8,
                    max_lines=18,
                    value=(
                        "Olá! Este é um teste local de conversão de texto em fala em 2026, "
                        "rodando offline com Coqui XTTS-v2."
                    ),
                    placeholder="Cole aqui seu texto (um ou vários parágrafos)...",
                )

                modo_voz = gr.Radio(
                    label="Origem da voz",
                    choices=[MODO_UPLOAD, MODO_PASTA, MODO_NATIVO],
                    value=modo_inicial,
                )

                with gr.Group(visible=(modo_inicial == MODO_UPLOAD)) as grupo_upload:
                    voz_upload = gr.Audio(
                        label="Áudio de Referência (6 a 15 segundos, sem ruído)",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )

                with gr.Group(visible=(modo_inicial == MODO_PASTA)) as grupo_pasta:
                    voz_pasta = gr.Dropdown(
                        label="Áudio salvo em vozes_referencia/",
                        choices=vozes_locais,
                        value=vozes_locais[0] if vozes_locais else None,
                        allow_custom_value=False,
                    )
                    btn_atualizar_pasta = gr.Button(
                        "Atualizar pasta vozes_referencia/",
                        size="sm",
                    )

                with gr.Group(visible=(modo_inicial == MODO_NATIVO)) as grupo_nativo:
                    voz_nativa = gr.Dropdown(
                        label="Voz nativa embutida do XTTS-v2",
                        choices=vozes_nativas,
                        value=vozes_nativas[0] if vozes_nativas else None,
                        allow_custom_value=False,
                    )

                with gr.Row():
                    velocidade_slider = gr.Slider(
                        minimum=0.5,
                        maximum=2.0,
                        value=1.0,
                        step=0.05,
                        label="Velocidade da Fala",
                    )

                with gr.Row():
                    converter_numeros = gr.Checkbox(
                        label="Converter números e moedas (R$) por extenso",
                        value=True,
                    )
                    dividir_sentencas = gr.Checkbox(
                        label=f"Dividir em sentenças/orações (≤ {MAX_CHARS_SEGMENTO_PT} chars)",
                        value=True,
                    )
                usar_cache_sentencas = gr.Checkbox(
                    label="Usar cache inteligente de sentenças (acelera edições em textos longos)",
                    value=True,
                )

                with gr.Row():
                    btn_gerar = gr.Button("Gerar Áudio", variant="primary", scale=3)
                    btn_cancelar = gr.Button("Cancelar", variant="stop", scale=1)

            with gr.Column(scale=2):
                progresso_output = gr.HTML(value=renderizar_painel_idle())
                audio_output = gr.Audio(
                    label="Áudio Gerado (.wav)",
                    type="filepath",
                )
                previa_output = gr.Audio(
                    label="Prévia Parcial (parágrafos já concluídos)",
                    type="filepath",
                    visible=False,
                )
                metricas_output = gr.Markdown(
                    "Clique em **Gerar Áudio** para sintetizar e ver as métricas de tempo/RTF."
                )

        modo_voz.change(
            fn=alternar_modo_voz,
            inputs=[modo_voz],
            outputs=[grupo_upload, grupo_pasta, grupo_nativo],
        )

        btn_atualizar_pasta.click(
            fn=atualizar_vozes_pasta,
            inputs=[],
            outputs=[voz_pasta],
        )

        btn_gerar.click(
            fn=gerar_audio,
            inputs=[
                texto_input,
                modo_voz,
                voz_upload,
                voz_pasta,
                voz_nativa,
                velocidade_slider,
                converter_numeros,
                dividir_sentencas,
                usar_cache_sentencas,
            ],
            outputs=[progresso_output, audio_output, previa_output, metricas_output],
        )

        btn_cancelar.click(
            fn=cancelar_sintese,
            inputs=[],
            outputs=[],
        )

    return interface
