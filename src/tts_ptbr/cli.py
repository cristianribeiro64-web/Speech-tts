"""CLI e smoke test ponta a ponta do TTS Local PT-BR."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    CACHE_SENTENCAS_DIR,
    MODO_NATIVO,
    MODO_PASTA,
    SAIDAS_DIR,
    VOZES_DIR,
    inicializar_ambiente_runtime,
)

# Deve rodar antes de importar torch/TTS via engine ou ui.
inicializar_ambiente_runtime()


def validar_wav_smoke_test(caminho: Path, rotulo: str):
    """Valida existência, sample rate, duração e amplitude de um WAV gerado."""
    import numpy as np
    import soundfile as sf

    if not caminho.is_file():
        raise RuntimeError(f"[{rotulo}] Arquivo não foi gerado: {caminho}")
    info = sf.info(str(caminho))
    data, samplerate = sf.read(str(caminho), dtype="float32")
    pico = float(np.max(np.abs(data))) if data.size > 0 else 0.0
    print(
        f"[SMOKE] {rotulo}: {caminho} | sr={samplerate} Hz | "
        f"frames={info.frames} | duracao={info.duration:.2f}s | pico={pico:.4f}"
    )
    if samplerate != 24000:
        raise RuntimeError(f"[{rotulo}] Sample rate inesperado: {samplerate} (esperado 24000)")
    if info.frames <= 24000:
        raise RuntimeError(f"[{rotulo}] Áudio curto demais: {info.frames} frames")
    if pico <= 0.01:
        raise RuntimeError(f"[{rotulo}] Áudio silencioso (pico={pico:.4f})")
    return info


def validar_progresso_smoke_test(snapshots, rotulo: str) -> None:
    """Valida monotonicidade, cobertura de etapas e chegada em 100%."""
    pcts = [s.porcentagem for s in snapshots]
    etapas = {s.etapa_atual for s in snapshots if 1 <= s.etapa_atual <= 4}
    print(
        f"[SMOKE] Progresso ({rotulo}): {len(pcts)} eventos | "
        f"etapas={sorted(etapas)} | faixa={pcts[0]:.1f}% -> {pcts[-1]:.1f}%"
    )
    if len(pcts) < 5:
        raise RuntimeError(f"[{rotulo}] Poucos eventos de progresso: {len(pcts)}")
    if not all(a <= b for a, b in zip(pcts, pcts[1:])):
        raise RuntimeError(f"[{rotulo}] Porcentagem não-monotônica: {pcts}")
    if pcts[-1] != 100.0:
        raise RuntimeError(f"[{rotulo}] Progresso não chegou a 100%: {pcts[-1]}")
    if etapas != {1, 2, 3, 4}:
        raise RuntimeError(f"[{rotulo}] Etapas ausentes: {sorted(etapas)}")


def executar_smoke_test() -> int:
    """Valida segmentação longa, anti-'ponto', single-pass GPT, prévia, clonagem e cache."""
    from .audio_post import calcular_voice_id, chave_cache_segmento
    from .engine import executar_pipeline_sintese, get_tts, listar_vozes_nativas
    from .models import ProgressSnapshot
    from .text_processing import limpar_texto_longo_ptbr, preparar_segmentos_ptbr

    tts = get_tts()
    vozes_nativas = listar_vozes_nativas(tts)
    if not vozes_nativas:
        raise RuntimeError("Nenhuma voz nativa disponível no XTTS-v2.")
    speaker_teste = vozes_nativas[0]

    # 1. Valida segmentação no texto longo real de 4 parágrafos
    texto_longo_exemplo = """A Inteligência Policial como Antídoto ao Crime OrganizadoA sofisticação das organizações criminosas contemporâneas impôs à segurança pública um desafio que transcende o policiamento ostensivo tradicional. Diante de redes ilícitas estruturadas, dotadas de capilaridade financeira e capacidade adaptativa, a resposta estatal precisa abandonar o caráter meramente reativo. Nesse contexto, o fortalecimento da atividade de inteligência policial militar e a qualificação da primeira resposta configuram pilares indispensáveis para desarticular o crime organizado e preservar a ordem democrática.

Sob essa ótica, a atuação orientada por inteligência constitui o principal mecanismo para antecipar dinâmicas delitivas e elevar o custo do crime. Conforme observa Wilson Rocha de Almeida Neto, a atividade de inteligência tornou-se um instrumento essencial do Estado para a defesa das instituições democráticas frente à expansão criminal. Ao transformar dados brutos em conhecimento acionável — mapeando lideranças, rotas logísticas e padrões de governança criminosa —, a Polícia Militar direciona seu efetivo de forma cirúrgica. Essa racionalização evita o desperdício de recursos operacionais e potencializa o impacto preventivo das operações desencadeadas.

Paralelamente, a eficácia do enfrentamento depende da articulação entre o planejamento estratégico e a capacidade tática de primeira resposta. O crime organizado frequentemente explora vulnerabilidades territoriais e lacunas de pronta intervenção para consolidar domínio local e intimidar a população. Quando o policial militar dispõe de doutrina atualizada, treinamento contínuo e equipamentos adequados, o tempo-resposta é reduzido e a contenção de incidentes de alta complexidade ocorre com maior precisão técnica e menor risco colateral. Além disso, a integração informacional com demais órgãos do sistema de justiça criminal impede que as ações policiais se restrinjam a prisões isoladas, atingindo a estrutura econômica das facções.

Infere-se, portanto, que o combate efetivo às organizações criminosas exige a convergência entre inteligência qualificada e prontidão operacional. Ao consolidar uma polícia orientada por conhecimento, a Corporação neutraliza ameaças complexas antes que se traduzam em instabilidade social, reafirmando seu compromisso constitucional de proteger a sociedade mineira com eficiência e rigor técnico."""

    texto_limpo = limpar_texto_longo_ptbr(texto_longo_exemplo, converter_numeros=True)
    segs_usuario = preparar_segmentos_ptbr(tts, texto_limpo, dividir_sentencas=True)
    maior_len = max(len(s.texto) for s in segs_usuario)
    pausas_presentes = {s.tipo_pausa for s in segs_usuario}
    print(
        f"[SMOKE] Segmentação texto longo: {len(segs_usuario)} segmentos | "
        f"maior={maior_len} chars | pausas={sorted(pausas_presentes)}"
    )
    assert all(len(s.texto) <= 203 for s in segs_usuario), "Segmento excedeu 203 chars!"
    assert all("." not in s.texto for s in segs_usuario), "Ponto '.' residual encontrado!"
    assert segs_usuario[0].texto.endswith("Organizado"), f"Título não separado: {segs_usuario[0].texto}"
    assert "A sofisticação" in segs_usuario[1].texto, f"1ª frase incorreta: {segs_usuario[1].texto}"
    assert pausas_presentes == {"clause", "sentence", "paragraph"}

    # 1b. Valida casos extremos anti-"ponto": reticências, abreviações e perguntas
    for caso in [
        "Fim...",
        "Art. 5º, inc. II, n.º 10 e Cel. Silva.",
        "Como agir...?",
        "Teste... mais um ponto.",
    ]:
        segs_caso = preparar_segmentos_ptbr(
            tts, limpar_texto_longo_ptbr(caso, converter_numeros=True), dividir_sentencas=True
        )
        assert segs_caso and all("." not in s.texto for s in segs_caso), (
            f"Ponto residual em '{caso}': {[s.texto for s in segs_caso]}"
        )
    segs_perg = preparar_segmentos_ptbr(
        tts, limpar_texto_longo_ptbr("Como agir...?", converter_numeros=True), dividir_sentencas=True
    )
    assert segs_perg[0].texto.endswith("?"), f"Interrogação perdida: {segs_perg[0].texto}"

    # 2. Voz nativa multi-parágrafo (valida single-pass GPT + prévia parcial + progresso)
    amostra_ref = VOZES_DIR / "amostra_referencia_ptbr.wav"
    texto_ref = (
        "Olá! Este é o primeiro parágrafo de referência em português do Brasil.\n\n"
        "No segundo parágrafo validamos o modo single-pass e a prévia parcial."
    )
    snaps_ref: list[ProgressSnapshot] = []
    previas_ref: list[tuple[str, int, int]] = []
    res_ref = executar_pipeline_sintese(
        texto=texto_ref,
        modo_voz=MODO_NATIVO,
        arquivo_upload=None,
        voz_pasta=None,
        voz_nativa=speaker_teste,
        velocidade=1.0,
        converter_numeros=True,
        dividir_sentencas=True,
        caminho_saida=amostra_ref,
        usar_cache_sentencas=False,
        on_progress=snaps_ref.append,
        on_preview=lambda path, p, tot: previas_ref.append((path, p, tot)),
    )
    info_ref = validar_wav_smoke_test(amostra_ref, f"Voz nativa ({speaker_teste})")
    validar_progresso_smoke_test(snaps_ref, "Voz nativa multi-parágrafo")
    assert res_ref.previa_gerada and len(previas_ref) >= 1, "Prévia parcial não foi gerada!"

    # 3. Clonagem PT-BR (1ª execução: novo perfil + grava cache de sentenças)
    saida_clone = SAIDAS_DIR / "teste_clonagem_ptbr.wav"
    texto_clone = "Teste de clonagem concluído em 2026."
    chave_teste = chave_cache_segmento(
        calcular_voice_id(amostra_ref),
        1.0,
        limpar_texto_longo_ptbr(texto_clone, True).rstrip("."),
    )
    (CACHE_SENTENCAS_DIR / f"{chave_teste}.wav").unlink(missing_ok=True)

    snaps_clone: list[ProgressSnapshot] = []
    res_clone = executar_pipeline_sintese(
        texto=texto_clone,
        modo_voz=MODO_PASTA,
        arquivo_upload=None,
        voz_pasta=amostra_ref.name,
        voz_nativa=None,
        velocidade=1.0,
        converter_numeros=True,
        dividir_sentencas=True,
        caminho_saida=saida_clone,
        usar_cache_sentencas=True,
        on_progress=snaps_clone.append,
    )
    info_clone = validar_wav_smoke_test(saida_clone, "Clonagem PT-BR")
    validar_progresso_smoke_test(snaps_clone, "Clonagem PT-BR (novo cache)")
    assert not res_clone.usou_cache, "Esperava usou_cache=False na 1ª chamada."

    # 4. 2ª execução idêntica: confirma reuso de cache de voz E cache de sentenças
    saida_cache = SAIDAS_DIR / "teste_cache_ptbr.wav"
    snaps_cache: list[ProgressSnapshot] = []
    res_cache = executar_pipeline_sintese(
        texto=texto_clone,
        modo_voz=MODO_PASTA,
        arquivo_upload=None,
        voz_pasta=amostra_ref.name,
        voz_nativa=None,
        velocidade=1.0,
        converter_numeros=True,
        dividir_sentencas=True,
        caminho_saida=saida_cache,
        usar_cache_sentencas=True,
        on_progress=snaps_cache.append,
    )
    info_cache = validar_wav_smoke_test(saida_cache, "Clonagem PT-BR (cache)")
    validar_progresso_smoke_test(snaps_cache, "Clonagem PT-BR (reuso cache)")
    assert res_cache.usou_cache, "Esperava usou_cache=True na 2ª chamada."
    assert res_cache.segmentos_em_cache == res_cache.num_segmentos

    print(
        f"SMOKE_TEST_OK | segs_usuario={len(segs_usuario)} (max={maior_len}) | "
        f"ref={info_ref.duration:.2f}s ({res_ref.tempo_execucao:.2f}s, previas={len(previas_ref)}) | "
        f"clone={info_clone.duration:.2f}s ({res_clone.tempo_execucao:.2f}s) | "
        f"cache={info_cache.duration:.2f}s ({res_cache.tempo_execucao:.2f}s, hits={res_cache.segmentos_em_cache})"
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TTS Local PT-BR com Coqui XTTS-v2")
    parser.add_argument("--host", default="127.0.0.1", help="Endereço do servidor Gradio")
    parser.add_argument("--port", type=int, default=7860, help="Porta do servidor Gradio")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Executa validação de segmentação longa, anti-'ponto', single-pass GPT, prévia, clonagem e cache",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        return executar_smoke_test()

    from .ui import construir_interface

    interface = construir_interface()
    interface.launch(
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[str(SAIDAS_DIR), str(VOZES_DIR)],
    )
    return 0
