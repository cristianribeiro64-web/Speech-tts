"""Testes unitários rápidos (sem carregar pesos do modelo XTTS-v2)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tts_ptbr.audio_post import (
    carregar_segmento_cache,
    chave_cache_segmento,
    montar_audio_com_pausas,
    pos_processar_segmento_wav,
    salvar_segmento_cache,
)
from tts_ptbr.models import ProgressSnapshot, SegmentoTexto
from tts_ptbr.text_processing import (
    limpar_texto_longo_ptbr,
    preparar_segmentos_ptbr,
    sanitizar_segmento_xtts_ptbr,
)

TEXTO_LONGO_EXEMPLO = """A Inteligência Policial como Antídoto ao Crime OrganizadoA sofisticação das organizações criminosas contemporâneas impôs à segurança pública um desafio que transcende o policiamento ostensivo tradicional. Diante de redes ilícitas estruturadas, dotadas de capilaridade financeira e capacidade adaptativa, a resposta estatal precisa abandonar o caráter meramente reativo. Nesse contexto, o fortalecimento da atividade de inteligência policial militar e a qualificação da primeira resposta configuram pilares indispensáveis para desarticular o crime organizado e preservar a ordem democrática.

Sob essa ótica, a atuação orientada por inteligência constitui o principal mecanismo para antecipar dinâmicas delitivas e elevar o custo do crime. Conforme observa Wilson Rocha de Almeida Neto, a atividade de inteligência tornou-se um instrumento essencial do Estado para a defesa das instituições democráticas frente à expansão criminal. Ao transformar dados brutos em conhecimento acionável — mapeando lideranças, rotas logísticas e padrões de governança criminosa —, a Polícia Militar direciona seu efetivo de forma cirúrgica. Essa racionalização evita o desperdício de recursos operacionais e potencializa o impacto preventivo das operações desencadeadas.

Paralelamente, a eficácia do enfrentamento depende da articulação entre o planejamento estratégico e a capacidade tática de primeira resposta. O crime organizado frequentemente explora vulnerabilidades territoriais e lacunas de pronta intervenção para consolidar domínio local e intimidar a população. Quando o policial militar dispõe de doutrina atualizada, treinamento contínuo e equipamentos adequados, o tempo-resposta é reduzido e a contenção de incidentes de alta complexidade ocorre com maior precisão técnica e menor risco colateral. Além disso, a integração informacional com demais órgãos do sistema de justiça criminal impede que as ações policiais se restrinjam a prisões isoladas, atingindo a estrutura econômica das facções.

Infere-se, portanto, que o combate efetivo às organizações criminosas exige a convergência entre inteligência qualificada e prontidão operacional. Ao consolidar uma polícia orientada por conhecimento, a Corporação neutraliza ameaças complexas antes que se traduzam em instabilidade social, reafirmando seu compromisso constitucional de proteger a sociedade mineira com eficiência e rigor técnico."""


class TestTextProcessing(unittest.TestCase):
    def test_segmentacao_texto_longo_e_limites(self) -> None:
        limpo = limpar_texto_longo_ptbr(TEXTO_LONGO_EXEMPLO, converter_numeros=True)
        segs = preparar_segmentos_ptbr(None, limpo, dividir_sentencas=True)
        self.assertEqual(len(segs), 17)
        self.assertTrue(all(len(s.texto) <= 200 for s in segs))
        self.assertTrue(all("." not in s.texto for s in segs))
        self.assertEqual(segs[0].texto, "A Inteligência Policial como Antídoto ao Crime Organizado")
        self.assertTrue(segs[1].texto.startswith("A sofisticação"))
        self.assertEqual({s.tipo_pausa for s in segs}, {"clause", "sentence", "paragraph"})

    def test_anti_ponto_casos_extremos(self) -> None:
        casos = [
            ("Teste...", True, True),
            ("Art. 5º, inc. II, n.º 20 e Dra. Ana...", True, True),
            ("Cel. Silva e Ten. Souza da P.M. atuaram.", True, True),
            ("Olá. Tudo bem.", True, False),
            ("Como vai...?", True, True),
            ("Atenção! Parou...", True, True),
            ("Valor 1.500 e taxa 3.14.", False, True),
        ]
        for texto, conv, div in casos:
            limpo = limpar_texto_longo_ptbr(texto, converter_numeros=conv)
            segs = preparar_segmentos_ptbr(None, limpo, dividir_sentencas=div)
            self.assertTrue(segs, f"Sem segmentos para: {texto!r}")
            for seg in segs:
                self.assertNotIn(".", seg.texto, f"Ponto residual em {texto!r}: {seg.texto!r}")
                self.assertNotIn(".", sanitizar_segmento_xtts_ptbr(seg.texto))

        segs_perg = preparar_segmentos_ptbr(
            None, limpar_texto_longo_ptbr("Como vai...?", True), dividir_sentencas=True
        )
        self.assertTrue(segs_perg[-1].texto.endswith("?"))

        segs_excl = preparar_segmentos_ptbr(
            None, limpar_texto_longo_ptbr("Atenção! Parou...", True), dividir_sentencas=True
        )
        self.assertTrue(segs_excl[0].texto.endswith("!"))

    def test_moeda_brl_e_numeros(self) -> None:
        self.assertEqual(
            limpar_texto_longo_ptbr("O custo foi R$ 1.500,50.", True),
            "O custo foi mil e quinhentos reais e cinquenta centavos.",
        )
        self.assertEqual(
            limpar_texto_longo_ptbr("O custo foi R$ 500.", True),
            "O custo foi quinhentos reais.",
        )


class TestAudioPost(unittest.TestCase):
    def test_trim_e_fade_anti_clique(self) -> None:
        sr = 24000
        sinal = np.concatenate(
            [
                np.zeros(sr // 2, dtype=np.float32),
                np.full(sr // 4, 0.5, dtype=np.float32),
                np.zeros(sr // 2, dtype=np.float32),
            ]
        )
        processado = pos_processar_segmento_wav(sinal, sr)
        # Deve encurtar o silêncio morto das extremidades e iniciar/terminar em zero (fade).
        self.assertLess(processado.size, sinal.size)
        self.assertAlmostEqual(float(processado[0]), 0.0, places=5)
        self.assertAlmostEqual(float(processado[-1]), 0.0, places=5)

    def test_pausas_hierarquicas(self) -> None:
        sr = 24000
        segs = [
            SegmentoTexto(1, 1, "Primeira oração", "clause", False),
            SegmentoTexto(2, 1, "Fim do parágrafo", "paragraph", True),
        ]
        tom = np.full(1000, 0.25, dtype=np.float32)
        final = montar_audio_com_pausas(segs, [tom, tom], sr)
        # 2 segmentos (1000 cada) + pausa clause (0.17s) + pausa final (0.25s)
        esperado = 2000 + int(0.17 * sr) + int(0.25 * sr)
        self.assertEqual(final.size, esperado)

    def test_cache_float32_roundtrip(self) -> None:
        sr = 24000
        amostra = np.linspace(-0.4, 0.4, 2400, dtype=np.float32)
        chave = chave_cache_segmento("voice_test", 1.0, "Olá mundo")
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            salvar_segmento_cache(chave, amostra, sr, cache_dir=cache_dir)
            carregado = carregar_segmento_cache(chave, cache_dir=cache_dir)
            self.assertIsNotNone(carregado)
            np.testing.assert_allclose(carregado, amostra, atol=1e-6)


class TestUiHtmlSafety(unittest.TestCase):
    def test_painel_progresso_escapa_html(self) -> None:
        try:
            from tts_ptbr.ui import renderizar_painel_progresso
        except ModuleNotFoundError:
            self.skipTest("gradio/torch não instalados neste interpretador")

        snap = ProgressSnapshot(
            status="running",
            porcentagem=42.5,
            etapa_atual=3,
            titulo_etapa="<script>alert(1)</script>",
            detalhe_subetapa="<b>injeção</b>",
        )
        rendered = renderizar_painel_progresso(snap)
        self.assertNotIn("<script>alert(1)</script>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertIn("42.5%", rendered)


if __name__ == "__main__":
    unittest.main()
