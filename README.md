# TTS Local PT-BR — Coqui XTTS-v2

Aplicação local e offline de conversão de texto em fala (**Text-to-Speech**) em **Português do Brasil**, baseada em **Coqui XTTS-v2** (`coqui-tts`) com interface web **Gradio 6.x**.

Projetada para funcionar bem tanto em **CPU** (com otimizações 100% *lossless* para textos longos) quanto em **GPU NVIDIA (CUDA)**.

---

## Principais Recursos

- **Três modos de voz na interface:**
  1. **Clonar Voz (Upload / Microfone):** envie ou grave de 6 a 15s de áudio limpo.
  2. **Voz da Pasta (`vozes_referencia/`):** reutilize rapidamente arquivos salvos localmente.
  3. **Voz Nativa XTTS-v2:** teste imediatamente sem precisar de áudio de referência.
- **Painel de progresso em tempo real:**
  - Porcentagem contínua (`0%` → `100%`) atualizada token a token no GPT e na etapa do HiFi-GAN.
  - Checklist das 4 etapas do pipeline, progresso por segmento/parágrafo, velocidade (`tok/s`), tempo decorrido, estimativa de tempo restante (**ETA**) e botão **Cancelar**.
- **Otimizado para textos longos (100% *lossless*, `float32`):**
  - **GPT single-pass (`get_generator`):** captura os latentes direto na geração, eliminando o 2º passe completo do GPT (~35–45s economizados em textos de 4 parágrafos).
  - **Afinidade em núcleos físicos + `flush_denormal`:** elimina contenção SMT em CPUs multi-thread (+34% de ganho medido em AMD Ryzen 5 PRO 4655GE).
  - **Segmentação prosódica (`≤ 200 chars`):** respeita o limite interno do XTTS-v2 para português (`203 chars`), evitando truncamentos.
  - **Pausas hierárquicas e fade anti-clique (`10 ms`):** `0,17s` (oração), `0,38s` (sentença) e `0,70s` (parágrafo).
  - **Cache em duas camadas:** latentes de voz em memória + WAVs `float32` por segmento em `saidas/.cache_sentencas/`.
  - **Prévia parcial por parágrafo:** ouça os parágrafos já prontos enquanto o restante continua gerando.
- **Correções linguísticas para PT-BR:**
  - Sanitização **anti-`"ponto"`** (evita o bug conhecido do XTTS-v2 em português vocalizar `"ponto"` ou `"ponto, ponto"`).
  - Expansão de abreviações jurídicas/militares/comuns, iniciais (`P.M.`), reticências (`...`), moeda brasileira (`R$`) e números por extenso (`num2words`).

Para benchmarks detalhados e decisões técnicas, veja [docs/arquitetura_e_otimizacoes.md](docs/arquitetura_e_otimizacoes.md).

---

## Pré-requisitos

- **Python:** 3.11 a 3.13 (recomendado **3.12**; Python 3.14 ainda não possui todas as wheels compiladas).
- **FFmpeg** instalado no sistema (necessário para manipulação de `.mp3`, `.m4a`, etc.).
- **RAM:** 16 GB recomendados (~2–4 GB usados pelo XTTS-v2).
- **Disco:** ~6 GB livres (ambiente virtual + pesos de ~1,88 GB baixados na primeira execução).
- **Opcional:** GPU NVIDIA com suporte a CUDA para aceleração 10×+.

---

## Instalação Rápida

```bash
# 1. Clone o repositório
git clone git@github.com:cristianribeiro64-web/Speech-tts.git
cd Speech-tts

# 2. Crie o ambiente virtual (.venv) e instale dependências
#    Auto-detecta GPU NVIDIA (CUDA) ou CPU:
./setup_env.sh

# Ou force explicitamente:
./setup_env.sh --cpu
./setup_env.sh --cuda
```

> **Dica:** o script utiliza [`uv`](https://docs.astral.sh/uv/) automaticamente se estiver instalado (muito mais rápido) e faz *fallback* para `python3.12 -m venv`.

### Instalação manual (alternativa)

```bash
uv venv --python 3.12 .venv
# CPU (evita baixar ~3.5 GB de bibliotecas CUDA):
uv pip install --python .venv/bin/python torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cpu
# Dependências da aplicação + pacote local:
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
```

---

## Como Usar

```bash
./run.sh
```

Acesse no navegador: **`http://127.0.0.1:7860`**

Opções da linha de comando:

```bash
# Alterar host/porta
./run.sh --host 127.0.0.1 --port 7861

# Executar smoke test completo (download/carga, segmentação longa, anti-"ponto", clonagem e cache)
./run.sh --smoke-test

# Ver todas as opções
./run.sh --help
```

Variáveis de ambiente opcionais:
- `OMP_NUM_THREADS`: define manualmente o número de threads em CPU.
- `XTTS_DISABLE_AFFINITY=1`: desativa a fixação automática nos núcleos físicos.
- `TTS_PTBR_VOICES_DIR` / `TTS_PTBR_OUTPUT_DIR`: sobrescrevem as pastas padrão `vozes_referencia/` e `saidas/`.

---

## Estrutura do Repositório

```text
.
├── app.py                        # Ponto de entrada Python
├── run.sh                        # Launcher da aplicação
├── setup_env.sh                  # Script de setup CPU/CUDA (.venv)
├── pyproject.toml                # Metadados do pacote e script CLI
├── requirements.txt              # Dependências Python
├── LICENSE                       # Licença MIT (código) + aviso CPML (pesos)
├── src/tts_ptbr/
│   ├── config.py                 # Paths, constantes e afinidade CPU
│   ├── models.py                 # Dataclasses e exceções
│   ├── text_processing.py        # Pré-processamento PT-BR, segmentação e anti-"ponto"
│   ├── audio_post.py             # Pausas hierárquicas, fade e cache float32
│   ├── engine.py                 # Motor XTTS-v2 single-pass e prévia por parágrafo
│   ├── ui.py                     # Interface Gradio 6.x e painel HTML de progresso
│   └── cli.py                    # CLI e smoke test ponta a ponta
├── tests/
│   └── test_text_and_audio.py    # Testes unitários rápidos (sem carregar pesos)
├── docs/
│   ├── arquitetura_e_otimizacoes.md
│   └── plano_implementacao_original.md
├── vozes_referencia/             # Áudios de referência locais (ignorados no Git)
└── saidas/                       # WAVs gerados e cache local (ignorados no Git)
```

---

## Testes Unitários

Os testes unitários rodam em menos de 1 segundo (não carregam os pesos do XTTS-v2):

```bash
./.venv/bin/python -m unittest discover -s tests -v
```

---

## Licenças

- **Código-fonte deste repositório:** [MIT License](LICENSE).
- **Pesos do modelo Coqui XTTS-v2:** baixados automaticamente em tempo de execução e sujeitos à licença não-comercial **CPML** — https://tts-hub.github.io/cpml. O launcher define `COQUI_TOS_AGREED=1` por padrão para evitar bloqueio interativo no terminal.

