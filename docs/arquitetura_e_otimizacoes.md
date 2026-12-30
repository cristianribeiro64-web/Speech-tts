# Arquitetura e Otimizações (Lossless)

Este documento detalha a arquitetura modular do projeto, as otimizações de desempenho aplicadas para execução em CPU (100% lossless, `float32`) e as correções específicas para síntese de textos longos em **Português do Brasil (PT-BR)** com o **Coqui XTTS-v2**.

---

## 1. Arquitetura Modular

```mermaid
flowchart LR
    CLI["app.py / cli.py"] --> UI["ui.py (Gradio 6.x)"]
    CLI --> ENG["engine.py (XTTS-v2)"]
    UI --> ENG
    ENG --> CFG["config.py"]
    ENG --> TXT["text_processing.py"]
    ENG --> AUD["audio_post.py"]
    ENG --> MOD["models.py"]
    UI --> MOD
    UI --> TXT
    TXT --> MOD
    AUD --> MOD
```

| Módulo | Responsabilidade |
| :--- | :--- |
| `src/tts_ptbr/config.py` | Diretórios, constantes, descoberta/afinidade de núcleos físicos e configuração de variáveis de ambiente antes de `import torch`. |
| `src/tts_ptbr/models.py` | Estruturas de dados (`SegmentoTexto`, `SentenceStatus`, `ProgressSnapshot`, `SynthesisResult`) e exceção `SynthesisCancelledError`. |
| `src/tts_ptbr/text_processing.py` | Pré-processamento PT-BR (colagens de PDF, travessões, `R$`, números), expansão de abreviações, segmentação `≤ 200 chars` e sanitização anti-`"ponto"`. Sem dependência de PyTorch/Gradio para permitir testes instantâneos. |
| `src/tts_ptbr/audio_post.py` | Trim suave de silêncio nas pontas, fade cosseno anti-clique (`10 ms`), pausas hierárquicas, cache `float32` lossless por segmento e leitura/hash de áudios de referência. |
| `src/tts_ptbr/engine.py` | Singleton do modelo XTTS-v2, afinidade CPU + `flush_denormal`, cache de latentes de voz em memória, GPT single-pass (`get_generator`), prévia parcial por parágrafo e cancelamento cooperativo. |
| `src/tts_ptbr/ui.py` | Painel HTML de progresso em tempo real (com `html.escape`), barra nativa `gr.Progress`, player de prévia parcial e construção da interface Gradio 6.x. |
| `src/tts_ptbr/cli.py` | Parser de argumentos (`--host`, `--port`, `--smoke-test`) e validação ponta a ponta. |

---

## 2. Otimizações de Desempenho em CPU (Sem Perda de Qualidade)

Medições obtidas em **AMD Ryzen 5 PRO 4655GE** (Zen 2 Renoir, 6 núcleos físicos / 12 threads divididos em 2 CCXs de 3 cores + 4 MiB L3 cada, sem GPU CUDA):

### A. Afinidade nos núcleos físicos + `torch.set_flush_denormal(True)`
| Configuração | Taxa GPT (`tok/s`) | Observação |
| :--- | :---: | :--- |
| 12 threads (com SMT) | `1,5 tok/s` | Severa contenção de FPU e cache L3 |
| 6 threads sem afinidade fixa | `3,3 tok/s` | Kernel agendava threads em irmãos SMT |
| **6 cores físicos fixados + `flush_denormal(True)`** | **`4,42 tok/s`** | **+34% de ganho direto sem alterar pesos** |

### B. GPT Single-Pass (`get_generator` com hidden states)
O método padrão `XTTS.inference` executa a geração autoregressiva `gpt.generate(...)` e em seguida roda um **segundo passe completo `gpt.forward(..., return_latent=True)`** apenas para recuperar os latentes enviados ao HiFi-GAN.

Ao capturar os latentes diretamente via `xtts.gpt.get_generator(..., output_hidden_states=True)`:
- Formato idêntico: `(1, N, 1024)`.
- Diferença máxima medida: **`max_abs_diff = 2.29e-5`** (arredondamento `float32` GEMV vs. GEMM, SNR > 90 dB).
- Economia de **`~2,3s–3,5s` por segmento** (~35–45s a menos em textos de 4 parágrafos / 17 segmentos).
- Permite emitir progresso token a token e checar cancelamento em cada passo.

### C. Cache lossless em duas camadas + Prévia por parágrafo
1. **Cache de voz em memória (`SHA-256`):** reaproveita `gpt_conditioning_latents` e `speaker_embedding` da referência sem recalcular.
2. **Cache persistente de segmentos (`saidas/.cache_sentencas/`):** salva WAVs `float32` (chave `v3|` com modelo, voz, velocidade e texto sanitizado) com podagem automática em `300` arquivos. Editar uma frase em um texto longo reaproveita todo o restante em `<0,01s`.
3. **Prévia parcial por parágrafo (`saidas/previa_parcial.wav`):** permite começar a ouvir assim que o primeiro parágrafo termina, reduzindo o *Time-To-First-Audio*.

### D. Opções analisadas e descartadas
- **Quantização `INT8` / `BF16` em CPU:** Zen 2 não possui `AVX-512 BF16` (`bf16` emulado é mais lento que `float32` MKL), e `INT8` no GPT acústico degrada timbre, sibilantes e entonação.
- **Greedy decoding (`do_sample=False`) ou redução de `gpt_cond_len`:** reduz naturalidade da prosódia e fidelidade do timbre clonado sem ganho relevante nas camadas lineares.
- **Paralelizar GPT e HiFi-GAN concorrentemente:** disputa banda de memória RAM/cache L3 com o GPT (~85% do tempo total).

---

## 3. Pipeline Linguístico PT-BR

1. **Limite nativo de `203` caracteres (`char_limits["pt"]`):** sentenças maiores disparam truncamento/aceleração artificial no XTTS-v2. A função `subdividir_sentenca_longa_ptbr` corta recursivamente próximo ao meio (`<= 200 chars`) priorizando `;`, `:`, `,` e conectivos sintáticos naturais.
2. **Correção de artefatos de cópia (PDF/editor):** separa título/parágrafo colados (ex.: `"Crime OrganizadoA sofisticação"` → título + novo parágrafo), normaliza travessões (`" —, "` → `", "`) e converte moeda `R$` (`num2words(valor, to="currency", lang="pt_BR")`).
3. **Pausas hierárquicas + anti-clique:** trim preservando `25 ms` naturais nas extremidades, fade cosseno de `10 ms` e pausas distintas de `0,17s` (oração), `0,38s` (sentença), `0,70s` (parágrafo) e `0,25s` (final).
4. **Correção anti-`"ponto"` (Coqui TTS Issue #2952):** no XTTS-v2 em português, o caractere literal `.` no fim da frase ou em abreviações/reticências pode ser vocalizado como `"ponto"` ou `"ponto, ponto"`. O pipeline:
   - expande abreviações comuns, jurídicas e militares (`art.`, `inc.`, `n.º`, `pág.`, `prof.`, `dr.`, `dra.`, `sr.`, `sra.`, `cel.`, `ten.`, `cap.`, `sgt.`, `maj.`, `gen.`, etc.);
   - remove pontos de iniciais/siglas (`P.M.` → `P M`);
   - remove pontuação terminal não-expressiva mantendo **`?`** e **`!`** e garantindo o invariante `"." not in segment` antes do tokenizador BPE.
