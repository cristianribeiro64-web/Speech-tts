# Plano de Implementação: Aplicação Local de Text-to-Speech (PT-BR)

Este documento detalha a arquitetura, os requisitos e o passo a passo técnico para implementar uma aplicação local de conversão de texto em fala (TTS) em Português do Brasil, utilizando modelos de código aberto (**Coqui XTTS-v2** ou **F5-TTS**) com interface web local via **Gradio**.

---

## 1. Comparativo Técnico dos Motores

| Característica | Coqui XTTS-v2 | F5-TTS (Checkpoint PT-BR) |
| :--- | :--- | :--- |
| **Suporte a PT-BR** | Nativo (suporta 17 idiomas, incluindo PT-BR) | Via checkpoints ajustados pela comunidade (ex: `firstpixel/F5-TTS-pt-br`) |
| **Clonagem de Voz** | Excelente com 6 a 10 segundos de áudio limpo | Excelente com 5 a 15 segundos de áudio + transcrição exata |
| **Qualidade e Prosódia** | Muito natural, boa entonação e pontuação | Extremamente fluido, ritmo humano e baixa taxa de artefatos |
| **Consumo de VRAM (GPU)** | ~3 GB a 4 GB de VRAM | ~4 GB a 6 GB de VRAM |
| **Execução em CPU** | Possível (lento: ~10x a 15x o tempo do áudio) | Possível (muito lento; GPU altamente recomendada) |
| **Versão do Python** | Python 3.9 a 3.11 (incompatível com 3.12+) | Python 3.10 ou 3.11 |

---

## 2. Pré-requisitos de Sistema e Hardware

* **Sistema Operacional:** Windows 10/11, Linux (Ubuntu 20.04+) ou macOS (Apple Silicon M1/M2/M3).
* **Hardware Recomendado:**
  * **GPU:** NVIDIA com suporte a CUDA (mínimo 4 GB de VRAM, ex: GTX 1650, RTX 3060 ou superior).
  * **Memória RAM:** Mínimo 16 GB.
  * **Armazenamento:** ~10 GB livres para ambientes virtuais e pesos dos modelos.
* **Dependências Globais:**
  * Git instalado no sistema.
  * FFmpeg instalado e adicionado ao `PATH` do sistema (essencial para manipulação de arquivos `.wav` e `.mp3`).

---

## 3. Fases de Implementação

### Fase 1: Preparação do Ambiente Base
1. **Instalar o FFmpeg:**
   * **Windows (via Winget):** `winget install Gyan.FFmpeg`
   * **Linux (Ubuntu/Debian):** `sudo apt update && sudo apt install ffmpeg`
2. **Criar a estrutura de diretórios do projeto:**
   ```bash
   mkdir tts-local-ptbr
   cd tts-local-ptbr
   mkdir vozes_referencia saidas
   ```

---

### Fase 2A: Implementação com Coqui XTTS-v2 (Recomendado pela facilidade)

#### Passo 1: Criar ambiente virtual Python (3.10 ou 3.11)
```bash
python -m venv venv_xtts
# Ativar no Windows:
venv_xtts\Scripts\activate
# Ativar no Linux/macOS:
source venv_xtts/bin/activate
```

#### Passo 2: Instalar PyTorch com suporte a CUDA e dependências
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install TTS gradio
```
*(Nota: Caso não possua placa NVIDIA, instale a versão padrão com `pip install torch torchaudio TTS gradio`).*

#### Passo 3: Criar o script da aplicação (`app_xtts.py`)
Salve o código abaixo na raiz do projeto. Ele carrega o modelo XTTS-v2 e cria uma interface web local:

```python
import os
import torch
import gradio as gr
from TTS.api import TTS

# Detecta GPU automaticamente
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Carregando XTTS-v2 no dispositivo: {device}")

# Inicializa o modelo (faz o download automático na primeira execução)
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

def gerar_audio(texto, arquivo_voz, velocidade):
    if not texto.strip():
        return None
    if arquivo_voz is None:
        raise gr.Error("Por favor, envie um áudio de referência (.wav ou .mp3) de 6 a 15 segundos.")
    
    caminho_saida = os.path.join("saidas", "resultado_xtts.wav")
    
    tts.tts_to_file(
        text=texto,
        speaker_wav=arquivo_voz,
        language="pt",
        speed=velocidade,
        file_path=caminho_saida
    )
    return caminho_saida

with gr.Blocks(title="TTS Local PT-BR - XTTS-v2") as interface:
    gr.Markdown("# Gerador de Voz Local (Português - Brasil)")
    gr.Markdown("Insira o texto e forneça um pequeno áudio de referência para clonar o timbre.")
    
    with gr.Row():
        with gr.Column():
            texto_input = gr.Textbox(
                label="Texto para sintetizar",
                lines=5,
                placeholder="Digite aqui o texto em português..."
            )
            voz_input = gr.Audio(
                label="Áudio de Referência (6 a 15 segundos sem ruído)",
                type="filepath"
            )
            velocidade_slider = gr.Slider(
                minimum=0.5, maximum=2.0, value=1.0, step=0.1, label="Velocidade da Fala"
            )
            btn_gerar = gr.Button("Gerar Áudio", variant="primary")
            
        with gr.Column():
            audio_output = gr.Audio(label="Áudio Gerado", type="filepath")
            
    btn_gerar.click(
        fn=gerar_audio,
        inputs=[texto_input, voz_input, velocidade_slider],
        outputs=audio_output
    )

if __name__ == "__main__":
    interface.launch(server_name="127.0.0.1", server_port=7860)
```

#### Passo 4: Executar a aplicação
```bash
python app_xtts.py
```
Acesse no navegador: `http://127.0.0.1:7860`.

---

### Fase 2B: Implementação Alternativa com F5-TTS (PT-BR)

O F5-TTS oferece prosódia superior, mas exige o download manual de pesos treinados em português pela comunidade (como `firstpixel/F5-TTS-pt-br` ou `ModelsLab/F5-tts-brazilian`) e o texto exato correspondente ao áudio de referência.

#### Passo 1: Clonar repositório e instalar dependências
```bash
python -m venv venv_f5
# Ativar ambiente virtual (Windows/Linux)
git clone https://github.com/SWivid/F5-TTS.git
cd F5-TTS
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

#### Passo 2: Baixar os pesos em Português (PT-BR)
Utilize o utilitário da Hugging Face para baixar o checkpoint treinado em português:
```bash
pip install huggingface_hub
huggingface-cli download firstpixel/F5-TTS-pt-br pt-br/model_last.safetensors --local-dir ./ckpts_ptbr
```

#### Passo 3: Iniciar a interface nativa do F5-TTS
O próprio repositório já conta com uma interface Gradio pronta para uso:
```bash
python src/f5_tts/infer/infer_gradio.py --ckpt_file ./ckpts_ptbr/pt-br/model_last.safetensors
```
*Nota de uso no F5-TTS:* Para melhores resultados em português, escreva números por extenso (ex: "vinte e cinco" em vez de "25") e preencha corretamente o campo de transcrição do áudio de referência.

---

## 4. Boas Práticas para Áudios de Referência

Para obter resultados semelhantes aos serviços comerciais (como Maestra AI ou SpeechGen):
1. **Duração Ideal:** Entre **6 e 12 segundos** de fala contínua.
2. **Qualidade:** Utilize gravações limpas, sem música de fundo, eco ou ruído de ventilador.
3. **Formato:** Prefira arquivos `.wav` mono em **22050 Hz** ou **24000 Hz**.
4. **Pontuação:** Use vírgulas, pontos finais e pontos de interrogação adequadamente no texto de entrada, pois os modelos usam a pontuação para calcular pausas e entonação.

---

## 5. Cronograma Estimado de Execução

| Etapa | Atividade | Tempo Estimado |
| :--- | :--- | :--- |
| **1. Preparação** | Instalação de Python, Git, FFmpeg e drivers CUDA | 20 a 30 min |
| **2. Ambiente** | Criação do `venv` e instalação do PyTorch + bibliotecas | 15 a 20 min |
| **3. Download** | Baixar pesos do modelo (~2 GB a 5 GB) | 5 a 15 min |
| **4. Testes** | Configuração do script, coleta de amostras de voz e ajustes | 15 min |
| **Total** | **Aplicação 100% funcional offline** | **~1 hora** |
