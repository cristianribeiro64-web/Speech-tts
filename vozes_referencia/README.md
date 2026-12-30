# Vozes de Referência (`vozes_referencia/`)

Coloque nesta pasta arquivos de áudio (`.wav`, `.mp3`, `.flac`, `.ogg` ou `.m4a`) para reutilizá-los rapidamente no modo **"Voz da Pasta (`vozes_referencia/`)"** da interface web.

Os arquivos de áudio colocados aqui são **ignorados automaticamente pelo Git** (via `.gitignore`).

## Boas práticas para clonagem de voz

- **Duração ideal:** 6 a 15 segundos de fala contínua (mínimo exigido: 3s).
- **Qualidade:** gravação limpa, sem música de fundo, eco ou ruído de ventilador.
- **Formato recomendado:** `.wav` mono em **22050 Hz** ou **24000 Hz**.
- Para gerar uma amostra inicial sintética automaticamente, execute `./run.sh --smoke-test`.
