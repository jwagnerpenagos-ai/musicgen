# 🎸 MusicGen: música a partir de texto

Genera fragmentos de música a partir de una descripción en lenguaje natural usando [`facebook/musicgen-small`](https://huggingface.co/facebook/musicgen-small) con la librería `transformers` de Hugging Face. Corre en CPU.

## Cómo funciona

1. El *processor* tokeniza el prompt de texto.
2. MusicGen genera tokens de audio de forma autoregresiva (≈50 tokens por segundo de audio).
3. El codificador de audio (EnCodec) convierte esos tokens en una onda que se guarda como `.wav`.

## Requisitos

- Python 3.12 o superior
- [uv](https://docs.astral.sh/uv/)

## Uso

```bash
uv sync
uv run musicgen
```

La primera ejecución descarga el modelo. El resultado se guarda como `musica2.wav`.

## Parámetros

| Parámetro | Valor | Qué controla |
|---|---|---|
| `max_new_tokens` | 3000 | Duración del audio (más tokens, más segundos) |
| `guidance_scale` | 3.0 | Qué tanto se ciñe al prompt |
| `do_sample` | `True` | Muestreo aleatorio: cada ejecución suena distinta |

## Ejemplo

**Prompt:**

```text
Energetic modern rock song, 140 BPM, driving distorted electric guitars with crunchy power chords,
punchy live drums, deep groovy bass line, anthemic singalong chorus, explosive guitar solo,
stadium rock atmosphere, high energy, key of E minor
```

Resultados: [`musica.wav`](musica.wav) y [`musica2.wav`](musica2.wav).

## Tecnologías

Python · PyTorch · Hugging Face Transformers · SciPy
