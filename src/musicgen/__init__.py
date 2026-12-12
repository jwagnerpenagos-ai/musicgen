import torch
from scipy.io.wavfile import write
from transformers import AutoProcessor, MusicgenForConditionalGeneration

MODEL_ID = "facebook/musicgen-small"
DEVICE = "cpu"

PROMPT="Energetic modern rock song, 140 BPM, driving distorted electric guitars with crunchy power chords, punchy live drums with heavy snare and crash cymbals, deep groovy bass line, raw powerful male vocals with gritty tone, anthemic singalong chorus, explosive guitar solo in the bridge, stadium rock atmosphere, high energy, polished studio production, key of E minor"


def main() -> None:
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = MusicgenForConditionalGeneration.from_pretrained(MODEL_ID)

    model = model.to(DEVICE)
    model.eval()

    print("Preparando prompt...")

    inputs = processor(text=[PROMPT],padding=True,return_tensors="pt").to(DEVICE)

    print("Generando musica ...")

    with torch.inference_mode():
        audio = model.generate(
            **inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=3000 # ~50 tokens ≈ 1 s de audio
        )
    sample_rate = model.config.audio_encoder.sampling_rate
    waveform = audio[0,0].cpu().float().numpy()

    write("musica2.wav", sample_rate, waveform)
    print("Musica generada")


if __name__ == "__main__":
    main()
