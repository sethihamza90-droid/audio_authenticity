# experimenting with different guitar style prompts to vary generated clips
# generated first batch of clips, comparing spectral content to GuitarSet recordings
# spectral differences visible — decided to train a classifier to quantify separability
# cleaned up generation pipeline, pinned transformers and accelerate versions
import torch
import soundfile as sf
import numpy as np
from transformers import MusicgenForConditionalGeneration, AutoProcessor
from pathlib import Path
import time

OUTPUT_DIR  = Path("audio/generated")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 32000
N_CLIPS     = 180
MAX_TOKENS  = 256   # ~5 seconds

PROMPTS = [
    "acoustic guitar chord progression, clean studio recording",
    "fingerpicked acoustic guitar, warm tone, natural recording",
    "electric guitar comping, jazz chords, clean tone",
    "acoustic guitar strumming, folk style, close mic",
    "classical guitar arpeggios, nylon string, studio quality",
    "acoustic guitar rhythm playing, country style, clean",
    "electric guitar clean chords, blues progression, warm",
    "acoustic guitar melodic picking, indie style, natural",
    "steel string guitar, open chords, singer-songwriter style",
    "guitar accompaniment, soft dynamics, ambient recording",
]


def generate_clips():
    print("Loading MusicGen model...")
    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    model = MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small", device_map="cuda"
    )
    model.eval()

    print(f"Generating {N_CLIPS} clips...\n")

    for i in range(N_CLIPS):
        out_path = OUTPUT_DIR / f"gen_{i:04d}.wav"
        if out_path.exists():
            print(f"  [{i+1}/{N_CLIPS}] already exists, skipping")
            continue

        prompt = PROMPTS[i % len(PROMPTS)]
        inputs = processor(
            text=[prompt],
            padding=True,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            audio = model.generate(**inputs, max_new_tokens=MAX_TOKENS)

        audio_data = audio[0, 0].cpu().numpy().astype(np.float32)
        sf.write(out_path, audio_data, SAMPLE_RATE)

        dur = len(audio_data) / SAMPLE_RATE
        print(f"  [{i+1}/{N_CLIPS}] gen_{i:04d}.wav — {dur:.1f}s — prompt: {prompt[:45]}...")
        time.sleep(0.1)

    print(f"\nDone. {N_CLIPS} clips saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    start = time.time()
    generate_clips()
    elapsed = time.time() - start
    print(f"Total time: {elapsed/60:.1f} minutes")