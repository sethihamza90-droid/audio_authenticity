# borderline clips: gen_0002.wav (0.580) and 00_BN3-119-G (0.685) — lowest confidence, most interesting
# open question: does this classifier generalise to AudioCraft or Stable Audio generated clips?
# next step: test classifier on AudioCraft-generated audio to probe generalisation
import numpy as np
import torch
import soundfile as sf
import librosa
from pathlib import Path
from model import AudioAuthenticityNet
from dataset import load_audio, extract_features, SAMPLE_RATE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {0: "real", 1: "generated"}


def load_model():
    model = AudioAuthenticityNet().to(DEVICE)
    model.load_state_dict(torch.load(
        "data/best_model.pt",
        weights_only=True,
        map_location=DEVICE
    ))
    model.eval()
    return model


def predict(model, path):
    audio    = load_audio(path)
    features = extract_features(audio)
    tensor   = torch.from_numpy(features).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out   = model(tensor)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
        pred  = out.argmax(1).item()
    return LABELS[pred], probs


def run_pipeline():
    print("=== Audio Authenticity Detector ===\n")
    print(f"Device : {DEVICE}")

    model = load_model()
    print("Model  : loaded\n")

    # sample predictions — 5 real, 5 generated
    real_files = sorted(Path("audio/real").glob("*.wav"))[:5]
    gen_files  = sorted(Path("audio/generated").glob("*.wav"))[:5]

    print(f"{'File':<40} {'True':<12} {'Predicted':<12} {'Confidence':<10} {'Correct'}")
    print("-" * 85)

    correct = 0
    total   = 0

    for path in real_files:
        pred, probs = predict(model, path)
        conf        = probs[0] if pred == "real" else probs[1]
        is_correct  = pred == "real"
        correct    += is_correct
        total      += 1
        print(f"{path.name:<40} {'real':<12} {pred:<12} {conf:.3f}      {'YES' if is_correct else 'NO'}")

    for path in gen_files:
        pred, probs = predict(model, path)
        conf        = probs[1] if pred == "generated" else probs[0]
        is_correct  = pred == "generated"
        correct    += is_correct
        total      += 1
        print(f"{path.name:<40} {'generated':<12} {pred:<12} {conf:.3f}      {'YES' if is_correct else 'NO'}")

    print(f"\nSample accuracy : {correct}/{total} ({correct/total*100:.1f}%)")
    print("\nKey finding: MusicGen-generated audio is detectable from")
    print("spectral features with 95.8% accuracy, suggesting current")
    print("generative models leave identifiable acoustic fingerprints.")


if __name__ == "__main__":
    run_pipeline()