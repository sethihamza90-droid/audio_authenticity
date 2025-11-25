# dataset complete: 360 clips (180 real, 180 generated), shape (360, 116, 216), balanced
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from sklearn.model_selection import train_test_split

REAL_DIR      = Path("audio/real")
GEN_DIR       = Path("audio/generated")
SAMPLE_RATE   = 22050
DURATION      = 5.0
N_MFCC        = 40
N_CHROMA      = 12
N_MELS        = 64
HOP_LENGTH    = 512
SEED          = 42

# fix: resample all audio to 22050Hz — generated clips are 32000Hz, real clips vary
def load_audio(path, sr=SAMPLE_RATE, duration=DURATION):
    audio, orig_sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if orig_sr != sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
    target_len = int(sr * duration)
    if len(audio) >= target_len:
        audio = audio[:target_len]
    else:
        audio = np.pad(audio, (0, target_len - len(audio)))
    return audio

# MFCC captures timbral texture — 40 coefficients chosen to balance detail and dimensionality
def extract_features(audio, sr=SAMPLE_RATE):
    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH
    )

    # chroma and mel added to capture harmonic and energy content alongside timbral features
    # Chroma
    chroma = librosa.feature.chroma_cqt(
        y=audio, sr=sr, hop_length=HOP_LENGTH, n_chroma=N_CHROMA
    )
    # Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel)

    # Stack into single feature matrix (116 x T)
    features = np.vstack([mfcc, chroma, mel_db])
    return features.astype(np.float32)


def build_dataset():
    real_files = sorted(REAL_DIR.glob("*.wav"))
    gen_files  = sorted(GEN_DIR.glob("*.wav"))

    print(f"Real files : {len(real_files)}")
    print(f"Generated  : {len(gen_files)}")
    print("Extracting features...\n")

    X, y = [], []

    for i, path in enumerate(real_files):
        audio    = load_audio(path)
        features = extract_features(audio)
        X.append(features)
        y.append(0)  # 0 = real
        if (i + 1) % 30 == 0:
            print(f"  Real: {i+1}/{len(real_files)}")

    for i, path in enumerate(gen_files):
        audio    = load_audio(path)
        features = extract_features(audio)
        X.append(features)
        y.append(1)  # 1 = generated
        if (i + 1) % 30 == 0:
            print(f"  Generated: {i+1}/{len(gen_files)}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    print(f"\nDataset shape : {X.shape}")
    print(f"Labels        : {np.bincount(y)} (real, generated)")

    return X, y


if __name__ == "__main__":
    X, y = build_dataset()
    np.save("data/X.npy", X)
    np.save("data/y.npy", y)
    print("\nSaved data/X.npy and data/y.npy")