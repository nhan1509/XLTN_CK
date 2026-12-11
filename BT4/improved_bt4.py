"""Select a word recognizer on A–T, then evaluate the frozen model separately."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import librosa
import numpy as np
from scipy.fft import dct
from scipy.ndimage import map_coordinates
import soundfile as sf
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

# The class import also resolves bundles serialized by "python main.py".
from main import (ADVANCED_PROFILES, DiagGMMHMM, FFT, HOP, ROOT, SR, WIN,
                  advanced_scores, fit_advanced, labels, load_data, normalize_scores,
                  read_advanced_split, result_files, scale_samples, speech_region, write_csv)


TRAIN = ROOT / "data" / "train"
RESULTS = ROOT / "ket_qua"
SPEAKERS = frozenset("ABCDEFGHIJKLMNOPQRST")
VALIDATION = (frozenset("EJOT"), frozenset("DINS"))
WEIGHTS = {
    # Previously locked MFCC ensemble, log-Mel SVM, normalized cepstral SVM.
    "previous": (1., 0., 0.),
    "mel": (.45, .55, 0.),
    "cepstral": (.45, 0., .55),
    "both": (.40, .30, .30),
    "both_light": (.65, .175, .175),
}
MELS = 48
WARP = ((.88, .88), (.94, 1.14), (1., .86), (1., 1.),
        (1., 1.16), (1.06, .89), (1.12, 1.12))


def spectrogram(path):
    signal, _ = librosa.load(path, sr=SR, mono=True)
    word = speech_region(signal)
    frames = librosa.feature.melspectrogram(
        y=word, sr=SR, n_fft=FFT, hop_length=HOP, win_length=WIN,
        n_mels=MELS, center=True,
    )
    return librosa.power_to_db(frames, ref=np.max, top_db=65)


def spectro_features(db, frequency=1., timing=1.):
    time = np.linspace(0., 1., 24) ** timing * (db.shape[1] - 1)
    mel = librosa.mel_frequencies(n_mels=MELS + 2, fmax=SR // 2)[1:-1]
    bins = np.interp(mel * frequency, mel, np.arange(MELS))
    points = np.asarray(np.meshgrid(bins, time, indexing="ij"))
    aligned = map_coordinates(db, points, order=1, mode="nearest")
    logmel = aligned.reshape(MELS, 8, 3).mean(axis=-1).T
    cepstra = dct(aligned, type=2, norm="ortho", axis=0)[:22]
    cepstra[:5] -= .7 * cepstra[:5].mean(axis=1, keepdims=True)
    pooled = cepstra.reshape(22, 12, 2).mean(axis=-1).T
    return logmel.ravel(), pooled.ravel()


def fit_spectral(samples, spectra):
    vectors = [spectro_features(spectra[s.path], f, t) for s in samples for f, t in WARP]
    targets = [s.label for s in samples for _ in WARP]
    return tuple(
        make_pipeline(StandardScaler(), SVC(C=8, gamma="scale")).fit(np.vstack(view), targets)
        for view in zip(*vectors)
    )


def recognize(samples, spectra, base, spectral):
    scaled = scale_samples(samples, base["scaler"])
    raw, hmm_heads = advanced_scores(scaled, base, ("two_svms",))
    old_score = sum(w * head for w, head in zip(ADVANCED_PROFILES["two_svms"], hmm_heads) if w)
    new_scores = []
    if spectral:
        vectors = zip(*(spectro_features(spectra[s.path]) for s in samples))
        for clf, view in zip(spectral, vectors):
            columns = np.searchsorted(clf.classes_, list(base["models"]))
            new_scores.append(normalize_scores(clf.decision_function(np.vstack(view))[:, columns]))
    else:
        new_scores = [None, None]
    return raw, (old_score, *new_scores)


def predict(samples, words, raw, scores, profile):
    combined = sum(w * score for w, score in zip(WEIGHTS[profile], scores) if w)
    return [(sample, words[column], float(raw[i, column]))
            for i, (sample, column) in enumerate(zip(samples, combined.argmax(axis=1)))]


def base_model(vocabulary, samples, training, cached=None):
    expected = sorted({sample.speaker for sample in samples})
    if cached and cached.is_file():
        bundle = joblib.load(cached)
        if (bundle["train_speakers"] != expected or bundle["labels"] != vocabulary
                or "reranker" not in bundle or "trajectory_svm" not in bundle):
            raise ValueError(f"Wrong training split or vocabulary in {cached}")
        return bundle
    return fit_advanced(samples, vocabulary, training, {}, ("two_svms",))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train(output):
    output.mkdir(parents=True, exist_ok=False)
    vocabulary = labels()
    samples = read_advanced_split(TRAIN, vocabulary, SPEAKERS, with_pitch=False)
    spectra = {s.path: spectrogram(TRAIN / s.path) for s in samples}
    rows = []
    scores_by_profile = {name: 0 for name in WEIGHTS}
    for i, speakers in enumerate(VALIDATION):
        fitting = [s for s in samples if s.speaker not in speakers]
        held = [s for s in samples if s.speaker in speakers]
        cache = (RESULTS / "advanced_study" / "model_16_speakers.joblib") if i == 1 else None
        print(f"Validation {' '.join(sorted(speakers))}: fitting on {len(fitting)} WAV", flush=True)
        base = base_model(vocabulary, fitting, TRAIN, cache)
        spectral = fit_spectral(fitting, spectra)
        raw, scores = recognize(held, spectra, base, spectral)
        for name in WEIGHTS:
            predictions = predict(held, tuple(base["models"]), raw, scores, name)
            for s, prediction, _ in predictions:
                rows.append((name, s.speaker, s.path, s.label, prediction, int(s.label == prediction)))
                scores_by_profile[name] += s.label == prediction
    chosen = max(scores_by_profile, key=scores_by_profile.get)
    write_csv(output / "validation_predictions.csv",
              ("model", "speaker", "file", "true_id", "predicted_id", "correct"), rows)
    frozen = {"profile": chosen, "weights": WEIGHTS[chosen],
              "validation": [sorted(fold) for fold in VALIDATION], "validation_total": len(rows) // len(WEIGHTS),
              "validation_correct": scores_by_profile, "train_speakers": sorted(SPEAKERS)}
    print(f"Validation correct: {scores_by_profile}. Locked: {chosen}", flush=True)
    base = base_model(vocabulary, samples, TRAIN, RESULTS / "advanced_full" / "model.joblib")
    spectral = fit_spectral(samples, spectra) if chosen != "previous" else ()
    model = output / "model.joblib"
    joblib.dump({"base": base, "spectral": spectral, "profile": chosen}, model, compress=3)
    frozen["model_sha256"] = sha256(model)
    (output / "selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")


def audio_hash(path):
    waveform, rate = sf.read(path, dtype="float64", always_2d=True)
    # Hash decoded samples too, so changing a WAV header is insufficient to hide a copy.
    return rate, waveform.shape, hashlib.sha256(waveform.tobytes()).digest()


def evaluate(model_dir, data, output, compare):
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    frozen = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
    model = model_dir / "model.joblib"
    if sha256(model) != frozen["model_sha256"]:
        raise ValueError("Saved model does not match the locked training record")
    fitted = joblib.load(model)
    base = fitted["base"]
    if fitted["profile"] != frozen["profile"] or base["train_speakers"] != frozen["train_speakers"]:
        raise ValueError("Unexpected model profile or training speakers")
    samples = load_data(data, base["labels"], base["frontend"])
    seen = {s.speaker for s in samples} & set(base["train_speakers"])
    if seen:
        raise ValueError(f"Test speaker IDs overlap training: {sorted(seen)}")
    train_audio = {audio_hash(wav) for wav in TRAIN.rglob("*.wav")}
    for sample in samples:
        if audio_hash(data / sample.path) in train_audio:
            raise ValueError(f"Decoded WAV is identical to a training recording: {sample.path}")
    spectra = {s.path: spectrogram(data / s.path) for s in samples} if fitted["spectral"] else {}
    raw, scores = recognize(samples, spectra, base, fitted["spectral"])
    scaled = scale_samples(samples, base["scaler"])
    old, new = (predict(scaled, tuple(base["models"]), raw, scores, name)
                for name in ("previous", fitted["profile"]))
    with compare.open(encoding="utf-8-sig", newline="") as stream:
        baseline = {row["file"]: row for row in csv.DictReader(stream)}
    if set(baseline) != {s.path for s in samples} or any(
        baseline[s.path]["true_id"] != s.label for s in samples
    ):
        raise ValueError("The original results do not cover the same test WAVs and labels")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".bt4-improved-") as folder:
        staged = Path(folder) / "results"
        correct = result_files(staged, new, base["models"], base["labels"], "Kiểm thử BT4")
        comparison = [(s.path, s.speaker, s.label, baseline[s.path]["predicted_id"], p, y)
                      for (s, p, _), (_, y, _) in zip(old, new)]
        write_csv(staged / "comparison.csv",
                  ("file", "speaker", "true_id", "original_id", "prior_ensemble_id", "selected_id"), comparison)
        summary = {"test_speakers": sorted({s.speaker for s in samples}), "total": len(samples),
                   "original_correct": sum(row[2] == row[3] for row in comparison),
                   "prior_ensemble_correct": sum(row[2] == row[4] for row in comparison),
                   "selected_correct": correct, "selected_profile": fitted["profile"],
                   "model_sha256": frozen["model_sha256"], "train_wavs_audited": len(train_audio)}
        (staged / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        staged.rename(output)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("train", help="Fit and select using only A–T")
    fitting.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("test", help="Score a frozen configuration")
    scoring.add_argument("--model", type=Path, required=True, help="Directory containing selection.json")
    scoring.add_argument("--data", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--compare", type=Path, required=True, help="Original predictions.csv")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "train":
            train(args.output)
        else:
            evaluate(args.model, args.data, args.output, args.compare)


if __name__ == "__main__":
    main()
