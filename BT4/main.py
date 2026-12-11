"""BT4: speaker-independent isolated-word recognition with diagonal GMM-HMMs."""

import argparse
from dataclasses import dataclass
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re

import joblib
import librosa
import numpy as np
import soundfile as sf
from hmmlearn.hmm import GMMHMM
from scipy.signal import butter, sosfilt
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import plots
import sequence_models


ROOT = Path(__file__).resolve().parent
SR = 16000
WIN = 400
HOP = 160
FFT = 512
SEED = 42
VAR_FLOOR = 0.01


@dataclass(frozen=True)
class Sample:
    path: str
    speaker: str
    label: str
    features: np.ndarray
    frame_indices: np.ndarray | None = None
    pitch: np.ndarray | None = None


def labels():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {row["id"]: row["word"] for row in csv.DictReader(stream)}


def speech_region(signal):
    if len(signal) == 0:
        raise ValueError("empty audio")
    padded = np.pad(signal, WIN // 2)
    frames = librosa.util.frame(padded, frame_length=WIN, hop_length=HOP)
    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    peak = float(rms.max())
    if peak < 1e-7:
        raise ValueError("silent audio")
    threshold = min(0.2 * peak, max(peak * 10 ** (-35 / 20), 3 * np.quantile(rms, 0.15)))
    active = np.flatnonzero(rms >= threshold)
    # Preserve brief internal pauses, then add 30 ms around the selected word.
    regions = np.split(active, np.flatnonzero(np.diff(active) > 13) + 1)
    region = max(regions, key=lambda run: float(np.sum(rms[run] ** 2)))
    margin = WIN // 2 + round(0.030 * SR)
    return signal[max(0, int(region[0]) * HOP - margin):
                  min(len(signal), int(region[-1]) * HOP + margin)]


def extract_features(signal, frontend):
    signal = speech_region(signal)
    if len(signal) < FFT:
        signal = np.pad(signal, (0, FFT - len(signal)))
    mfcc = librosa.feature.mfcc(
        y=signal, sr=SR, n_mfcc=13, n_fft=FFT, win_length=WIN,
        hop_length=HOP, n_mels=40, center=False,
    )
    frame_indices = np.arange(mfcc.shape[1])
    if frontend == "robust":
        rms = librosa.feature.rms(y=signal, frame_length=FFT, hop_length=HOP, center=False)[0]
        # Discard near-silent frames before derivatives; retain enough for the HMM.
        active = rms >= rms.max() * 10 ** (-30 / 20)
        if np.count_nonzero(active) >= 7:
            mfcc = mfcc[:, active]
            frame_indices = frame_indices[active]
        # Preserve relative energy without relying on the recording's absolute gain.
        mfcc[0] -= np.median(mfcc[0])
    delta = librosa.feature.delta(mfcc, width=7, mode="nearest")
    acceleration = librosa.feature.delta(mfcc, width=7, order=2, mode="nearest")
    features = np.concatenate((mfcc, delta, acceleration), axis=0).T.astype(np.float64)
    return features, frame_indices


def get_features(path):
    """Extract the original BT4 features for the baseline diagnostics."""
    signal, _ = librosa.load(path, sr=SR, mono=True)
    return extract_features(signal, "baseline")[0]


def load_data(directory, vocabulary, frontend="baseline", speakers=None, with_pitch=False):
    recordings = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    if not recordings:
        raise ValueError(f"No WAV files in {directory}")
    result = []
    for path in recordings:
        suffix = re.search(r"(\d{2,3})$", path.stem)
        label = f"{int(suffix[1]):02d}" if suffix else ""
        if label not in vocabulary:
            raise ValueError(f"Expected a word ID 01–52 at the end of the filename: {path}")
        relative = path.relative_to(directory)
        prefix = re.sub(r"[_ -]*$", "", path.stem[:suffix.start()])
        speaker = relative.parent.name if len(relative.parts) > 1 else prefix
        if not speaker:
            raise ValueError(f"Cannot infer the speaker from {path}")
        speaker = speaker.upper()
        if speakers is not None and speaker not in speakers:
            continue
        try:
            signal, _ = librosa.load(path, sr=SR, mono=True)
            features, frame_indices = extract_features(signal, frontend)
            contour = extract_pitch(signal, frame_indices) if with_pitch else None
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite MFCCs: {path}")
        result.append(Sample(relative.as_posix(), speaker, label, features, frame_indices, contour))
    if not result:
        raise ValueError(f"No matching speaker WAV files in {directory}")
    return result


def scale_samples(samples, scaler):
    return [Sample(s.path, s.speaker, s.label, scaler.transform(s.features), s.frame_indices, s.pitch)
            for s in samples]


def extract_pitch(signal, frame_indices):
    signal = speech_region(signal)
    signal = np.pad(signal, (0, max(0, FFT - len(signal))))
    return sequence_models.pitch_contour(signal, frame_indices, SR, HOP, FFT)


def augment_training(samples, directory, cache):
    """Add one reproducible channel/cut variant per training recording."""
    augmented = []
    for sample in samples:
        if sample.path not in cache:
            # The seed depends on the recording, so split and refit reuse the variant.
            seed = int.from_bytes(hashlib.sha256(sample.path.encode()).digest()[:4], "little") ^ SEED
            rng = np.random.default_rng(seed)
            signal, _ = librosa.load(directory / sample.path, sr=SR, mono=True)
            signal = speech_region(signal)
            left, right = (int(len(signal) * value) for value in rng.uniform(0, 0.09, size=2))
            signal = signal[left:len(signal) - right]
            rate = rng.uniform(0.83, 1.19)
            indices = np.arange(0, len(signal) - 1, rate)
            signal = np.interp(indices, np.arange(len(signal)), signal)
            signal = sosfilt(butter(2, rng.uniform(2800, 6900), fs=SR, output="sos"), signal)
            noise_rms = np.sqrt(np.mean(signal ** 2)) * 10 ** (-rng.uniform(19, 34) / 20)
            signal += noise_rms * rng.normal(size=len(signal))
            frames, indices = extract_features(signal, "robust")
            contour = extract_pitch(signal, indices) if sample.pitch is not None else None
            cache[sample.path] = Sample(sample.path, sample.speaker, sample.label, frames, indices, contour)
        augmented.append(cache[sample.path])
    return [*samples, *augmented]


class DiagGMMHMM(GMMHMM):
    """Floor variances after the M-step and optionally retain emission snapshots."""

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        np.maximum(self.covars_, VAR_FLOOR, out=self.covars_)
        if self.snapshots is not None:
            self.capture()

    def capture(self):
        self.snapshots.append((self.means_.copy(), self.covars_.copy(), self.weights_.copy()))


def train_word(sequences, states, mixtures, iterations, track):
    if min(map(len, sequences)) < states:
        raise ValueError(f"Every training recording needs at least {states} feature frames")
    model = DiagGMMHMM(
        n_components=states, n_mix=mixtures, covariance_type="diag",
        init_params="", params="tmcw", transmat_prior=1.1, weights_prior=1.1,
        means_weight=0.02, covars_prior=-1.0, covars_weight=0.025,
        n_iter=iterations, tol=0.1, random_state=SEED, implementation="log",
    )
    model.startprob_ = np.r_[1.0, np.zeros(states - 1)]
    model.transmat_ = np.eye(states) * 0.65 + np.eye(states, k=1) * 0.35
    model.transmat_[-1, -1] = 1.0
    split = [np.array_split(sequence, states) for sequence in sequences]
    means, variances, weights = [], [], []
    for blocks in zip(*split):
        frames = np.vstack(blocks)
        assignments = (np.zeros(len(frames), dtype=int) if mixtures == 1 else
                       KMeans(n_clusters=mixtures, n_init=1, random_state=SEED).fit_predict(frames))
        state_means, state_variances, counts = [], [], []
        for component in range(mixtures):
            cluster = frames[assignments == component]
            counts.append(max(1, len(cluster)))
            if not len(cluster):
                cluster = frames
            state_means.append(cluster.mean(axis=0))
            state_variances.append(np.maximum(cluster.var(axis=0), VAR_FLOOR))
        means.append(state_means)
        variances.append(state_variances)
        weights.append(np.asarray(counts) / sum(counts))
    model.means_, model.covars_, model.weights_ = map(np.asarray, (means, variances, weights))
    model.snapshots = [] if track else None
    if track:
        model.capture()
    model.fit(np.vstack(sequences), lengths=list(map(len, sequences)))
    if not (np.isfinite(model.means_).all() and np.isfinite(model.covars_).all()
            and np.isfinite(model.weights_).all()):
        raise ValueError("EM returned non-finite Gaussian parameters")
    return model


def fit_models(samples, ids, states, mixtures, iterations, track_label=None):
    grouped = {label: [] for label in ids}
    for sample in samples:
        grouped[sample.label].append(sample.features)
    return {
        label: train_word(seq, states, mixtures, iterations, label == track_label)
        for label, seq in grouped.items()
    }


def predict(samples, models):
    return predict_adapted(samples, models, {})[0]


def fit_domain_models(samples):
    """Use small alternate HMMs for labels covered by the new recording domain."""
    groups = {}
    for sample in samples:
        groups.setdefault(sample.label, []).append(sample.features)
    return {
        label: train_word(sequences, states=3, mixtures=1, iterations=15, track=False)
        for label, sequences in groups.items()
        if len(sequences) >= 2 and min(map(len, sequences)) >= 3
    }


def temporal_summary(samples):
    """Pool the same 39 MFCC features over the whole word and over three intervals."""
    summaries = []
    for sample in samples:
        x = sample.features
        padded = np.pad(x, ((0, max(0, 3 - len(x))), (0, 0)), mode="edge")
        thirds = [block.mean(axis=0) for block in np.array_split(padded, 3)]
        summaries.append(np.concatenate([x.mean(axis=0), x.std(axis=0), *thirds]))
    return np.vstack(summaries)


def fit_reranker(samples):
    classifier = make_pipeline(StandardScaler(), SVC(C=5, gamma="scale"))
    return classifier.fit(temporal_summary(samples), [sample.label for sample in samples])


def normalize_scores(scores):
    return ((scores - scores.mean(axis=1, keepdims=True))
            / np.maximum(scores.std(axis=1, keepdims=True), 1e-8))


def svm_scores(samples, ids, reranker):
    columns = [list(reranker.classes_).index(label) for label in ids]
    scores = reranker.decision_function(temporal_summary(samples))[:, columns]
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite SVM scores")
    return normalize_scores(scores)


def ranking_scores(samples, models, svm):
    hmm = np.asarray([[model.score(sample.features) for model in models.values()] for sample in samples])
    if not np.isfinite(hmm).all():
        raise ValueError("Non-finite HMM scores")
    return hmm, normalize_scores(hmm), svm


def predict_ranked(samples, models, scores, weight):
    likelihood, hmm, svm = scores
    ranks = np.argmax((1 - weight) * hmm + weight * svm, axis=1)
    ids = tuple(models)
    return [(sample, ids[rank], float(likelihood[i, rank]))
            for i, (sample, rank) in enumerate(zip(samples, ranks))]


def predict_adapted(samples, models, domain_models):
    predictions = []
    decoder_models = {}
    candidates = [*models.items(), *domain_models.items()]
    for sample in samples:
        scores = [model.score(sample.features) for _, model in candidates]
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite model score for {sample.path}")
        best = int(np.argmax(scores))
        label, decoder = candidates[best]
        predictions.append((sample, label, float(scores[best])))
        decoder_models[sample.path] = decoder
    return predictions, decoder_models


def write_csv(file, header, rows):
    with file.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def result_files(output, predictions, models, vocabulary, title, decoder_models=None):
    output.mkdir(parents=True, exist_ok=True)
    ids = tuple(vocabulary)
    actual = [s.label for s, _, _ in predictions]
    guessed = [label for _, label, _ in predictions]
    matrix = confusion_matrix(actual, guessed, labels=ids)
    correct = int(matrix.trace())
    write_csv(output / "predictions.csv", ("file", "speaker", "true_id", "true_word",
              "predicted_id", "predicted_word", "correct", "log_likelihood"),
              ((s.path, s.speaker, s.label, vocabulary[s.label], label, vocabulary[label],
                int(label == s.label), score) for s, label, score in predictions))
    write_csv(output / "confusion_matrix.csv", ("true / predicted", *ids),
              ((label, *row) for label, row in zip(ids, matrix)))
    (output / "metrics.json").write_text(json.dumps(
        {"set": title, "correct": correct, "total": len(predictions),
         "accuracy": correct / len(predictions)}, ensure_ascii=False, indent=2), encoding="utf-8")
    plots.confusion(matrix, ids, output / "confusion_matrix.png", title)
    indices = np.random.default_rng(SEED).choice(
        len(predictions), size=min(5, len(predictions)), replace=False)
    examples = []
    for i in indices:
        sample, label, _ = predictions[i]
        model = models[label] if decoder_models is None else decoder_models[sample.path]
        _, states = model.decode(sample.features, algorithm="viterbi")
        examples.append((sample.path, vocabulary[sample.label], vocabulary[label],
                         states + 1, sample.frame_indices))
    write_csv(output / "viterbi.csv", ("file", "true_word", "predicted_word", "frame", "time_s", "state"),
              ((path, target, guess, int(frame), frame * HOP / SR, int(state))
               for path, target, guess, seq, frames in examples for state, frame in zip(seq, frames)))
    plots.viterbi(examples, output / "viterbi.png", HOP / SR, title)
    return correct


def train(args, vocabulary):
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data, vocabulary, args.frontend)
    speakers = sorted({s.speaker for s in data})
    expected = set(vocabulary)
    for speaker in speakers:
        words = [s.label for s in data if s.speaker == speaker]
        if len(words) != len(expected) or set(words) != expected:
            raise ValueError(f"Expected one recording per word for training speaker {speaker}")
    if len(speakers) < 5:
        raise ValueError("At least five speakers are needed for the grouped holdout")
    validation_ids = speakers[4::5]
    training = [s for s in data if s.speaker not in validation_ids]
    validation = [s for s in data if s.speaker in validation_ids]
    augmentation_cache = {}
    fitting = (augment_training(training, args.data, augmentation_cache)
               if args.frontend == "robust" else training)
    scaler = StandardScaler().fit(np.vstack([s.features for s in fitting]))
    train_scaled = scale_samples(fitting, scaler)
    val_scaled = scale_samples(validation, scaler)
    print(f"Loaded {len(data)} WAV, {len(fitting)} fitting sequences. "
          f"Validation speakers: {', '.join(validation_ids)}", flush=True)
    rows = []
    best = None
    for states, mixtures in product(sorted(set(args.states)), sorted(set(args.mixtures))):
        models = fit_models(train_scaled, vocabulary, states, mixtures, args.iterations)
        predictions = predict(val_scaled, models)
        correct = sum(s.label == label for s, label, _ in predictions)
        rows.append((39, states, mixtures, correct, len(validation), correct / len(validation)))
        print(f"{states} states, {mixtures} mixtures: {correct}/{len(validation)}", flush=True)
        if best is None or correct > best[0]:
            best = (correct, states, mixtures, models, predictions)
    correct, states, mixtures, models, predictions = best
    write_csv(args.output / "model_selection.csv",
              ("mfcc_dimension", "n_states", "n_mixes", "correct", "total", "accuracy"), rows)
    plots.selection(rows, args.output / "model_selection.png")
    result_files(args.output / "validation", predictions, models, vocabulary, "Validation theo người nói")
    print(f"Selected {states} states, {mixtures} mixtures; refitting on all {len(data)} WAV", flush=True)
    refit = (augment_training(data, args.data, augmentation_cache)
             if args.frontend == "robust" else data)
    scaler = StandardScaler().fit(np.vstack([s.features for s in refit]))
    scaled = scale_samples(refit, scaler)
    model_name = next(iter(vocabulary))
    final = fit_models(scaled, vocabulary, states, mixtures, args.iterations, track_label=model_name)
    write_csv(args.output / "em_history.csv", ("id", "word", "iteration", "log_likelihood"),
              ((label, vocabulary[label], i, value)
               for label, model in final.items()
               for i, value in enumerate(model.monitor_.history, 1)))
    plots.em(final, vocabulary, args.output)
    plots.emission_snapshots(final[model_name], vocabulary[model_name], args.output / "em_states.png")
    plots.feature_space(scaled[:len(data)], vocabulary, args.output / "mfcc_2d.png")
    final[model_name].snapshots = None
    model_file = args.output / "model.joblib"
    joblib.dump({"scaler": scaler, "models": final, "labels": vocabulary,
                 "train_speakers": speakers, "frontend": args.frontend}, model_file, compress=3)
    metadata = {"states": states, "mixtures": mixtures, "mfcc_dimension": 39,
                "covariance": "diag", "iterations_max": args.iterations,
                "training_wav_before_selection": len(training), "validation_wav": len(validation),
                "validation_correct": correct, "validation_speakers": validation_ids,
                "training_wav_refit": len(data), "training_speakers_refit": speakers,
                "frontend": args.frontend, "fitting_sequences_refit": len(refit),
                "official_test_run": False}
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Model saved: {model_file.name}", flush=True)


def test(args):
    bundle = joblib.load(args.model)
    advanced = "advanced_profile" in bundle
    with_pitch = advanced and ADVANCED_PROFILES[bundle["advanced_profile"]][-1] > 0
    batch = load_data(args.data, bundle["labels"], bundle.get("frontend", "baseline"), with_pitch=with_pitch)
    trained_on = set(bundle["train_speakers"]) | set(bundle.get("domain_speakers", ()))
    overlap = trained_on & {s.speaker for s in batch}
    if overlap and not args.allow_speaker_overlap:
        raise ValueError(f"Test speaker IDs overlap training: {sorted(overlap)}")
    scaled = scale_samples(batch, bundle["scaler"])
    decoder_models = None
    if advanced:
        raw, scores = advanced_scores(scaled, bundle, (bundle["advanced_profile"],))
        predicted = advanced_predictions(scaled, bundle["models"], raw, scores, bundle["advanced_profile"])
    elif "domain_models" in bundle:
        predicted, decoder_models = predict_adapted(scaled, bundle["models"], bundle["domain_models"])
    elif "reranker" in bundle:
        models = bundle["models"]
        svm = svm_scores(scaled, models, bundle["reranker"])
        scores = ranking_scores(scaled, models, svm)
        predicted = predict_ranked(scaled, bundle["models"], scores, bundle["reranker_weight"])
    else:
        predicted = predict(scaled, bundle["models"])
    correct = result_files(args.output, predicted, bundle["models"], bundle["labels"],
                           "Kiểm thử", decoder_models)
    print(f"Test accuracy: {correct}/{len(predicted)} ({correct / len(predicted):.2%})")


def holdout(args, vocabulary):
    data = load_data(args.data, vocabulary, args.frontend)
    available = {s.speaker for s in data}
    held_out = {name.upper() for name in args.speakers}
    if not held_out <= available:
        raise ValueError(f"Unknown held-out speakers: {sorted(held_out - available)}")
    if len(available - held_out) < 2:
        raise ValueError("At least two fitting speakers must remain")
    training = [s for s in data if s.speaker not in held_out]
    testing = [s for s in data if s.speaker in held_out]
    expected = set(vocabulary)
    for split in (training, testing):
        if {s.label for s in split} != expected:
            raise ValueError("Both partitions must contain all vocabulary labels")
    fitting = (augment_training(training, args.data, {})
               if args.frontend == "robust" else training)
    scaler = StandardScaler().fit(np.vstack([s.features for s in fitting]))
    print(f"Fit: {len(training)} WAV ({len(fitting)} sequences). "
          f"Held out: {len(testing)} WAV, {', '.join(sorted(held_out))}.", flush=True)
    models = fit_models(
        scale_samples(fitting, scaler), vocabulary, args.states, args.mixtures, args.iterations)
    predictions = predict(scale_samples(testing, scaler), models)
    correct = result_files(args.output, predictions, models, vocabulary, "Kiểm thử nội bộ theo người nói")
    for speaker in sorted(held_out):
        rows = [(s, label) for s, label, _ in predictions if s.speaker == speaker]
        print(f"{speaker}: {sum(s.label == label for s, label in rows)}/{len(rows)}", flush=True)
    write_csv(args.output / "split.csv", ("file", "speaker", "label_id", "split"),
              ((s.path, s.speaker, s.label, "test" if s.speaker in held_out else "train") for s in data))
    metadata = {
        "method": "fixed_config_speaker_holdout", "official_test": False,
        "frontend": args.frontend, "states": args.states, "mixtures": args.mixtures,
        "iterations_max": args.iterations, "train_speakers": sorted(available - held_out),
        "test_speakers": sorted(held_out), "training_wav": len(training),
        "fitting_sequences": len(fitting), "test_wav": len(testing),
        "correct": correct, "accuracy": correct / len(testing),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Internal test: {correct}/{len(testing)} ({correct / len(testing):.2%})")


def check_split_audio(directory, splits):
    recordings = {}
    for split, samples in splits.items():
        for sample in samples:
            waveform, rate = sf.read(directory / sample.path, dtype="float64")
            fingerprint = (rate, waveform.shape, hashlib.sha256(waveform.tobytes()).digest())
            previous_split, previous_path = recordings.setdefault(fingerprint, (split, sample.path))
            if previous_split != split:
                raise ValueError(f"Duplicate waveform across splits: {previous_path} and {sample.path}")


def fusion_study(args, vocabulary):
    validation_ids = {"E", "J", "O", "T"}
    test_ids = {"D", "I", "N", "S"}
    train_ids = set("ABCDEFGHIJKLMNOPQRST") - validation_ids - test_ids
    iterations = 20
    architectures = list(product((3, 4, 5), (1, 2, 3)))
    weights = (0, .15, .30, .45, .60)

    def read_split(ids):
        data = load_data(args.data, vocabulary, "robust", speakers=ids)
        for speaker in ids:
            words = [s.label for s in data if s.speaker == speaker]
            if len(words) != len(vocabulary) or set(words) != set(vocabulary):
                raise ValueError(f"Expected one recording per word for {speaker}")
        return data

    augmented_cache = {}

    def prepare_training(samples):
        expanded = augment_training(samples, args.data, augmented_cache)
        scaler = StandardScaler().fit(np.vstack([s.features for s in expanded]))
        return scaler, scale_samples(expanded, scaler)

    args.output.mkdir(parents=True, exist_ok=True)
    training, validation = read_split(train_ids), read_split(validation_ids)
    print(f"Development fit: {len(training)} WAV; select on {len(validation)} WAV; held-out WAV unopened.",
          flush=True)
    scaler, training_scaled = prepare_training(training)
    validation_scaled = scale_samples(validation, scaler)
    validation_svm = svm_scores(validation_scaled, vocabulary, fit_reranker(training_scaled))

    def evaluate(states, mixtures):
        with threadpool_limits(limits=1):
            models = fit_models(training_scaled, vocabulary, states, mixtures, iterations)
            scores = ranking_scores(validation_scaled, models, validation_svm)
            results = []
            for weight in weights:
                prediction = predict_ranked(validation_scaled, models, scores, weight)
                correct = sum(sample.label == label for sample, label, _ in prediction)
                results.append((states, mixtures, weight, correct, len(validation)))
            return results

    grid = joblib.Parallel(n_jobs=4)(
        joblib.delayed(evaluate)(states, mixtures) for states, mixtures in architectures
    )
    selection = [row for results in grid for row in results]
    states, mixtures, best_weight, best_validation, _ = max(
        selection, key=lambda row: (row[3], -row[2], -row[0], -row[1])
    )
    write_csv(args.output / "validation_grid.csv",
              ("states", "mixtures", "svm_weight", "correct", "total"), selection)
    design = {"fit": sorted(train_ids), "validation": sorted(validation_ids),
              "test": sorted(test_ids), "chosen_weight": best_weight, "states": states,
              "mixtures": mixtures, "iterations": iterations, "selection_correct": best_validation,
              "selection_total": len(validation)}
    (args.output / "selection.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    print(f"Locked {states} states, {mixtures} mixtures, SVM weight {best_weight:.2f} "
          f"({best_validation}/{len(validation)} validation); refitting.", flush=True)
    development = sorted([*training, *validation], key=lambda sample: sample.path)
    scaler, fitting = prepare_training(development)
    models = fit_models(fitting, vocabulary, states, mixtures, iterations)
    reranker = fit_reranker(fitting)
    control_models = models
    if (states, mixtures) != (5, 3):
        control_models = fit_models(fitting, vocabulary, 5, 3, iterations)
    test = read_split(test_ids)
    check_split_audio(args.data, {"fit": training, "validation": validation, "test": test})
    test_scaled = scale_samples(test, scaler)
    test_scores = ranking_scores(test_scaled, models, svm_scores(test_scaled, models, reranker))
    control = predict(test_scaled, control_models)
    prediction = predict_ranked(test_scaled, models, test_scores, best_weight)
    control_count = sum(sample.label == label for sample, label, _ in control)
    chosen_count = result_files(args.output / "holdout", prediction, models, vocabulary,
                                "Kiểm thử nội bộ · cấu hình chọn trên validation")
    write_csv(args.output / "holdout_comparison.csv",
              ("speaker", "file", "true_word", "hmm_word", "selected_word", "hmm_correct", "selected_correct"),
              ((s.speaker, s.path, vocabulary[s.label], vocabulary[hmm], vocabulary[chosen],
                int(s.label == hmm), int(s.label == chosen))
               for (s, hmm, _), (_, chosen, _) in zip(control, prediction)))
    design.update(control_correct=control_count, selected_correct=chosen_count,
                  test_total=len(test), exact_audio_duplicates_across_splits=0, official_test=False)
    (args.output / "run.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    joblib.dump({"scaler": scaler, "models": models, "labels": vocabulary,
                 "train_speakers": sorted(train_ids | validation_ids), "frontend": "robust",
                 "reranker": reranker, "reranker_weight": best_weight},
                args.output / "model_16_speakers.joblib", compress=3)
    print(f"Held out: HMM {control_count}/{len(test)}, selected {chosen_count}/{len(test)}.", flush=True)


ADVANCED_PROFILES = {
    # Columns: HMM, pooled SVM, trajectory SVM, MFCC DTW, MFCC+pitch DTW.
    "fusion_control": (.40, .60, 0, 0, 0),
    "trajectory_svm": (.40, 0, .60, 0, 0),
    "two_svms": (.25, .35, .40, 0, 0),
    "dtw": (.25, 0, 0, .75, 0),
    "pitch_dtw": (.25, 0, 0, 0, .75),
    "balanced_dtw": (.25, .25, 0, .50, 0),
    "balanced_pitch_dtw": (.25, .25, 0, 0, .50),
    "svm_dtw": (.20, 0, .40, .40, 0),
    "svm_pitch_dtw": (.20, 0, .40, 0, .40),
    "ensemble_dtw": (.15, .20, .25, .40, 0),
    "ensemble_pitch_dtw": (.15, .20, .25, 0, .40),
}


def read_advanced_split(directory, vocabulary, speakers, with_pitch=True):
    samples = load_data(directory, vocabulary, "robust", speakers=speakers, with_pitch=with_pitch)
    for speaker in speakers:
        words = [s.label for s in samples if s.speaker == speaker]
        if len(words) != len(vocabulary) or set(words) != set(vocabulary):
            raise ValueError(f"Expected one recording per word for {speaker}")
    return samples


def fit_advanced(data, vocabulary, directory, augmented_cache, profiles):
    expanded = augment_training(data, directory, augmented_cache)
    scaler = StandardScaler().fit(np.vstack([s.features for s in expanded]))
    scaled = scale_samples(expanded, scaler)
    models = fit_models(scaled, vocabulary, states=3, mixtures=2, iterations=20)
    bundle = {"scaler": scaler, "models": models, "labels": vocabulary,
              "train_speakers": sorted({s.speaker for s in data}), "frontend": "robust"}
    needed = np.any([ADVANCED_PROFILES[profile] for profile in profiles], axis=0)
    if needed[1]:
        bundle["reranker"] = fit_reranker(scaled)
    if needed[2:].any():
        acoustics, pitch = sequence_models.trajectories(scaled)
        words = np.array([s.label for s in scaled])
        if needed[2]:
            bundle["trajectory_svm"] = sequence_models.fit_trajectory_svm(acoustics, words)
        if needed[3:].any():
            # Keep one reference per real recording. Augmentation is used for fitted classifiers only.
            bundle["templates"] = (acoustics[:len(data)].copy(), pitch[:len(data)].copy(),
                                   words[:len(data)].copy())
    return bundle


def advanced_scores(samples, bundle, profiles):
    models = bundle["models"]
    needed = np.any([ADVANCED_PROFILES[profile] for profile in profiles], axis=0)
    raw, hmm, _ = ranking_scores(samples, models, None)
    scores = [hmm, None, None, None, None]
    if needed[1]:
        scores[1] = svm_scores(samples, models, bundle["reranker"])
    if needed[2:].any():
        acoustics, pitch = sequence_models.trajectories(samples)
        if needed[2]:
            classifier = bundle["trajectory_svm"]
            columns = np.searchsorted(classifier.classes_, list(models))
            values = classifier.decision_function(sequence_models.trajectory_vectors(acoustics))
            scores[2] = normalize_scores(values[:, columns])
        if needed[3:].any():
            values = sequence_models.template_scores(acoustics, pitch, bundle["templates"], models)
            scores[3:5] = [normalize_scores(values[:, :, view]) for view in range(2)]
    return raw, scores


def advanced_predictions(samples, models, raw, scores, profile):
    combined = sum(weight * score for weight, score in zip(ADVANCED_PROFILES[profile], scores) if weight)
    columns = combined.argmax(axis=1)
    words = tuple(models)
    return [(sample, words[column], float(raw[i, column]))
            for i, (sample, column) in enumerate(zip(samples, columns))]


def advanced_study(args, vocabulary):
    validation_ids = {"E", "J", "O", "T"}
    test_ids = {"D", "I", "N", "S"}
    train_ids = set("ABCDEFGHIJKLMNOPQRST") - validation_ids - test_ids
    training = read_advanced_split(args.data, vocabulary, train_ids)
    validation = read_advanced_split(args.data, vocabulary, validation_ids)
    print(f"Training on {len(training)} WAV; choosing on {len(validation)} WAV. Test audio unopened.", flush=True)
    cache = {}
    bundle = fit_advanced(training, vocabulary, args.data, cache, ADVANCED_PROFILES)
    val_scaled = scale_samples(validation, bundle["scaler"])
    raw, scores = advanced_scores(val_scaled, bundle, ADVANCED_PROFILES)
    selection = []
    for profile, weights in ADVANCED_PROFILES.items():
        predictions = advanced_predictions(val_scaled, bundle["models"], raw, scores, profile)
        correct = sum(s.label == label for s, label, _ in predictions)
        selection.append((profile, *weights, correct, len(validation)))
        print(f"{profile}: {correct}/{len(validation)} validation", flush=True)
    chosen = max(selection, key=lambda row: row[-2])[0]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "validation_profiles.csv",
              ("profile", "hmm_weight", "svm_weight", "trajectory_weight", "dtw_weight",
               "pitch_dtw_weight", "correct", "total"), selection)
    design = {"profile": chosen, "weights": ADVANCED_PROFILES[chosen], "states": 3, "mixtures": 2, "mfcc": 39,
              "fit": sorted(train_ids), "validation": sorted(validation_ids), "test": sorted(test_ids),
              "validation_correct": max(row[-2] for row in selection), "validation_total": len(validation)}
    (args.output / "selection.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    print(f"Locked {chosen}; refitting on {len(training) + len(validation)} WAV.", flush=True)

    development = sorted([*training, *validation], key=lambda s: s.path)
    comparison = ("fusion_control", chosen)
    bundle = fit_advanced(development, vocabulary, args.data, cache, comparison)
    testing = read_advanced_split(args.data, vocabulary, test_ids)
    check_split_audio(args.data, {"fit": training, "validation": validation, "test": testing})
    test_scaled = scale_samples(testing, bundle["scaler"])
    raw, scores = advanced_scores(test_scaled, bundle, comparison)
    models = bundle["models"]
    control, predictions = (advanced_predictions(test_scaled, models, raw, scores, name) for name in comparison)
    before = sum(s.label == label for s, label, _ in control)
    after = result_files(args.output / "holdout", predictions, models, vocabulary, "BT4 nâng cao")
    write_csv(args.output / "holdout_comparison.csv",
              ("speaker", "file", "true_word", "previous_fusion", "selected_word",
               "previous_correct", "selected_correct"),
              ((s.speaker, s.path, vocabulary[s.label], vocabulary[first], vocabulary[second],
                int(s.label == first), int(s.label == second))
               for (s, first, _), (_, second, _) in zip(control, predictions)))
    report = dict(design, test_total=len(testing), previous_correct=before, selected_correct=after,
                  exact_audio_duplicates_across_splits=0, official_test=False)
    (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    bundle["advanced_profile"] = chosen
    joblib.dump(bundle, args.output / "model_16_speakers.joblib", compress=3)
    print(f"Held out: previous fusion {before}/{len(testing)}, selected {after}/{len(testing)}.", flush=True)


def advanced_train(args, vocabulary):
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    chosen = selection.get("profile")
    if chosen not in ADVANCED_PROFILES or selection.get("weights") != list(ADVANCED_PROFILES[chosen]):
        raise ValueError("Expected a locked advanced-study selection.json")
    data = read_advanced_split(args.data, vocabulary, set("ABCDEFGHIJKLMNOPQRST"),
                               with_pitch=ADVANCED_PROFILES[chosen][-1] > 0)
    print(f"Refitting locked {chosen} on all {len(data)} BT4 training WAV.", flush=True)
    bundle = fit_advanced(data, vocabulary, args.data, {}, (chosen,))
    bundle["advanced_profile"] = chosen
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "em_history.csv", ("id", "word", "iteration", "log_likelihood"),
              ((label, vocabulary[label], i, value) for label, model in bundle["models"].items()
               for i, value in enumerate(model.monitor_.history, 1)))
    plots.em(bundle["models"], vocabulary, args.output)
    joblib.dump(bundle, args.output / "model.joblib", compress=3)
    report = {"profile": chosen, "weights": ADVANCED_PROFILES[chosen], "states": 3, "mixtures": 2,
              "mfcc": 39, "training_wav": len(data), "train_speakers": bundle["train_speakers"],
              "official_test": False}
    (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Model saved: {args.output / 'model.joblib'}", flush=True)


def adapt(args):
    bundle = joblib.load(args.model)
    if "domain_models" in bundle:
        raise ValueError("Start adaptation from a model without an existing domain adapter")
    vocabulary = bundle["labels"]
    base = bundle["models"]
    samples = scale_samples(
        load_data(args.data, vocabulary, bundle.get("frontend", "baseline")), bundle["scaler"])
    groups = [sample.speaker for sample in samples]
    speakers = sorted(set(groups))
    if len(speakers) < 2:
        raise ValueError("Domain adaptation requires at least two speaker groups")
    if set(speakers) & set(bundle["train_speakers"]):
        raise ValueError("Domain recordings overlap the original speaker groups")
    # Each reported prediction uses an adapter that has never seen this speaker.
    predictions, decoders, folds = [], {}, []
    for fit_ids, val_ids in LeaveOneGroupOut().split(samples, groups=groups):
        fit = [samples[i] for i in fit_ids]
        held_out = [samples[i] for i in val_ids]
        alternate = fit_domain_models(fit)
        predicted, used = predict_adapted(held_out, base, alternate)
        predictions.extend(predicted)
        decoders.update(used)
        before = sum(s.label == label for s, label, _ in predict(held_out, base))
        after = sum(s.label == label for s, label, _ in predicted)
        folds.append((held_out[0].speaker, len(fit), len(held_out), len(alternate), before, after))
    predictions.sort(key=lambda row: row[0].path)
    correct = result_files(args.output, predictions, base, vocabulary,
                           "Thích nghi nguồn · giữ riêng từng người nói", decoders)
    write_csv(args.output / "speaker_folds.csv",
              ("held_out_speaker", "adapter_fit_wav", "held_out_wav", "adapted_labels",
               "correct_before", "correct_after"), folds)
    final = fit_domain_models(samples)
    model_file = args.output / "model.joblib"
    joblib.dump({**bundle, "domain_models": final, "domain_speakers": speakers}, model_file, compress=3)
    print(f"Speaker-held-out adaptation: {correct}/{len(samples)} ({correct/len(samples):.2%})")
    print(f"Adapter refitted for future external samples: {model_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Select hyperparameters by speaker and refit")
    fit.add_argument("--data", type=Path, default=ROOT / "data" / "train")
    fit.add_argument("--output", type=Path, default=ROOT / "ket_qua")
    fit.add_argument("--states", nargs="+", type=int, default=(3, 4, 5))
    fit.add_argument("--mixtures", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    fit.add_argument("--frontend", choices=("baseline", "robust"), default="baseline")
    fit.add_argument("--iterations", type=int, default=20)
    evaluate = commands.add_parser("test", help="Evaluate a separately supplied labeled test folder")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, default=ROOT / "ket_qua" / "test")
    evaluate.add_argument("--model", type=Path, default=ROOT / "ket_qua" / "model.joblib")
    evaluate.add_argument("--allow-speaker-overlap", action="store_true", help="Only for a local smoke test")
    internal = commands.add_parser("holdout", help="Refit a fixed configuration on a speaker-disjoint split")
    internal.add_argument("--data", type=Path, default=ROOT / "data" / "train")
    internal.add_argument("--output", type=Path, default=ROOT / "ket_qua" / "holdout_noi_bo")
    internal.add_argument("--speakers", nargs="+", required=True, help="Speaker codes reserved for the test")
    internal.add_argument("--frontend", choices=("baseline", "robust"), default="robust")
    internal.add_argument("--states", type=int, default=5)
    internal.add_argument("--mixtures", type=int, choices=(1, 2, 3), default=3)
    internal.add_argument("--iterations", type=int, default=20)
    fusion = commands.add_parser("fusion-study", help="Select an MFCC score reranker without opening holdout WAVs")
    fusion.add_argument("--data", type=Path, default=ROOT / "data" / "train")
    fusion.add_argument("--output", type=Path, default=ROOT / "ket_qua" / "fusion_study")
    advanced = commands.add_parser("advanced-study", help="Select sequence classifiers by speaker")
    advanced.add_argument("--data", type=Path, default=ROOT / "data" / "train")
    advanced.add_argument("--output", type=Path, default=ROOT / "ket_qua" / "advanced_study")
    full = commands.add_parser("advanced-train", help="Refit the locked advanced profile for official testing")
    full.add_argument("--data", type=Path, default=ROOT / "data" / "train")
    full.add_argument("--selection", type=Path, default=ROOT / "ket_qua" / "advanced_study" / "selection.json")
    full.add_argument("--output", type=Path, default=ROOT / "ket_qua" / "advanced_full")
    adapt_command = commands.add_parser("adapt", help="Fit domain-specific HMMs with speaker-held-out evaluation")
    adapt_command.add_argument("--data", type=Path, required=True)
    adapt_command.add_argument("--model", type=Path, default=ROOT / "ket_qua" / "robust" / "model.joblib")
    adapt_command.add_argument("--output", type=Path, default=ROOT / "ket_qua" / "adapt_mswc")
    args = parser.parse_args()
    if args.command == "train" and (min(args.states) < 2 or args.iterations < 1):
        parser.error("use at least two states and one EM iteration")
    if args.command == "holdout" and (args.states < 2 or args.iterations < 1):
        parser.error("use at least two states and one EM iteration")
    try:
        with threadpool_limits(limits=1):
            if args.command == "train":
                train(args, labels())
            elif args.command == "test":
                test(args)
            elif args.command == "holdout":
                holdout(args, labels())
            elif args.command == "fusion-study":
                fusion_study(args, labels())
            elif args.command == "advanced-study":
                advanced_study(args, labels())
            elif args.command == "advanced-train":
                advanced_train(args, labels())
            else:
                adapt(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"BT4: {error}\n")


if __name__ == "__main__":
    main()
