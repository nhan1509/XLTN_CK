"""Measure seed variability and an equal-weight ensemble for the locked BT4 configuration."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import main as bt4
from main import DiagGMMHMM
from improved_bt4 import (RESULTS, SPEAKERS, TRAIN, audio_hash, recognize, sha256,
                          spectro_features, spectrogram)


FIRST_SEED = 42
MIN_STABLE_PREFIXES = 5
TOLERANCE_WAVS = 1


def retrain(seed, samples, vocabulary, destination):
    with threadpool_limits(limits=1):
        bt4.SEED = seed
        model = bt4.fit_advanced(samples, vocabulary, TRAIN, {}, ("two_svms",))
    joblib.dump(model, destination, compress=3)
    return {"seed": seed, "file": destination.name, "sha256": sha256(destination)}


def read_lock(best):
    frozen = json.loads((best / "selection.json").read_text(encoding="utf-8"))
    path = best / "model.joblib"
    if sha256(path) != frozen["model_sha256"] or frozen["train_speakers"] != sorted(SPEAKERS):
        raise ValueError("Expected the frozen BT4 model trained on A–T")
    return frozen, path


def read_seed_lock(directory, frozen):
    lock = json.loads((directory / "seed_lock.json").read_text(encoding="utf-8"))
    entries = lock["seeds"]
    expected = list(range(FIRST_SEED, FIRST_SEED + len(entries)))
    if (len(entries) < 2 or [row["seed"] for row in entries] != expected
            or lock["train_speakers"] != sorted(SPEAKERS)
            or lock["source_model_sha256"] != frozen["model_sha256"]
            or lock["profile"] != frozen["profile"] or lock["weights"] != frozen["weights"]):
        raise ValueError("Seed study does not match the predeclared configuration")
    for meta in entries:
        if sha256(directory / meta["file"]) != meta["sha256"]:
            raise ValueError(f"Seed model has changed: {meta['file']}")
    return lock


def train(best, output, jobs, seed_count, reuse):
    frozen, _ = read_lock(best)
    seeds = range(FIRST_SEED, FIRST_SEED + seed_count)
    refits = read_seed_lock(reuse, frozen)["seeds"] if reuse else []
    if len(refits) >= seed_count:
        raise ValueError("The requested roster must be larger than the reused roster")
    vocabulary = bt4.labels()
    samples = bt4.read_advanced_split(TRAIN, vocabulary, SPEAKERS, with_pitch=False)
    output.mkdir(parents=True, exist_ok=False)
    for entry in refits:
        copyfile(reuse / entry["file"], output / entry["file"])
    pending = seeds[len(refits):]
    print(f"Refitting seeds {list(pending)} on {len(samples)} WAV from A–T. "
          f"Reusing {len(refits)} frozen models.", flush=True)
    with ProcessPoolExecutor(max_workers=min(jobs, len(pending))) as pool:
        tasks = [pool.submit(retrain, seed, samples, vocabulary, output / f"seed_{seed}.joblib")
                 for seed in pending]
        for task in as_completed(tasks):
            refits.append(task.result())
            print(f"Seed {refits[-1]['seed']} frozen.", flush=True)
    lock = {"seeds": sorted(refits, key=lambda row: row["seed"]), "profile": frozen["profile"],
            "weights": frozen["weights"], "source_model_sha256": frozen["model_sha256"],
            "train_speakers": sorted(SPEAKERS), "training_wav": len(samples),
            "aggregation": "unweighted mean of all final class scores", "decoder_seed": FIRST_SEED,
            "stability_tolerance_wavs": TOLERANCE_WAVS, "min_stable_prefixes": MIN_STABLE_PREFIXES}
    (output / "seed_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


def score_seed(path, models, samples):
    with threadpool_limits(limits=1):
        base = joblib.load(path)
        if base["train_speakers"] != sorted(SPEAKERS) or tuple(base["models"]) != models:
            raise ValueError(f"Unexpected training split or labels for {path.name}")
        raw, heads = recognize(samples, {}, base, ())
        return raw, heads[0]


def first_stable_prefix(series, tolerance, required):
    for start in range(len(series) - required + 1):
        if np.all(np.abs(series[start:] - series[-1]) <= tolerance + 1e-12):
            return start + 1
    return None


def evaluate(best, frozen_dir, test, output, jobs):
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    frozen, source_path = read_lock(best)
    lock = read_seed_lock(frozen_dir, frozen)
    entries = lock["seeds"]

    baseline = joblib.load(source_path)
    reference = baseline["base"]
    labels = reference["labels"]
    models = tuple(reference["models"])
    samples = bt4.load_data(test, labels, reference["frontend"])
    seen = {s.speaker for s in samples} & SPEAKERS
    if seen:
        raise ValueError(f"Test speaker IDs overlap training: {sorted(seen)}")
    train_audio = {audio_hash(wav) for wav in TRAIN.rglob("*.wav")}
    for s in samples:
        if audio_hash(test / s.path) in train_audio:
            raise ValueError(f"Decoded WAV is identical to a training recording: {s.path}")

    weights = lock["weights"]
    shared_score = np.zeros((len(samples), len(models)))
    if baseline["spectral"]:
        views = zip(*(spectro_features(spectrogram(test / s.path)) for s in samples))
        for clf, vectors, weight in zip(baseline["spectral"], views, weights[1:]):
            cols = np.searchsorted(clf.classes_, models)
            shared_score += weight * bt4.normalize_scores(clf.decision_function(np.vstack(vectors))[:, cols])
    actual = np.array([s.label for s in samples])
    results, seed_labels, scores = [], [], []
    with ProcessPoolExecutor(max_workers=min(jobs, len(entries))) as pool:
        futures = [pool.submit(score_seed, frozen_dir / entry["file"], models, samples) for entry in entries]
        for entry, future in zip(entries, futures):
            raw, head = future.result()
            combined = weights[0] * head + shared_score
            predicted = np.array(models)[combined.argmax(axis=1)]
            correct = int(np.count_nonzero(predicted == actual))
            results.append((entry["seed"], correct, len(samples), correct / len(samples)))
            seed_labels.append(predicted)
            scores.append(combined)
            if entry["seed"] == FIRST_SEED:
                decoder_raw = raw
            print(f"Seed {entry['seed']}: {correct}/{len(samples)}", flush=True)

    cumulative_cols = np.cumsum(scores, axis=0).argmax(axis=2)
    ensemble_cols = cumulative_cols[-1]
    ensemble = np.array(models)[ensemble_cols]
    decoder = joblib.load(frozen_dir / entries[0]["file"])
    ensemble_samples = bt4.scale_samples(samples, decoder["scaler"])
    predictions = [(s, str(label), float(decoder_raw[i, col]))
                   for i, (s, label, col) in enumerate(zip(ensemble_samples, ensemble, ensemble_cols))]
    accuracies = np.array([row[3] for row in results])
    counts = np.arange(1, len(results) + 1)
    cumulative_mean = accuracies.cumsum() / counts
    cumulative_correct = np.count_nonzero(np.array(models)[cumulative_cols] == actual, axis=1)
    tolerance = lock.get("stability_tolerance_wavs", TOLERANCE_WAVS)
    required = lock.get("min_stable_prefixes", MIN_STABLE_PREFIXES)
    mean_stable = first_stable_prefix(cumulative_mean, tolerance / len(samples), required)
    ensemble_stable = first_stable_prefix(cumulative_correct, tolerance, required)
    seeds = [row[0] for row in results]
    stats = {"total": len(samples), "test_speakers": sorted({s.speaker for s in samples}),
             "seeds": seeds, "acc_mean": float(cumulative_mean[-1]),
             "acc_std": float(np.std(accuracies, ddof=1)), "std_ddof": 1,
             "ensemble_correct": int(cumulative_correct[-1]), "decoder_seed": FIRST_SEED,
             "stability": {"tolerance_wavs": tolerance, "min_prefixes": required,
                           "mean_stable_from_count": mean_stable,
                           "ensemble_stable_from_count": ensemble_stable,
                           "both_stable_from_count": max(mean_stable, ensemble_stable)
                           if mean_stable is not None and ensemble_stable is not None else None},
             "train_wavs_audited": len(train_audio)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".bt4-seeds-") as folder:
        staged = Path(folder) / "results"
        correct = bt4.result_files(staged, predictions, decoder["models"], labels,
                                   f"BT4 · Ensemble {len(entries)} seed (Viterbi: HMM seed {FIRST_SEED})")
        if correct != stats["ensemble_correct"]:
            raise ValueError("Unexpected ensemble result count")
        bt4.write_csv(staged / "accuracy_by_seed.csv", ("seed", "correct", "total", "accuracy"), results)
        bt4.write_csv(staged / "convergence.csv",
                      ("seed_count", "last_seed", "acc_mean", "acc_std", "ensemble_correct",
                       "ensemble_accuracy", "ensemble_labels_different_from_final"),
                      ((k, seeds[k - 1], cumulative_mean[k - 1],
                        float(np.std(accuracies[:k], ddof=1)) if k > 1 else "",
                        cumulative_correct[k - 1], cumulative_correct[k - 1] / len(samples),
                        int(np.count_nonzero(cumulative_cols[k - 1] != ensemble_cols))) for k in counts))
        bt4.write_csv(staged / "seed_predictions.csv",
                      ("file", "speaker", "true_id", *(f"seed_{s}" for s in seeds), "ensemble_id"),
                      ((s.path, s.speaker, s.label, *(head[i] for head in seed_labels), ensemble[i])
                       for i, s in enumerate(samples)))
        (staged / "seed_metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        staged.rename(output)
    print(json.dumps(stats, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best", type=Path, default=RESULTS / "improved_no_leak")
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("train", help="Refit a fixed consecutive seed roster on A–T")
    fitting.add_argument("--output", type=Path, required=True)
    fitting.add_argument("--seed-count", type=int, default=5)
    fitting.add_argument("--reuse", type=Path, help="Previously frozen initial seed roster")
    fitting.add_argument("--jobs", type=int, choices=range(1, 17), default=5)
    testing = commands.add_parser("test", help="Evaluate the frozen seed roster and ensemble")
    testing.add_argument("--frozen", type=Path, required=True)
    testing.add_argument("--data", type=Path, required=True)
    testing.add_argument("--output", type=Path, required=True)
    testing.add_argument("--jobs", type=int, choices=range(1, 17), default=5)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "train":
            if args.seed_count < 2:
                parser.error("--seed-count must be at least 2")
            train(args.best, args.output, args.jobs, args.seed_count, args.reuse)
        else:
            evaluate(args.best, args.frozen, args.data, args.output, args.jobs)


if __name__ == "__main__":
    main()
