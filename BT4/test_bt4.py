"""Score labeled BT4 WAV files with the final ensemble or the original GMM-HMM."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "ket_qua"
MODEL = RESULTS / "model.joblib"
BEST = RESULTS / "improved_no_leak"
SEEDS = RESULTS / "seed_study"
TRAIN = ROOT / "data" / "train"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_input(data, audit_file_copies):
    wavs = sorted(wav for wav in data.rglob("*") if wav.is_file() and wav.suffix.lower() == ".wav")
    if not wavs:
        raise ValueError(f"No WAV files found in {data}")
    if not audit_file_copies:
        return len(wavs), None
    training_wavs = [wav for wav in TRAIN.rglob("*.wav") if wav.is_file()]
    training_by_hash = {sha256(wav): wav for wav in training_wavs}
    for wav in wavs:
        match = training_by_hash.get(sha256(wav))
        if match is not None:
            raise ValueError(f"Test WAV is an exact file copy of a training WAV: {wav} and {match}")
    return len(wavs), len(training_wavs)


def report(source, data, expected_total, checked_train, variant):
    metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    predictions = read_csv(source / "predictions.csv")
    errors = Counter((row["true_word"], row["predicted_word"])
                     for row in predictions if row["correct"] == "0")
    if expected_total != len(predictions) or expected_total != metrics["total"]:
        raise ValueError("Scored WAV count does not match the input folder")
    if expected_total - sum(errors.values()) != metrics["correct"]:
        raise ValueError("Prediction counts do not match metrics.json")

    speakers = Counter(row["speaker"] for row in predictions)
    correct_by_speaker = Counter(row["speaker"] for row in predictions if row["correct"] == "1")
    examples = {
        row["file"]: {"file": row["file"], "true_word": row["true_word"],
                      "predicted_word": row["predicted_word"]}
        for row in read_csv(source / "viterbi.csv")
    }
    if len(examples) != min(5, expected_total):
        raise ValueError("Unexpected number of Viterbi examples")

    if variant == "ensemble":
        study = json.loads((source / "seed_metrics.json").read_text(encoding="utf-8"))
        lock = SEEDS / "seed_lock.json"
        model = {"variant": variant, "seeds": study["seeds"], "decoder_seed": study["decoder_seed"],
                 "lock_file": lock.relative_to(ROOT).as_posix(), "lock_sha256": sha256(lock)}
        audit = {"distinct_decoded_train_wavs_checked": study["train_wavs_audited"]}
    else:
        run = json.loads(MODEL.with_name("run.json").read_text(encoding="utf-8"))
        model = {"variant": variant, "file": MODEL.relative_to(ROOT).as_posix(), "sha256": sha256(MODEL),
                 **{key: run[key] for key in ("mfcc_dimension", "states", "mixtures")}}
        audit = {"train_wavs_checked_for_exact_copies": checked_train}
    summary = {
        "test_folder": str(data),
        "model": model,
        "test": {"total": expected_total, "correct": metrics["correct"],
                 "incorrect": expected_total - metrics["correct"], "accuracy": metrics["accuracy"],
                 "speaker_count": len(speakers)},
        **audit,
        "by_speaker": [{"speaker": name, "total": count, "correct": correct_by_speaker[name]}
                       for name, count in sorted(speakers.items())],
        "top_confusions": [{"true_word": pair[0], "predicted_word": pair[1], "count": count}
                           for pair, count in errors.most_common(10)],
        "viterbi_examples": list(examples.values()),
    }
    (source / "bao_cao_test.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_folder", nargs="?", default=ROOT / "data" / "test", type=Path,
                        help="Folder containing labeled WAV files (default: data/test)")
    parser.add_argument("--model", choices=("ensemble", "baseline"), default="ensemble")
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=4,
                        help="Number of inference workers for the ensemble")
    parser.add_argument("--output", type=Path, help="New output directory for the results")
    args = parser.parse_args()
    data = args.test_folder.resolve()
    if not data.is_dir():
        parser.error(f"Test folder does not exist: {data}")
    if args.model == "ensemble":
        if not (BEST / "selection.json").is_file() or not (SEEDS / "seed_lock.json").is_file():
            parser.error("Missing frozen ensemble files in ket_qua")
        if not any(TRAIN.rglob("*.wav")):
            parser.error("Training WAV files are required in data/train for the overlap audit")
    elif not MODEL.is_file() or not MODEL.with_name("run.json").is_file():
        parser.error(f"Missing original model or training metadata in {MODEL.parent}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output or ROOT / "ket_qua" / "test_giang_vien" / timestamp).resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    try:
        expected_total, checked_train = check_input(data, args.model == "baseline")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".bt4-test-", dir=output.parent) as folder:
            staged = Path(folder) / "results"
            if args.model == "ensemble":
                command = [str(ROOT / "bt4_seed_study.py"), "--best", str(BEST), "test",
                           "--frozen", str(SEEDS), "--data", str(data), "--output", str(staged),
                           "--jobs", str(args.jobs)]
            else:
                command = [str(ROOT / "main.py"), "test", "--data", str(data),
                           "--model", str(MODEL), "--output", str(staged)]
            subprocess.run([sys.executable, *command], check=True)
            report(staged, data, expected_total, checked_train, args.model)
            staged.rename(output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"BT4: {error}\n")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
