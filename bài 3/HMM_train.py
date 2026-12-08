import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from report import write_csv, write_report, write_validation_report
from vowel_features import N_MFCC, extract_features
from vowel_models import SEED, VOWELS, Config, VowelModels


HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results' / 'full_train'
TRAIN_DIR = 'NguyenAmHuanLuyen-16k'
TEST_DIR = 'NguyenAmKiemThu-16k'
N_FOLDS = 7
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)


@dataclass
class Recording:
    path: Path
    features: np.ndarray

    @property
    def speaker(self) -> str:
        return self.path.parent.name

    @property
    def label(self) -> str:
        return self.path.stem.lower()

    @property
    def name(self) -> str:
        return f'{self.speaker}/{self.path.name}'


def load_recordings(root: Path) -> list[Recording]:
    speakers = sorted(path for path in root.iterdir() if path.is_dir())
    if not speakers:
        raise ValueError(f'Không tìm thấy thư mục người nói trong {root}')

    recordings = []
    for speaker in speakers:
        files = sorted(path for path in speaker.iterdir() if path.is_file() and path.suffix.lower() == '.wav')
        if sorted(path.stem.lower() for path in files) != list(VOWELS):
            raise ValueError(f'{speaker}: cần đúng 5 tệp a.wav, e.wav, i.wav, o.wav, u.wav')
        recordings.extend(Recording(path, extract_features(path)) for path in files)
    return recordings


def save_mfcc(path: Path, recordings: list[Recording]) -> None:
    np.savez_compressed(path, **{item.name: item.features[:, :N_MFCC] for item in recordings})


def fit_model(recordings: list[Recording], config: Config) -> VowelModels:
    samples = {vowel: [] for vowel in VOWELS}
    for item in recordings:
        samples[item.label].append(item.features)
    return VowelModels.fit(samples, config)


def predict_batch(model: VowelModels, recordings: list[Recording]) -> list[dict]:
    rows = []
    for item in recordings:
        label, scores = model.predict(item.features)
        rows.append({
            'ten_file': item.name,
            'nhan_that': f'/{item.label}/',
            'nhan_du_doan': f'/{label}/',
            'ket_qua': 'Đúng' if label == item.label else 'Sai',
            **{f'log_likelihood_{vowel}': f'{score:.10f}' for vowel, score in scores.items()},
        })
    return rows


def score_config(config: Config, partitions: list[tuple[list[Recording], list[Recording]]]) -> list[int]:
    counts = []
    with threadpool_limits(limits=1):
        for fit, validation in partitions:
            model = fit_model(fit, config)
            counts.append(sum(model.predict(item.features)[0] == item.label for item in validation))
    return counts


def select_config(train: list[Recording], output: Path, workers: int) -> tuple[Config, int, int]:
    speakers = sorted({item.speaker for item in train})
    if len(speakers) < 2:
        raise ValueError('Cần tối thiểu hai người nói để chạy validation theo người nói')
    shuffled = np.random.default_rng(SEED).permutation(speakers)
    folds = [set(group.tolist()) for group in np.array_split(shuffled, min(N_FOLDS, len(speakers)))]
    partitions = [([item for item in train if item.speaker not in fold],
                   [item for item in train if item.speaker in fold]) for fold in folds]
    write_csv(output / 'folds.csv', [
        {'fold': index, 'ma_nguoi_noi': speaker}
        for index, fold in enumerate(folds, 1) for speaker in sorted(fold)
    ])

    configs = [Config(*values) for values in product((13, 26, 39), (3, 4, 5), (1, 2, 3))]
    evaluate = partial(score_config, partitions=partitions)
    ranking = []
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        if pool:
            jobs = {pool.submit(evaluate, config): config for config in configs}
            results = ((jobs[job], job.result()) for job in as_completed(jobs))
        else:
            results = ((config, evaluate(config)) for config in configs)
        for index, (config, counts) in enumerate(results, 1):
            correct = sum(counts)
            ranking.append((config, correct, counts))
            print(f'[{index:02d}/{len(configs)}] {config.dimensions}/{config.states}/{config.mixtures} · '
                  f'{correct}/{len(train)} ({correct / len(train):.2%})', flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)

    # Prefer fewer Gaussian components on a tie, then fewer features and states.
    ranking.sort(key=lambda item: (-item[1], item[0].states * item[0].mixtures, item[0]))
    selected, correct, _ = ranking[0]
    rows = [
        {'n_mfcc': config.dimensions, 'n_states': config.states, 'n_mixes': config.mixtures,
         **{f'fold_{index}_accuracy_pct': f'{100 * n / len(validation):.2f}'
            for index, (n, (_, validation)) in enumerate(zip(counts, partitions), 1)},
         'so_dung': count, 'tong_so': len(train), 'accuracy_validation_pct': f'{100 * count / len(train):.4f}',
         'duoc_chon': int(config == selected)}
        for config, count, counts in ranking
    ]
    write_validation_report(output, rows, len(folds))
    return selected, correct, len(folds)


def train_full(dataset: Path, output: Path, workers: int) -> None:
    train = load_recordings(dataset / TRAIN_DIR)
    train_speakers = {item.speaker for item in train}
    output.mkdir(parents=True, exist_ok=True)
    print(f'Chọn cấu hình bằng validation trên {len(train)} file của {len(train_speakers)} người.', flush=True)
    config, validation_correct, folds = select_config(train, output, workers)

    print(f'Huấn luyện lại trên toàn bộ {len(train)} file của {len(train_speakers)} người. '
          f'Mỗi HMM học {len(train_speakers)} file.', flush=True)
    print(f'Cấu hình N_MFCC={config.dimensions}, nStates={config.states}, nMixes={config.mixtures}', flush=True)
    model = fit_model(train, config)
    test = load_recordings(dataset / TEST_DIR)
    test_speakers = {item.speaker for item in test}
    if train_speakers & test_speakers:
        raise ValueError('Có mã người nói xuất hiện trong cả train và test')

    rows = predict_batch(model, test)

    save_mfcc(output / 'train_mfcc.npz', train)
    save_mfcc(output / 'test_mfcc.npz', test)
    write_csv(output / 'test_predictions.csv', rows)
    write_report(output, model, test[0], rows, len(train), len(train_speakers), len(test_speakers),
                 validation_correct, folds)
    model.save(output / 'models.npz')
    print(f'Kết quả ở {output}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Nhận diện năm nguyên âm bằng MFCC và GMM-HMM')
    parser.add_argument('--dataset', type=Path, default=HERE.parent / 'Dataset_vowels')
    parser.add_argument('--output', type=Path, default=RESULTS)
    commands = parser.add_subparsers(dest='command')
    train = commands.add_parser('train', help='Thử 27 cấu hình, huấn luyện lại cấu hình thắng rồi kiểm thử')
    train.add_argument('--workers', type=int, default=DEFAULT_WORKERS, help='Số tiến trình chạy validation')
    predict = commands.add_parser('predict', help='Dự đoán một file WAV bằng mô hình đã lưu')
    predict.add_argument('wav', type=Path)
    args = parser.parse_args()
    workers = getattr(args, 'workers', DEFAULT_WORKERS)
    if workers < 1:
        parser.error('--workers phải từ 1 trở lên')

    try:
        with threadpool_limits(limits=1):
            if args.command == 'predict':
                model = VowelModels.load(args.output / 'models.npz')
                label, scores = model.predict(extract_features(args.wav))
                print(f'Dự đoán: /{label}/')
                for vowel, score in scores.items():
                    print(f'/{vowel}/: {score:.6f}')
            else:
                train_full(args.dataset, args.output, workers)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Lỗi: {error}\n')


if __name__ == '__main__':
    main()
