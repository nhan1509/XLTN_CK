import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from report import write_csv, write_report
from vowel_features import N_MFCC, mfcc_frames, with_deltas
from vowel_models import SEED, VOWELS, Config, VowelModels


HERE = Path(__file__).resolve().parent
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


def load_recordings(root: Path, expected_speakers: int) -> list[Recording]:
    speakers = sorted(path for path in root.iterdir() if path.is_dir())
    if len(speakers) != expected_speakers:
        raise ValueError(f'{root}: cần {expected_speakers} người, tìm thấy {len(speakers)}')
    recordings = []
    for speaker in speakers:
        files = sorted(path for path in speaker.iterdir() if path.is_file() and path.suffix.lower() == '.wav')
        if sorted(path.stem.lower() for path in files) != list(VOWELS):
            raise ValueError(f'{speaker}: cần đúng 5 tệp a.wav, e.wav, i.wav, o.wav, u.wav')
        for path in files:
            recordings.append(Recording(path, with_deltas(mfcc_frames(path))))
    return recordings


def save_mfcc(path: Path, recordings: list[Recording]) -> None:
    np.savez_compressed(path, **{item.name: item.features[:, :N_MFCC] for item in recordings})


def split_folds(recordings: list[Recording]) -> list[set[str]]:
    speakers = sorted({item.speaker for item in recordings})
    shuffled = np.random.default_rng(SEED).permutation(speakers)
    return [set(group.tolist()) for group in np.split(shuffled, N_FOLDS)]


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
            **{f'log_likelihood_{v}': f'{scores[v]:.10f}' for v in VOWELS},
        })
    return rows


def correct_count(rows: list[dict]) -> int:
    return sum(row['nhan_that'] == row['nhan_du_doan'] for row in rows)


def validate_config(config: Config, partitions: list[tuple[list[Recording], list[Recording]]]) -> list[int]:
    # Limit BLAS threads per worker to avoid oversubscribing the CPU.
    with threadpool_limits(limits=1):
        return [correct_count(predict_batch(fit_model(fit, config), validation)) for fit, validation in partitions]


def run_experiment(dataset: Path, output: Path, smoke: bool, workers: int = 1) -> None:
    output.mkdir(parents=True, exist_ok=True)
    print('Trích MFCC theo khung từ 140 file train...', flush=True)
    train = load_recordings(dataset / TRAIN_DIR, expected_speakers=28)
    save_mfcc(output / 'train_mfcc.npz', train)
    folds = split_folds(train)

    if smoke:
        fit = [item for item in train if item.speaker not in folds[0]]
        validation = [item for item in train if item.speaker in folds[0]]
        config = Config(13, 3, 1)
        rows = predict_batch(fit_model(fit, config), validation)
        write_csv(output / 'validation_predictions.csv', rows)
        print(f'Smoke 13/3/1: train {len(fit)} file, validation đúng {correct_count(rows)}/{len(rows)} file.')
        return

    write_csv(output / 'folds.csv', [
        {'fold': index, 'ma_nguoi_noi': speaker}
        for index, fold in enumerate(folds, 1)
        for speaker in sorted(fold)
    ])
    partitions = [
        ([item for item in train if item.speaker not in fold],
         [item for item in train if item.speaker in fold])
        for fold in folds
    ]
    configs = [Config(*values) for values in product((13, 26, 39), (3, 4, 5), (1, 2, 3))]
    evaluate = partial(validate_config, partitions=partitions)
    ranking = []
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        results = pool.map(evaluate, configs) if pool else map(evaluate, configs)
        for index, (config, counts) in enumerate(zip(configs, results), 1):
            correct = sum(counts)
            ranking.append((config, correct, counts))
            print(f'[{index:02d}/27] {config.dimensions}/{config.states}/{config.mixtures}: '
                  f'{correct}/{len(train)} ({correct / len(train):.2%})', flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)

    # Equal accuracy is resolved by fewer total Gaussian components, then fewer features.
    ranking.sort(key=lambda item: (-item[1], item[0].states * item[0].mixtures, item[0]))
    selected, validation_correct, _ = ranking[0]
    write_csv(output / 'validation.csv', [
        {'n_mfcc': config.dimensions, 'n_states': config.states, 'n_mixes': config.mixtures,
         **{f'fold_{index}_accuracy_pct': f'{100 * count / len(partitions[index - 1][1]):.2f}'
            for index, count in enumerate(counts, 1)},
         'so_dung': correct, 'tong_so': len(train), 'accuracy_validation_pct': f'{100 * correct / len(train):.4f}',
         'duoc_chon': int(config == selected)}
        for config, correct, counts in ranking
    ])

    print(f'Huấn luyện lại trên toàn bộ {len(train)} file với {selected}...', flush=True)
    model = fit_model(train, selected)
    model.save(output / 'models.npz')
    test = load_recordings(dataset / TEST_DIR, expected_speakers=14)
    if {item.speaker for item in train} & {item.speaker for item in test}:
        raise ValueError('Có mã người nói xuất hiện trong cả train và test')
    save_mfcc(output / 'test_mfcc.npz', test)
    rows = predict_batch(model, test)
    write_csv(output / 'test_predictions.csv', rows)

    write_report(output, model, test[0], rows, validation_correct, len(train))
    correct = correct_count(rows)
    print(f'Test: đúng {correct}/{len(rows)} file ({correct / len(rows):.2%}). Kết quả ở {output}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Nhận diện năm nguyên âm từ file WAV bằng MFCC + GMM-HMM')
    parser.add_argument('--dataset', type=Path, default=HERE.parent / 'Dataset_vowels')
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('smoke', help='Thử cấu hình 13/3/1 trên fold đầu tiên')
    train = commands.add_parser('train', help='Chạy 27 cấu hình × 7 fold, huấn luyện lại và kiểm thử')
    train.add_argument('--workers', type=int, default=DEFAULT_WORKERS, help='Số tiến trình chạy validation')
    predict = commands.add_parser('predict', help='Dự đoán một file WAV bằng mô hình đã lưu')
    predict.add_argument('wav', type=Path)
    args = parser.parse_args()

    try:
        with threadpool_limits(limits=1):
            if args.command == 'predict':
                model = VowelModels.load(args.output / 'models.npz')
                label, scores = model.predict(with_deltas(mfcc_frames(args.wav)))
                print(f'Dự đoán: /{label}/')
                for vowel, score in scores.items():
                    print(f'/{vowel}/: {score:.6f}')
            else:
                smoke = args.command == 'smoke'
                output = args.output / 'smoke' if smoke else args.output
                workers = 1 if smoke else args.workers
                if workers < 1:
                    parser.error('--workers phải từ 1 trở lên')
                run_experiment(args.dataset, output, smoke, workers)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Lỗi: {error}\n')


if __name__ == '__main__':
    main()
