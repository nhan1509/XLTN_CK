from dataclasses import dataclass
from pathlib import Path

import numpy as np
from hmmlearn.hmm import GMMHMM

from vowel_features import FEATURE_PROFILE, N_MFCC, TRIM_DB


VOWELS = tuple('aeiou')
SEED = 42
MODEL_ATTRIBUTES = ('startprob_', 'transmat_', 'weights_', 'means_', 'covars_')


@dataclass(frozen=True, order=True)
class Config:
    dimensions: int
    states: int
    mixtures: int


@dataclass
class VowelModels:
    config: Config
    mean: np.ndarray
    scale: np.ndarray
    models: dict[str, GMMHMM]

    @classmethod
    def fit(cls, samples: dict[str, list[np.ndarray]], config: Config):
        frames = np.concatenate([sequence[:, :config.dimensions]
                                 for sequences in samples.values() for sequence in sequences])
        frames = frames.astype(np.float64)
        mean = frames.mean(axis=0)
        scale = frames.std(axis=0)
        scale[scale == 0] = 1
        result = cls(config, mean, scale, {})

        for index, vowel in enumerate(VOWELS):
            sequences = [result.transform(sequence) for sequence in samples[vowel]]
            lengths = [len(sequence) for sequence in sequences]
            try:
                model = cls._new_model(config, SEED + index)
                model.fit(np.concatenate(sequences), lengths)
                if not all(np.isfinite(getattr(model, name)).all() for name in MODEL_ATTRIBUTES):
                    raise ValueError('Tham số HMM chứa giá trị không hữu hạn')
            except (ValueError, FloatingPointError) as error:
                raise ValueError(f'Huấn luyện /{vowel}/ thất bại: {error}') from error
            result.models[vowel] = model
        return result

    @staticmethod
    def _new_model(config: Config, seed: int) -> GMMHMM:
        model = GMMHMM(
            n_components=config.states,
            n_mix=config.mixtures,
            covariance_type='diag',
            n_iter=60,
            tol=0.01,
            random_state=seed,
            init_params='mcw',
            params='tmcw',
            transmat_prior=1.01,
            weights_prior=1.01,
            means_weight=0.01,
            covars_prior=-1.0,
            covars_weight=0.05,
        )
        # Each sequence starts in state 0. Transitions stay or move one state forward.
        model.startprob_ = np.zeros(config.states)
        model.startprob_[0] = 1.0
        model.transmat_ = np.eye(config.states) * 0.6 + np.eye(config.states, k=1) * 0.4
        model.transmat_[-1, -1] = 1.0
        return model

    def transform(self, features: np.ndarray) -> np.ndarray:
        return (features[:, :self.config.dimensions] - self.mean) / self.scale

    def predict(self, features: np.ndarray) -> tuple[str, dict[str, float]]:
        sequence = self.transform(features)
        scores = {vowel: float(self.models[vowel].score(sequence)) for vowel in VOWELS}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError('Mô hình trả về log-likelihood không hữu hạn')
        return max(scores, key=scores.__getitem__), scores

    def save(self, path: Path) -> None:
        arrays = {
            'config': [self.config.dimensions, self.config.states, self.config.mixtures],
            'mean': self.mean,
            'scale': self.scale,
            'trim_db': TRIM_DB,
            'feature_profile': FEATURE_PROFILE,
        }
        for vowel, model in self.models.items():
            for name in MODEL_ATTRIBUTES:
                arrays[f'{vowel}_{name}'] = getattr(model, name)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as arrays:
            if ('feature_profile' not in arrays or arrays['feature_profile'].item() != FEATURE_PROFILE or
                    'trim_db' not in arrays or arrays['trim_db'].item() != TRIM_DB):
                raise ValueError(f'Mô hình {path} dùng cách tiền xử lý khác với phiên bản hiện tại')

            config = Config(*map(int, arrays['config']))
            if (config.dimensions not in (N_MFCC, 2 * N_MFCC, 3 * N_MFCC)
                    or config.states not in (3, 4, 5) or config.mixtures not in (1, 2, 3)):
                raise ValueError(f'Cấu hình trong mô hình {path} nằm ngoài dải thử nghiệm của Bài 3')
            result = cls(config, arrays['mean'], arrays['scale'], {})
            for vowel in VOWELS:
                model = GMMHMM(n_components=config.states, n_mix=config.mixtures, covariance_type='diag')
                model.n_features = config.dimensions
                for name in MODEL_ATTRIBUTES:
                    setattr(model, name, arrays[f'{vowel}_{name}'])
                result.models[vowel] = model
        return result
