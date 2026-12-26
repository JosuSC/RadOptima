"""Predicciones guardadas sin usar la red, para probar las etapas que las leen."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from radoptima.contracts import DosePrediction, save_prediction, save_sample

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture
def predicted(tmp_path, make_sample):
    """Guarda una predicción de 8 pacientes como la deja `radoptima predict`."""

    def build(
        *overrides,
        method="mc_dropout",
        missing_organs=None,
        run_id="prediccion",
        split="validation",
        seeds=range(8),
    ):
        options = [f"dataset.splits.{split}={len(seeds)}", f"predict.split={split}"]
        options += [f"uncertainty={method}", *overrides]
        with initialize_config_dir(str(CONFIGS), version_base="1.3"):
            config = OmegaConf.to_container(compose("config", overrides=options))
        del config["train"], config["calibrate"]
        folder = tmp_path / "results" / "predictions" / run_id
        for seed in seeds:
            generator = np.random.default_rng(seed)
            std = generator.uniform(0.5, 3, (16,) * 3)
            dose = 50 + (1 + seed % 8 / 4) * std * generator.standard_normal(std.shape)
            missing = (missing_organs or {}).get(seed, ())
            sample = make_sample(seed=seed, split=split, missing=missing, dose_gy=dose)
            save_sample(sample, tmp_path / "data/processed" / split / f"pt_{seed}.npz")
            region = sample.possible_dose_mask
            prediction = DosePrediction(
                patient_id=f"pt_{seed}",
                method=method,
                n_samples=1 if method == "deterministic" else 30,
                mean_gy=50.0 * region,
                std_gy=None if method == "deterministic" else std * region,
            )
            save_prediction(prediction, region, folder / f"pt_{seed}.npz")
        (folder / "config.yaml").write_text(OmegaConf.to_yaml(config), encoding="utf-8")
        return folder

    return build
