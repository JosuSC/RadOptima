"""Pacientes de entrenamiento para PyTorch, con el azar atado a la semilla y a la época."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from radoptima.contracts import PatientSample, load_sample
from radoptima.data.augmentation import AugmentationSettings, TrainingCase, augment
from radoptima.data.tensors import TensorSpec, build_input, build_target
from radoptima.seeding import derive_seed

# Una época usa dos sorteos independientes: el orden de los pacientes y el aumento de cada uno
_ORDER, _AUGMENTATION, _BOOTSTRAP = range(3)


def load_from_split(path: Path, split: str) -> PatientSample:
    """Lee un paciente y comprueba su partición: el test nunca entra en el entrenamiento (P7)."""
    sample = load_sample(path)
    if sample.split != split:
        raise ValueError(f"{sample.patient_id} es de {sample.split} y aquí solo valen de {split}")
    return sample


class TrainingPatients(Dataset[TrainingCase]):
    """Casos listos para la red. Se piden por `(época, índice)`."""

    def __init__(
        self, paths: Sequence[Path], spec: TensorSpec, augmentation: AugmentationSettings, seed: int
    ) -> None:
        self._paths = list(paths)
        self._spec = spec
        self._augmentation = augmentation
        self._seed = seed

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, key: tuple[int, int]) -> TrainingCase:
        epoch, index = key
        sample = load_from_split(self._paths[index], "train")
        case = TrainingCase(
            build_input(sample, self._spec),
            build_target(sample, self._spec),
            sample.possible_dose_mask[np.newaxis],
        )
        generator = np.random.default_rng(derive_seed(self._seed, _AUGMENTATION, epoch, index))
        case = augment(case, self._spec, self._augmentation, generator)
        # PyTorch no admite las vistas invertidas del volteo ni las de solo lectura
        return TrainingCase(*(torch.from_numpy(np.array(volume)) for volume in case))


class EpochOrder(Sampler[tuple[int, int]]):
    """Recorre los pacientes en un orden que solo depende de la semilla y de `epoch`."""

    def __init__(self, n_patients: int, seed: int, bootstrap: bool) -> None:
        self._seed = seed
        self._patients = np.arange(n_patients)
        if bootstrap:
            generator = np.random.default_rng(derive_seed(seed, _BOOTSTRAP))
            self._patients = generator.choice(n_patients, n_patients, replace=True)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self._patients)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        generator = np.random.default_rng(derive_seed(self._seed, _ORDER, self.epoch))
        for index in generator.permutation(self._patients):
            yield self.epoch, int(index)


def build_loader(
    patients: TrainingPatients, order: EpochOrder, batch_size: int, workers: int, pin_memory: bool
) -> DataLoader[TrainingCase]:
    """Carga los casos en `workers` procesos, que siguen vivos entre épocas."""
    return DataLoader(
        patients,
        batch_size=batch_size,
        sampler=order,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=pin_memory,
        # Con el generador global, cargar datos cambiaría el dropout según el número de procesos
        generator=torch.Generator(),
    )
