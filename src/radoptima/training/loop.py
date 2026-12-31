"""Bucle de entrenamiento reanudable de la línea base (T-015, SPEC-009)."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from radoptima.contracts import CohortAccuracy, DosePrediction
from radoptima.data.augmentation import AugmentationSettings
from radoptima.data.tensors import TensorSpec, build_input, restore_dose
from radoptima.evaluation.accuracy import evaluate_accuracy, summarize_accuracy
from radoptima.models import Checkpoint, UNet3D, mixed_precision, run_network, save_checkpoint
from radoptima.seeding import derive_seed, seed_everything
from radoptima.training.dataset import EpochOrder, TrainingPatients, build_loader, load_from_split

BEST, LAST = "best.pt", "last.pt"


@dataclass(frozen=True, kw_only=True)
class TrainingSettings:
    """Hiperparámetros. Sus valores están en `configs/train/default.yaml`."""

    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    mixed_precision: bool
    validate_every: int
    workers: int
    bootstrap: bool
    seed: int


@dataclass(frozen=True)
class EpochReport:
    """Resultado de una época. `validation` es `None` si en esa época no se valida."""

    epoch: int
    train_loss: float
    learning_rate: float
    seconds: float
    peak_memory_gb: float | None
    validation: CohortAccuracy | None
    best_dose_score: float


def fit(
    model: UNet3D,
    train: Sequence[Path],
    validation: Sequence[Path],
    spec: TensorSpec,
    augmentation: AugmentationSettings,
    settings: TrainingSettings,
    folder: Path,
    resume: Checkpoint | None = None,
) -> Iterator[EpochReport]:
    """Entrena `model` y devuelve un informe al terminar cada época, ya guardada en `folder`.

    Para continuar un entrenamiento, `resume` es su `last.pt` y `model`, la red que contiene.
    """
    device = next(model.parameters()).device
    on_gpu = device.type == "cuda"
    patients = TrainingPatients(train, spec, augmentation, settings.seed)
    order = EpochOrder(len(patients), settings.seed, settings.bootstrap)
    loader = build_loader(patients, order, settings.batch_size, settings.workers, on_gpu)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=settings.mixed_precision and on_gpu)
    stateful = {"optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}
    done, best = 0, math.inf
    if resume is not None:
        done, best = resume.epoch, resume.training_state["best_dose_score"]
        for name, part in stateful.items():
            part.load_state_dict(resume.training_state[name])

    for epoch in range(done + 1, settings.epochs + 1):
        start = time.perf_counter()
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(device)
        order.epoch = epoch
        seed_everything(derive_seed(settings.seed, epoch))  # el dropout de esta época
        learning_rate = optimizer.param_groups[0]["lr"]

        model.train()
        losses = []
        for inputs, target, mask in loader:
            with mixed_precision(device, settings.mixed_precision):
                output = model(inputs.to(device, non_blocking=True))
            loss = masked_l1(output, target.to(device), mask.to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        scheduler.step()
        train_loss = torch.stack(losses).mean().item()
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Época {epoch}: la pérdida es {train_loss}. Prueba con un lr menor")

        accuracy = None
        if epoch % settings.validate_every == 0 or epoch == settings.epochs:
            accuracy = validate(model, validation, spec, half_precision=settings.mixed_precision)
            if accuracy.dose_score < best:
                best = accuracy.dose_score
                save_checkpoint(folder / BEST, model, epoch)
        state = {name: part.state_dict() for name, part in stateful.items()}
        save_checkpoint(folder / LAST, model, epoch, {**state, "best_dose_score": best})
        yield EpochReport(
            epoch=epoch,
            train_loss=train_loss,
            learning_rate=learning_rate,
            seconds=time.perf_counter() - start,
            peak_memory_gb=torch.cuda.max_memory_allocated(device) / 1e9 if on_gpu else None,
            validation=accuracy,
            best_dose_score=best,
        )


def masked_l1(output: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Error absoluto medio en la región válida de cada paciente, y media entre pacientes."""
    error = (output.float() - target).abs() * mask
    axes = (1, 2, 3, 4)
    return (error.sum(axes) / mask.sum(axes)).mean()


def validate(
    model: UNet3D, paths: Sequence[Path], spec: TensorSpec, *, half_precision: bool
) -> CohortAccuracy:
    """Exactitud en validación, con el dropout apagado y las métricas oficiales."""
    model.eval()
    patients = []
    for path in paths:
        sample = load_from_split(path, "validation")
        output = run_network(model, build_input(sample, spec), half_precision=half_precision)
        prediction = DosePrediction(
            patient_id=sample.patient_id,
            method="deterministic",
            n_samples=1,
            mean_gy=restore_dose(output, sample, spec),
        )
        patients.append(evaluate_accuracy(sample, prediction))
    return summarize_accuracy(patients)
