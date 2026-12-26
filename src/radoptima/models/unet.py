"""U-Net 3D con dropout (T-014, SPEC-006): de la anatomía (C2) a la dosis normalizada."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from itertools import pairwise

import torch
from torch import Tensor, nn

NORMS = {"instance": partial(nn.InstanceNorm3d, affine=True), "batch": nn.BatchNorm3d}
DROPOUT_PLACES = ("bottleneck", "decoder")


class UNet3D(nn.Module):
    """U-Net 3D de `levels` niveles más el cuello de botella; los canales se duplican en cada uno.

    La salida no está limitada: puede ser algo negativa donde la dosis es casi 0.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        levels: int,
        base_channels: int,
        norm: str,
        dropout: float,
        dropout_in: Sequence[str],
    ) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError(f"levels: {levels} no es positivo")
        if norm not in NORMS:
            raise ValueError(f"norm: «{norm}» no es una de {tuple(NORMS)}")
        unknown = set(dropout_in) - set(DROPOUT_PLACES)
        if unknown:
            raise ValueError(f"dropout_in: {sorted(unknown)} no están entre {DROPOUT_PLACES}")
        # Lo que hace falta para reconstruir la red desde un checkpoint
        self.architecture = {
            "in_channels": in_channels,
            "levels": levels,
            "base_channels": base_channels,
            "norm": norm,
            "dropout": dropout,
            "dropout_in": list(dropout_in),
        }
        channels = [base_channels * 2**level for level in range(levels + 1)]
        rates = {place: dropout if place in dropout_in else 0.0 for place in DROPOUT_PLACES}
        self.encoder = nn.ModuleList(
            _block(before, after, norm) for before, after in pairwise([in_channels, *channels[:-1]])
        )
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = _block(channels[-2], channels[-1], norm, rates["bottleneck"])
        self.upsample = nn.ModuleList(
            nn.ConvTranspose3d(deep, shallow, kernel_size=2, stride=2)
            for deep, shallow in pairwise(reversed(channels))
        )
        self.decoder = nn.ModuleList(
            _block(2 * width, width, norm, rates["decoder"]) for width in reversed(channels[:-1])
        )
        self.head = nn.Conv3d(base_channels, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """De `(lote, canales, x, y, z)` a `(lote, 1, x, y, z)`."""
        factor = 2 ** len(self.encoder)
        if any(side % factor for side in x.shape[2:]):
            raise ValueError(f"El volumen {tuple(x.shape[2:])} debe ser múltiplo de {factor}")
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for upsample, block, skip in zip(self.upsample, self.decoder, reversed(skips), strict=True):
            x = block(torch.cat([upsample(x), skip], dim=1))
        return self.head(x)


def _block(before: int, after: int, norm: str, dropout: float = 0.0) -> nn.Sequential:
    """Dos convoluciones. El dropout, de canales completos, va entre ellas y no a la salida."""
    layers = [*_convolution(before, after, norm), *_convolution(after, after, norm)]
    if dropout > 0:
        layers.insert(len(layers) // 2, nn.Dropout3d(dropout))
    return nn.Sequential(*layers)


def _convolution(before: int, after: int, norm: str) -> list[nn.Module]:
    # Sin sesgo: la normalización ya tiene el suyo
    convolution = nn.Conv3d(before, after, kernel_size=3, padding=1, bias=False)
    return [convolution, NORMS[norm](after), nn.ReLU(inplace=True)]
