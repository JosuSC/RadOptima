"""Una pasada de la red, igual para validar al entrenar y para todos los métodos (C4)."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from radoptima.models.unet import UNet3D


def mixed_precision(device: torch.device, enabled: bool) -> torch.autocast:
    """Precisión mixta en `float16`. Solo tiene efecto en GPU."""
    return torch.autocast(device.type, torch.float16, enabled=enabled and device.type == "cuda")


@torch.inference_mode()
def run_network(
    model: UNet3D, inputs: NDArray[np.float32], *, half_precision: bool
) -> NDArray[np.float32]:
    """Pasa por la red el tensor de C2, `(canales, x, y, z)`, y devuelve `(x, y, z)`.

    No cambia el modo de la red: de eso se encarga quien la usa.
    """
    device = next(model.parameters()).device
    batch = torch.from_numpy(np.ascontiguousarray(inputs)[np.newaxis]).to(device)
    with mixed_precision(device, half_precision):
        output = model(batch)
    return output[0, 0].float().cpu().numpy()
