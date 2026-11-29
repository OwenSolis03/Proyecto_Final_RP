"""Extractores de atributos de capas intermedias congeladas (Transferencia · Unidad 6)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    resnet18,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.datos import preprocesar_imagen_gris

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def imagen_a_tensor_gris(
    ruta: Path | str,
    ppm_efectivo: float,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
) -> torch.Tensor:
    """Convierte una foto preprocesada (recorte 15%, 4.5 px/mm, gris normalizado) a tensor 1x3xHxW."""
    g = preprocesar_imagen_gris(
        ruta=ruta,
        ppm_efectivo=ppm_efectivo,
        margen=margen,
        ppm_objetivo=ppm_objetivo,
    )
    g_norm = (g - g.mean()) / (g.std() + 1e-6)
    g01 = np.clip((g_norm + 3.0) / 6.0, 0.0, 1.0).astype(np.float32)
    t = torch.from_numpy(g01)[None, None, :, :].repeat(1, 3, 1, 1)
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def extraer_embeddings_intermedios(
    rutas: list[str] | np.ndarray,
    ppms: list[float] | np.ndarray,
    margen: float = 0.15,
    ppm_objetivo: float = 4.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrae atributos congelados de capas intermedias (Global Average Pooling).

    Devuelve:
    - X_r18: ResNet18 layer2 + layer3 (384 atributos por foto)
    - X_eff: EfficientNet-B0 bloques 3 + 5 (152 atributos por foto)
    """
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r18 = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    eff = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).to(device).eval()

    feats_r18, feats_eff = [], []
    with torch.no_grad():
        for ruta, ppm in zip(rutas, ppms):
            t = imagen_a_tensor_gris(ruta, float(ppm), margen=margen, ppm_objetivo=ppm_objetivo).to(device)

            # ResNet18: capas intermedias layer2 (128) + layer3 (256)
            x = r18.layer1(r18.maxpool(r18.relu(r18.bn1(r18.conv1(t)))))
            l2 = r18.layer2(x)
            l3 = r18.layer3(l2)
            v_r18 = torch.cat([l2.mean(dim=(2, 3)), l3.mean(dim=(2, 3))], dim=1).squeeze(0).cpu().numpy()
            feats_r18.append(v_r18)

            # EfficientNet-B0: bloques intermedios 3 (40) + 5 (112)
            xe = t
            e3 = e5 = None
            for idx, blk in enumerate(eff.features):
                xe = blk(xe)
                if idx == 3:
                    e3 = xe.mean(dim=(2, 3))
                elif idx == 5:
                    e5 = xe.mean(dim=(2, 3))
            v_eff = torch.cat([e3, e5], dim=1).squeeze(0).cpu().numpy()
            feats_eff.append(v_eff)

    return np.asarray(feats_r18, dtype=np.float64), np.asarray(feats_eff, dtype=np.float64)


class EnsambleVisionIntermedias:
    """Ensamble 50/50 de Ridge sobre capas intermedias de ResNet18 (384) y EfficientNet-B0 (152)."""

    def __init__(
        self,
        n_r18: int = 384,
        alpha_r18: float = 1000.0,
        alpha_eff: float = 300.0,
        peso_r18: float = 0.5,
    ) -> None:
        self.n_r18 = n_r18
        self.alpha_r18 = alpha_r18
        self.alpha_eff = alpha_eff
        self.peso_r18 = peso_r18

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsambleVisionIntermedias":
        self.m_r18 = Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=self.alpha_r18))]
        ).fit(X[:, : self.n_r18], y)
        self.m_eff = Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=self.alpha_eff))]
        ).fit(X[:, self.n_r18 :], y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        p1 = self.m_r18.predict(X[:, : self.n_r18])
        p2 = self.m_eff.predict(X[:, self.n_r18 :])
        return self.peso_r18 * p1 + (1.0 - self.peso_r18) * p2
