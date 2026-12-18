"""
Регистр моделей сегментации и функций потерь.
Содержит архитектуры на базе segmentation-models-pytorch и комбинированные лоссы
для оптимизации связности дорожной сети.
"""

from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from src.utils.loss_cldice import soft_dice_cldice
from .SegNet import SegNet

# ==========================================
# РЕЕСТР ПРЕСЕТОВ ФУНКЦИЙ ПОТЕРЬ
# ==========================================

LOSS_PRESETS: Dict[str, Dict[str, Any]] = {
    "bce": {},
    "squared_dice": {},
    "tversky": {"beta": 0.4},
    "bce_tversky": {
        "beta": 0.4,
        "bce_weight": 0.4,
        "tversky_weight": 0.6,
    },
    "bce_cldice": {
        "bce_weight": 0.35,
        "cldice_alpha": 0.5,
        "cldice_iter": 10,
    },
    "bce_tversky_cldice": {
        "beta": 0.2,
        "bce_weight": 0.35,
        "tversky_weight": 0.5,
        "cldice_weight": 0.15,
        "cldice_alpha": 0.5,
        "cldice_iter": 10,
    },
    "focal_cldice": {
        "focal_weight": 0.4,
        "focal_alpha": 0.75,
        "focal_gamma": 2.0,
        "cldice_alpha": 0.5,
        "cldice_iter": 10,
    },
    "focal_tversky_cldice": {
        "beta": 0.2,
        "tversky_weight": 0.35,
        "cldice_weight": 0.25,
        "focal_weight": 0.4,
        "focal_alpha": 0.75,
        "focal_gamma": 2.0,
        "cldice_alpha": 0.5,
        "cldice_iter": 10,
    },
}


# ==========================================
# МОДЕЛИ СЕГМЕНТАЦИИ
# ==========================================

class UNet(nn.Module):
    """UNet с энкодером ResNet34."""

    def __init__(
            self,
            num_classes: int = 1,
            sigmoid_bool: bool = True,
            freeze_encoder: bool = False,
            decoder_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sigmoid_bool = sigmoid_bool
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None,
            decoder_dropout=decoder_dropout,
        )
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return torch.sigmoid(logits) if self.sigmoid_bool else logits


class LinkNet34(nn.Module):
    """LinkNet с энкодером ResNet34."""

    def __init__(
            self,
            num_classes: int = 1,
            sigmoid_bool: bool = True,
            freeze_encoder: bool = False,
            decoder_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sigmoid_bool = sigmoid_bool
        self.model = smp.Linknet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None,
            decoder_dropout=decoder_dropout,
        )
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return torch.sigmoid(logits) if self.sigmoid_bool else logits


class DLinkNet34(nn.Module):
    """D-LinkNet с энкодером ResNet34."""

    def __init__(
            self,
            num_classes: int = 1,
            sigmoid_bool: bool = True,
            freeze_encoder: bool = False,
            decoder_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sigmoid_bool = sigmoid_bool
        self.model = smp.Linknet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None,
            decoder_dropout=decoder_dropout,
        )
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return torch.sigmoid(logits) if self.sigmoid_bool else logits


class NL_LinkNet_EGaussian(nn.Module):
    """NL-LinkNet с Gaussian attention и энкодером ResNet34."""

    def __init__(
            self,
            num_classes: int = 1,
            sigmoid_bool: bool = True,
            freeze_encoder: bool = False,
            decoder_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sigmoid_bool = sigmoid_bool
        self.model = smp.Linknet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None,
            decoder_dropout=decoder_dropout,
        )
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return torch.sigmoid(logits) if self.sigmoid_bool else logits


class FPN_ResNet34(nn.Module):
    """FPN с энкодером ResNet34."""

    def __init__(
            self,
            num_classes: int = 1,
            sigmoid_bool: bool = True,
            freeze_encoder: bool = False,
            decoder_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sigmoid_bool = sigmoid_bool
        self.model = smp.FPN(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None,
            decoder_dropout=decoder_dropout,
        )
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return torch.sigmoid(logits) if self.sigmoid_bool else logits


class FPN_ResNet18(nn.Module):
    def __init__(
            self,
            num_classes: int = 1,
            sigmoid_bool: bool = True,
            freeze_encoder: bool = False,
            decoder_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sigmoid_bool = sigmoid_bool
        self.model = smp.FPN(
            encoder_name="resnet18", # Легче и быстрее
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None,
            decoder_dropout=decoder_dropout
        )
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False

    def forward(self, x):
        logits = self.model(x)
        return torch.sigmoid(logits) if self.sigmoid_bool else logits


# ==========================================
# КОМБИНИРОВАННЫЕ ФУНКЦИИ ПОТЕРЬ
# ==========================================

class Losses:
    """
    Универсальный класс функций потерь с поддержкой комбинаций BCE, Tversky, ClDice и Focal.

    Параметры конкретного режима берутся из LOSS_PRESETS. Ручная передача весов
    через конструктор возможна, но значения из пресета имеют приоритет при вызове.
    """

    def __init__(
            self,
            beta: float = 0.4,
            bce_weight: float = 0.4,
            tversky_weight: float = 0.35,
            cldice_weight: float = 0.25,
            focal_weight: float = 0.4,
            cldice_alpha: float = 0.5,
            cldice_iter: int = 10,
            focal_alpha: float = 0.75,
            focal_gamma: float = 2.0,
            bce_label_smoothing: float = 0.0,
            bce_pos_weight: Optional[torch.Tensor] = None,
    ) -> None:
        # Базовые параметры (используются если не перекрыты пресетом)
        self._defaults = {
            "beta": beta,
            "bce_weight": bce_weight,
            "tversky_weight": tversky_weight,
            "cldice_weight": cldice_weight,
            "focal_weight": focal_weight,
            "cldice_alpha": cldice_alpha,
            "cldice_iter": cldice_iter,
            "focal_alpha": focal_alpha,
            "focal_gamma": focal_gamma,
            "bce_label_smoothing": bce_label_smoothing,
            "bce_pos_weight": bce_pos_weight,
        }

    def _get_params(self, loss_name: str) -> Dict[str, Any]:
        """Возвращает параметры для указанного режима, объединяя дефолты и пресет."""
        params = dict(self._defaults)
        if loss_name in LOSS_PRESETS:
            params.update(LOSS_PRESETS[loss_name])
        return params

    def _bce(self, outputs: torch.Tensor, labels: torch.Tensor, smoothing: float, pos_weight) -> torch.Tensor:
        if smoothing > 0.0:
            smooth_labels = labels * (1.0 - smoothing) + (1.0 - labels) * smoothing
        else:
            smooth_labels = labels
        return F.binary_cross_entropy_with_logits(outputs, smooth_labels, pos_weight=pos_weight)

    def _squared_dice(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(outputs)
        intersection = (probs * labels).sum()
        union = (probs ** 2).sum() + (labels ** 2).sum()
        return 1.0 - (2.0 * intersection + 1e-6) / (union + 1e-6)

    def _tversky(self, outputs: torch.Tensor, labels: torch.Tensor, beta: float) -> torch.Tensor:
        probs = torch.sigmoid(outputs)
        tp = (probs * labels).sum()
        fp = (probs * (1 - labels)).sum()
        fn = ((1 - probs) * labels).sum()
        return 1.0 - tp / (tp + beta * fp + (1 - beta) * fn + 1e-6)

    def _cldice(self, outputs: torch.Tensor, labels: torch.Tensor, alpha: float, iter_: int) -> torch.Tensor:
        probs = torch.sigmoid(outputs)
        loss_fn = soft_dice_cldice(iter_=iter_, alpha=alpha)
        return loss_fn(labels, probs)

    def _focal(self, outputs: torch.Tensor, labels: torch.Tensor, alpha: float, gamma: float) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(outputs, labels, reduction="none")
        probs = torch.sigmoid(outputs)
        pt = torch.where(labels == 1, probs, 1 - probs)
        focal_weight = alpha * (1 - pt) ** gamma
        return (focal_weight * bce).mean()

    def __call__(self, labels: torch.Tensor, outputs: torch.Tensor, loss_name: str) -> torch.Tensor:
        p = self._get_params(loss_name)

        if loss_name == "bce":
            return self._bce(outputs, labels, p["bce_label_smoothing"], p["bce_pos_weight"])
        elif loss_name == "squared_dice":
            return self._squared_dice(outputs, labels)
        elif loss_name == "tversky":
            return self._tversky(outputs, labels, p["beta"])
        elif loss_name == "bce_tversky":
            return (p["bce_weight"] * self._bce(outputs, labels, p["bce_label_smoothing"], p["bce_pos_weight"]) +
                    p["tversky_weight"] * self._tversky(outputs, labels, p["beta"]))
        elif loss_name == "bce_cldice":
            return (p["bce_weight"] * self._bce(outputs, labels, p["bce_label_smoothing"], p["bce_pos_weight"]) +
                    (1 - p["bce_weight"]) * self._cldice(outputs, labels, p["cldice_alpha"], p["cldice_iter"]))
        elif loss_name == "bce_tversky_cldice":
            return (p["bce_weight"] * self._bce(outputs, labels, p["bce_label_smoothing"], p["bce_pos_weight"]) +
                    p["tversky_weight"] * self._tversky(outputs, labels, p["beta"]) +
                    p["cldice_weight"] * self._cldice(outputs, labels, p["cldice_alpha"], p["cldice_iter"]))
        elif loss_name == "focal_cldice":
            return (p["focal_weight"] * self._focal(outputs, labels, p["focal_alpha"], p["focal_gamma"]) +
                    (1 - p["focal_weight"]) * self._cldice(outputs, labels, p["cldice_alpha"], p["cldice_iter"]))
        elif loss_name == "focal_tversky_cldice":
            return (p["focal_weight"] * self._focal(outputs, labels, p["focal_alpha"], p["focal_gamma"]) +
                    p["tversky_weight"] * self._tversky(outputs, labels, p["beta"]) +
                    p["cldice_weight"] * self._cldice(outputs, labels, p["cldice_alpha"], p["cldice_iter"]))
        else:
            available = ", ".join(f"'{k}'" for k in LOSS_PRESETS)
            raise ValueError(f"Неизвестная функция потерь: '{loss_name}'. Доступны: {available}")