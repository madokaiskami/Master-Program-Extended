"""PyTorch EEG deep learning baselines and DANN scaffolding."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
from torch import nn

logger = logging.getLogger(__name__)


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return grad_output.neg().mul(ctx.lambda_), None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_: float = 1.0) -> None:
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return GradientReversal.apply(inputs, self.lambda_)


class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        dropout: float = 0.5,
        f1: int = 8,
        d: int = 2,
        f2: int = 16,
        kernel_length: int = 64,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples

        self.features = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(f1 * d, f2, (1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        self.feature_dim = self._infer_feature_dim()
        self.classifier = nn.Linear(self.feature_dim, n_classes)

    def _infer_feature_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_samples)
            feats = self.features(dummy)
            return int(feats.flatten(start_dim=1).shape[1])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        feats = self.features(x)
        return feats.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


class CnnGruNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_samples = int(n_samples)
        self.hidden_dim = int(hidden_dim)

        self.stem = nn.Sequential(
            nn.Conv1d(self.n_channels, self.hidden_dim, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
        )
        self.temporal = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Linear(self.hidden_dim, int(n_classes))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h.transpose(1, 2)
        out, _ = self.temporal(h)
        return out[:, -1, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class _TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.Dropout(float(dropout)),
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class CnnTcnNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_samples = int(n_samples)
        self.hidden_dim = int(hidden_dim)

        self.stem = nn.Sequential(
            nn.Conv1d(self.n_channels, self.hidden_dim, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(),
        )
        self.tcn = nn.Sequential(
            _TemporalBlock(self.hidden_dim, dilation=1, dropout=float(dropout)),
            _TemporalBlock(self.hidden_dim, dilation=2, dropout=float(dropout)),
        )
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.hidden_dim, int(n_classes))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.tcn(h)
        h = self.dropout(h)
        return h.mean(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class DeepConvNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples

        self.features = nn.Sequential(
            nn.Conv2d(1, 25, (1, 10)),
            nn.BatchNorm2d(25),
            nn.Conv2d(25, 25, (n_channels, 1)),
            nn.BatchNorm2d(25),
            nn.ELU(),
            nn.MaxPool2d((1, 3)),
            nn.Dropout(dropout),
            nn.Conv2d(25, 50, (1, 10)),
            nn.BatchNorm2d(50),
            nn.ELU(),
            nn.MaxPool2d((1, 3)),
            nn.Dropout(dropout),
            nn.Conv2d(50, 100, (1, 10)),
            nn.BatchNorm2d(100),
            nn.ELU(),
            nn.MaxPool2d((1, 3)),
            nn.Dropout(dropout),
            nn.Conv2d(100, 200, (1, 10)),
            nn.BatchNorm2d(200),
            nn.ELU(),
            nn.MaxPool2d((1, 3)),
            nn.Dropout(dropout),
        )

        self.feature_dim = self._infer_feature_dim()
        self.classifier = nn.Linear(self.feature_dim, n_classes)

    def _infer_feature_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_samples)
            feats = self.features(dummy)
            return int(feats.flatten(start_dim=1).shape[1])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        feats = self.features(x)
        return feats.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


class DomainAdversarialHead(nn.Module):
    def __init__(self, in_features: int, num_domains: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class DomainAdversarialWrapper(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_domains: int,
        lambda_: float = 0.1,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.grl = GradientReversalLayer(lambda_=lambda_)
        self.domain_head = DomainAdversarialHead(feature_dim, num_domains, hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone.extract_features(x)
        label_logits = self.backbone.classifier(feats)
        domain_logits = self.domain_head(self.grl(feats))
        return label_logits, domain_logits


class BraindecodeAdapter(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        return self.model(x)


def _try_build_braindecode(
    model_name: str,
    n_channels: int,
    n_samples: int,
    n_classes: int,
) -> Optional[nn.Module]:
    try:  # pragma: no cover - optional dependency
        from braindecode.models import Deep4Net, EEGNetv4  # type: ignore

        if model_name == "eegnet":
            return BraindecodeAdapter(
                EEGNetv4(
                    n_chans=n_channels,
                    n_outputs=n_classes,
                    n_times=n_samples,
                )
            )
        if model_name == "deepconv":
            return BraindecodeAdapter(
                Deep4Net(
                    n_chans=n_channels,
                    n_outputs=n_classes,
                    n_times=n_samples,
                )
            )
    except Exception:
        return None
    return None


def build_deep_model(
    model_name: str,
    n_channels: int,
    n_samples: int,
    n_classes: int,
    use_dann: bool = False,
    dann_lambda: float = 0.1,
    dann_hidden: int = 128,
    num_domains: int = 1,
) -> Tuple[nn.Module, bool]:
    if not use_dann:
        braindecode_model = _try_build_braindecode(model_name, n_channels, n_samples, n_classes)
        if braindecode_model is not None:
            logger.info("Using braindecode %s model.", model_name)
            return braindecode_model, True

    if model_name == "eegnet":
        backbone: nn.Module = EEGNet(n_channels, n_samples, n_classes)
    elif model_name == "deepconv":
        backbone = DeepConvNet(n_channels, n_samples, n_classes)
    else:
        raise ValueError(f"Unknown deep model: {model_name}")

    if use_dann:
        if not hasattr(backbone, "feature_dim"):
            raise ValueError("Backbone missing feature_dim required for DANN")
        wrapped = DomainAdversarialWrapper(
            backbone=backbone,
            feature_dim=backbone.feature_dim,
            num_domains=num_domains,
            lambda_=dann_lambda,
            hidden_dim=dann_hidden,
        )
        return wrapped, False

    return backbone, False


__all__ = [
    "build_deep_model",
    "DomainAdversarialWrapper",
    "EEGNet",
    "CnnGruNet",
    "CnnTcnNet",
    "DeepConvNet",
]
