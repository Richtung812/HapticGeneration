# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


ACTION_TO_ID = {
    "press": 0,
    "tap": 1,
    "slide": 2,
}
ID_TO_ACTION = {
    value: key for key, value in ACTION_TO_ID.items()
}

ACTION_VALID_LENGTH = {
    "press": 4096,
    "tap": 3000,
    "slide": 5000,
}

ACTION_VALID_CHANNELS = {
    "press": [0, 2],
    "tap": [0, 3, 4, 5],
    "slide": [0, 1, 3, 4, 5],
}

KINEMATIC_CHANNELS = {
    "press": [0, 2],
    "tap": [0],
    "slide": [0, 1],
}

VIBRATION_CHANNELS = {
    "press": [],
    "tap": [3, 4, 5],
    "slide": [3, 4, 5],
}


@dataclass
class TriFHapCodecConfig:
    input_channels: int = 6
    input_length: int = 5000
    padded_length: int = 5120

    material_dim: int = 128

    low_channels: int = 128
    low_length: int = 40

    high_channels: int = 64
    high_length: int = 160

    encoder_widths: tuple[int, ...] = (
        64,
        96,
        128,
        160,
        192,
        224,
        256,
    )

    decoder_hidden: int = 192
    material_temperature: float = 0.10

    # Ablation switch. False keeps the original action-specific encoders.
    # True makes Press/Tap/Slide use one shared ActionFactorEncoder.
    shared_encoder: bool = False

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["encoder_widths"] = list(self.encoder_widths)
        return value

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
    ) -> "TriFHapCodecConfig":
        value = dict(value)
        if "encoder_widths" in value:
            value["encoder_widths"] = tuple(value["encoder_widths"])
        return cls(**value)


class CrossActionMaterialPrototypeHead(nn.Module):
    """
    Learnable prototypes for all training materials.

    Each Press/Tap/Slide material factor is classified against the same
    prototype bank. This explicitly prevents the trivial solution in which
    all material vectors point in the same direction.
    """

    def __init__(
        self,
        material_count: int,
        material_dim: int,
        temperature: float = 0.07,
        alignment_weight: float = 0.25,
    ) -> None:
        super().__init__()

        if material_count < 2:
            raise ValueError(
                "At least two training materials are required."
            )

        self.material_count = int(material_count)
        self.material_dim = int(material_dim)
        self.temperature = float(temperature)
        self.alignment_weight = float(alignment_weight)

        self.prototypes = nn.Parameter(
            torch.empty(
                self.material_count,
                self.material_dim,
            )
        )
        nn.init.normal_(
            self.prototypes,
            mean=0.0,
            std=0.02,
        )

    def classification_logits(
        self,
        material_factor: torch.Tensor,
    ) -> torch.Tensor:
        normalized_factor = F.normalize(
            material_factor.float(),
            dim=-1,
        )
        normalized_prototypes = F.normalize(
            self.prototypes.float(),
            dim=-1,
        )
        return (
            normalized_factor
            @ normalized_prototypes.T
        ) / self.temperature

    def forward(
        self,
        material_factors: dict[str, torch.Tensor],
        material_class_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        labels = material_class_index.long()

        classification_losses = []
        top1_accuracies = []

        for action in ["press", "tap", "slide"]:
            logits = self.classification_logits(
                material_factors[action]
            )
            classification_losses.append(
                F.cross_entropy(logits, labels)
            )
            top1_accuracies.append(
                torch.mean(
                    (
                        torch.argmax(logits, dim=-1)
                        == labels
                    ).float()
                )
            )

        classification = torch.stack(
            classification_losses
        ).mean()
        prototype_top1 = torch.stack(
            top1_accuracies
        ).mean()

        press = material_factors["press"].float()
        tap = material_factors["tap"].float()
        slide = material_factors["slide"].float()

        alignment = (
            torch.mean(
                1.0
                - F.cosine_similarity(
                    press,
                    tap,
                    dim=-1,
                )
            )
            + torch.mean(
                1.0
                - F.cosine_similarity(
                    press,
                    slide,
                    dim=-1,
                )
            )
            + torch.mean(
                1.0
                - F.cosine_similarity(
                    tap,
                    slide,
                    dim=-1,
                )
            )
        ) / 3.0

        total = (
            classification
            + self.alignment_weight * alignment
        )

        return {
            "total": total,
            "classification": classification,
            "alignment": alignment,
            "prototype_top1": prototype_top1,
        }


class ConvDownBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        groups = min(16, out_channels)
        while out_channels % groups != 0:
            groups -= 1

        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=5,
                stride=2,
                padding=2,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
            ),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()

        groups = min(16, channels)
        while channels % groups != 0:
            groups -= 1

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            padding_mode="reflect",
        )
        self.norm1 = nn.GroupNorm(groups, channels)

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
        )
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.silu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.silu(x + residual)


class ActionFactorEncoder(nn.Module):
    """
    A fully action-specific encoder.

    Fine feature:
        length 160 -> high-frequency latent z_h

    Coarse feature:
        length 40 -> low-frequency latent z_l
        pooled     -> material latent z_m
    """

    def __init__(
        self,
        config: TriFHapCodecConfig,
    ) -> None:
        super().__init__()
        self.config = config

        input_channels = config.input_channels * 2 + 1
        widths = config.encoder_widths

        self.down_blocks = nn.ModuleList()
        previous = input_channels

        for width in widths:
            self.down_blocks.append(
                ConvDownBlock(previous, width)
            )
            previous = width

        self.high_projection = nn.Sequential(
            nn.Conv1d(
                widths[4],
                config.high_channels,
                kernel_size=1,
            ),
            ResidualConvBlock(config.high_channels, dilation=1),
        )

        self.low_projection = nn.Sequential(
            nn.Conv1d(
                widths[6],
                config.low_channels,
                kernel_size=1,
            ),
            ResidualConvBlock(config.low_channels, dilation=2),
        )

        self.material_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(widths[6], config.material_dim),
            nn.LayerNorm(config.material_dim),
        )

    def forward(
        self,
        encoder_input: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = encoder_input
        high_source = None

        for block_index, block in enumerate(self.down_blocks):
            x = block(x)

            # 5120 / 2^5 = 160
            if block_index == 4:
                high_source = x

        if high_source is None:
            raise RuntimeError("High-resolution feature was not created.")

        z_high = self.high_projection(high_source)
        z_low = self.low_projection(x)
        z_material = self.material_head(x)

        return {
            "z_material": z_material,
            "z_low": z_low,
            "z_high": z_high,
        }


class InterpolationTrunk(nn.Module):
    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        source_length: int,
        target_length: int,
    ) -> None:
        super().__init__()
        self.source_length = int(source_length)
        self.target_length = int(target_length)

        groups = min(16, hidden_channels)
        while hidden_channels % groups != 0:
            groups -= 1

        self.input_projection = nn.Sequential(
            nn.Conv1d(
                input_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
            ),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(),
        )

        self.blocks = nn.ModuleList(
            [
                ResidualConvBlock(hidden_channels, 1),
                ResidualConvBlock(hidden_channels, 2),
                ResidualConvBlock(hidden_channels, 4),
                ResidualConvBlock(hidden_channels, 2),
            ]
        )

        stage_1 = min(max(source_length * 4, 160), target_length)
        stage_2 = min(max(source_length * 12, 640), target_length)
        stage_3 = min(max(source_length * 30, 1920), target_length)

        self.stage_lengths = [
            stage_1,
            stage_2,
            stage_3,
            target_length,
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)

        for target_length, block in zip(
            self.stage_lengths,
            self.blocks,
        ):
            if x.shape[-1] != target_length:
                x = F.interpolate(
                    x,
                    size=target_length,
                    mode="linear",
                    align_corners=False,
                )
            x = block(x)

        return x


class HardwareAwareActionDecoder(nn.Module):
    """
    Kinesthetic branch:
        z_material + z_low
        -> force / friction / indentation
        -> intended for 3D Systems Touch mapping

    Vibrotactile branch:
        z_material + z_high
        -> acceleration x/y/z
        -> intended for piezo rendering
    """

    def __init__(
        self,
        action: str,
        config: TriFHapCodecConfig,
    ) -> None:
        super().__init__()
        self.action = action
        self.config = config
        self.valid_length = ACTION_VALID_LENGTH[action]
        self.kinematic_channels = KINEMATIC_CHANNELS[action]
        self.vibration_channels = VIBRATION_CHANNELS[action]

        material_to_low = config.material_dim
        material_to_high = config.material_dim

        self.material_low = nn.Linear(
            material_to_low,
            config.low_channels,
        )
        self.material_high = nn.Linear(
            material_to_high,
            config.high_channels,
        )

        self.low_gate = nn.Sequential(
            nn.Linear(config.material_dim, config.low_channels),
            nn.Sigmoid(),
        )
        self.high_gate = nn.Sequential(
            nn.Linear(config.material_dim, config.high_channels),
            nn.Sigmoid(),
        )

        self.kinematic_trunk = InterpolationTrunk(
            input_channels=config.low_channels,
            hidden_channels=config.decoder_hidden,
            source_length=config.low_length,
            target_length=self.valid_length,
        )
        self.kinematic_head = nn.Conv1d(
            config.decoder_hidden,
            len(self.kinematic_channels),
            kernel_size=7,
            padding=3,
            padding_mode="reflect",
        )

        if self.vibration_channels:
            self.vibration_trunk = InterpolationTrunk(
                input_channels=config.high_channels,
                hidden_channels=config.decoder_hidden,
                source_length=config.high_length,
                target_length=self.valid_length,
            )
            self.vibration_head = nn.Conv1d(
                config.decoder_hidden,
                len(self.vibration_channels),
                kernel_size=5,
                padding=2,
                padding_mode="reflect",
            )
        else:
            self.vibration_trunk = None
            self.vibration_head = None

    def forward(
        self,
        factors: dict[str, torch.Tensor],
        global_length: int,
    ) -> torch.Tensor:
        z_material = factors["z_material"]
        z_low = factors["z_low"]
        z_high = factors["z_high"]

        low_bias = self.material_low(z_material)[:, :, None]
        low_gate = self.low_gate(z_material)[:, :, None]
        low_input = z_low * (0.5 + low_gate) + low_bias

        kinematic_features = self.kinematic_trunk(low_input)
        kinematic_output = self.kinematic_head(
            kinematic_features
        )

        output = z_low.new_zeros(
            z_low.shape[0],
            self.config.input_channels,
            global_length,
        )

        for local_index, channel_index in enumerate(
            self.kinematic_channels
        ):
            output[
                :,
                channel_index,
                : self.valid_length,
            ] = kinematic_output[:, local_index]

        if (
            self.vibration_trunk is not None
            and self.vibration_head is not None
        ):
            high_bias = self.material_high(z_material)[:, :, None]
            high_gate = self.high_gate(z_material)[:, :, None]
            high_input = z_high * (0.5 + high_gate) + high_bias

            vibration_features = self.vibration_trunk(high_input)
            vibration_output = self.vibration_head(
                vibration_features
            )

            for local_index, channel_index in enumerate(
                self.vibration_channels
            ):
                output[
                    :,
                    channel_index,
                    : self.valid_length,
                ] = vibration_output[:, local_index]

        return output


class TriFHapCodec(nn.Module):
    """
    TriF-HapCodec V4

    - Three independent action encoders
    - Shared-material / private-dynamics factorization
    - Coarse low-frequency latent [128,40]
    - Fine high-frequency latent [64,160]
    - Hardware-aware kinesthetic / vibrotactile decoding
    - Random initialization; no previous checkpoint dependency
    """

    def __init__(
        self,
        config: TriFHapCodecConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or TriFHapCodecConfig()

        if self.config.padded_length != 5120:
            raise ValueError(
                "The current SENS3 V4 implementation expects "
                "padded_length=5120."
            )

        if self.config.shared_encoder:
            # Shared-Encoder ablation:
            # Press/Tap/Slide use exactly the same encoder parameters.
            self.shared_encoder = ActionFactorEncoder(
                self.config
            )
            self.encoders = None
        else:
            # Full model: one action-specific encoder per action.
            self.shared_encoder = None
            self.encoders = nn.ModuleDict({
                action: ActionFactorEncoder(self.config)
                for action in ACTION_TO_ID
            })

        self.decoders = nn.ModuleDict({
            action: HardwareAwareActionDecoder(
                action,
                self.config,
            )
            for action in ACTION_TO_ID
        })

    def prepare_encoder_input(
        self,
        signal: torch.Tensor,
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, channels, length = signal.shape

        if channels != self.config.input_channels:
            raise ValueError(
                f"Expected {self.config.input_channels} channels, "
                f"received {channels}."
            )
        if length != self.config.input_length:
            raise ValueError(
                f"Expected length {self.config.input_length}, "
                f"received {length}."
            )

        channel_map = channel_mask[:, :, None].expand(
            batch_size,
            channels,
            length,
        )
        time_map = time_mask[:, None, :]

        encoder_input = torch.cat(
            [signal, channel_map, time_map],
            dim=1,
        )
        pad_right = self.config.padded_length - length
        return F.pad(encoder_input, (0, pad_right))

    def encode_action(
        self,
        action: str,
        signal: torch.Tensor,
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        encoder_input = self.prepare_encoder_input(
            signal,
            time_mask,
            channel_mask,
        )
        if self.config.shared_encoder:
            if self.shared_encoder is None:
                raise RuntimeError(
                    "shared_encoder=True but shared encoder is missing."
                )
            return self.shared_encoder(encoder_input)

        if self.encoders is None:
            raise RuntimeError(
                "Action-specific encoders are not initialized."
            )
        return self.encoders[action](encoder_input)

    def decode_action(
        self,
        action: str,
        factors: dict[str, torch.Tensor],
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
    ) -> torch.Tensor:
        reconstruction = self.decoders[action](
            factors,
            global_length=self.config.input_length,
        )
        valid_mask = (
            channel_mask[:, :, None]
            * time_mask[:, None, :]
        )
        return reconstruction * valid_mask

    def forward_action(
        self,
        action: str,
        signal: torch.Tensor,
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        factors = self.encode_action(
            action,
            signal,
            time_mask,
            channel_mask,
        )
        reconstruction = self.decode_action(
            action,
            factors,
            time_mask,
            channel_mask,
        )
        return reconstruction, factors

    def forward(
        self,
        signal: torch.Tensor,
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
        action_id: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = signal.shape[0]
        output = signal.new_zeros(signal.shape)

        z_material = signal.new_zeros(
            batch_size,
            self.config.material_dim,
        )
        z_low = signal.new_zeros(
            batch_size,
            self.config.low_channels,
            self.config.low_length,
        )
        z_high = signal.new_zeros(
            batch_size,
            self.config.high_channels,
            self.config.high_length,
        )

        for action, action_value in ACTION_TO_ID.items():
            selected = action_id == action_value
            if not bool(selected.any()):
                continue

            reconstruction, factors = self.forward_action(
                action,
                signal[selected],
                time_mask[selected],
                channel_mask[selected],
            )
            output[selected] = reconstruction.to(output.dtype)
            z_material[selected] = factors["z_material"].to(
                z_material.dtype
            )
            z_low[selected] = factors["z_low"].to(z_low.dtype)
            z_high[selected] = factors["z_high"].to(z_high.dtype)

        return output, {
            "z_material": z_material,
            "z_low": z_low,
            "z_high": z_high,
        }


def moving_average(
    signal: torch.Tensor,
    kernel_size: int,
) -> torch.Tensor:
    padding = kernel_size // 2
    padded = F.pad(
        signal,
        (padding, padding),
        mode="reflect",
    )
    return F.avg_pool1d(
        padded,
        kernel_size=kernel_size,
        stride=1,
    )


def per_sample_mean(value: torch.Tensor) -> torch.Tensor:
    return value.flatten(1).mean(dim=1)


def first_difference(signal: torch.Tensor) -> torch.Tensor:
    return signal[:, :, 1:] - signal[:, :, :-1]


def acceleration_magnitude(
    signal: torch.Tensor,
) -> torch.Tensor:
    return torch.sqrt(
        torch.sum(
            torch.square(signal[:, 3:6]),
            dim=1,
            keepdim=True,
        ).clamp_min(1e-12)
    )


def multiresolution_stft_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Multi-resolution STFT loss on acceleration magnitude.

    Returns one loss value per sample.
    """
    prediction = prediction.float()
    target = target.float()

    losses = []
    for n_fft, hop_length in [
        (64, 16),
        (128, 32),
        (256, 64),
    ]:
        window = torch.hann_window(
            n_fft,
            device=prediction.device,
            dtype=prediction.dtype,
        )
        pred_spec = torch.stft(
            prediction[:, 0],
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            return_complex=True,
            center=True,
        )
        target_spec = torch.stft(
            target[:, 0],
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            return_complex=True,
            center=True,
        )

        pred_mag = torch.abs(pred_spec).clamp_min(1e-7)
        target_mag = torch.abs(target_spec).clamp_min(1e-7)

        spectral_convergence = (
            torch.linalg.vector_norm(
                target_mag - pred_mag,
                dim=(-2, -1),
            )
            / torch.linalg.vector_norm(
                target_mag,
                dim=(-2, -1),
            ).clamp_min(1e-7)
        )

        log_magnitude = torch.mean(
            torch.abs(
                torch.log(pred_mag)
                - torch.log(target_mag)
            ),
            dim=(-2, -1),
        )
        losses.append(
            spectral_convergence + log_magnitude
        )

    return torch.stack(losses, dim=0).mean(dim=0)


def action_reconstruction_loss(
    action: str,
    reconstruction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Action-specific loss for TriF-HapCodec V4.1.

    The Tap branch explicitly constrains:
      1. raw three-axis acceleration,
      2. acceleration low-frequency baseline,
      3. detrended high-frequency detail.

    This closes the V4 loophole where a large acceleration offset could be
    ignored after detrending.
    """
    length = ACTION_VALID_LENGTH[action]

    waveform = reconstruction[:, :, :length]
    truth = target[:, :, :length]

    low_channels = KINEMATIC_CHANNELS[action]
    high_channels = VIBRATION_CHANNELS[action]

    low_prediction = waveform[:, low_channels]
    low_truth = truth[:, low_channels]

    low_waveform = per_sample_mean(
        torch.abs(low_prediction - low_truth)
    )
    low_trend = per_sample_mean(
        torch.abs(
            moving_average(low_prediction, 101)
            - moving_average(low_truth, 101)
        )
    )
    derivative = per_sample_mean(
        torch.abs(
            first_difference(low_prediction)
            - first_difference(low_truth)
        )
    )

    boundary_width = min(48, length // 10)
    low_boundary = per_sample_mean(
        torch.abs(
            torch.cat(
                [
                    low_prediction[:, :, :boundary_width],
                    low_prediction[:, :, -boundary_width:],
                ],
                dim=-1,
            )
            - torch.cat(
                [
                    low_truth[:, :, :boundary_width],
                    low_truth[:, :, -boundary_width:],
                ],
                dim=-1,
            )
        )
    )

    zeros = low_waveform.new_zeros(low_waveform.shape)
    acceleration_raw = zeros.clone()
    acceleration_trend = zeros.clone()
    high_waveform = zeros.clone()
    stft = zeros.clone()
    rms_error = zeros.clone()
    peak_error = zeros.clone()

    if high_channels:
        high_prediction = waveform[:, high_channels]
        high_truth = truth[:, high_channels]

        high_prediction_trend = moving_average(
            high_prediction,
            51,
        )
        high_truth_trend = moving_average(
            high_truth,
            51,
        )

        high_prediction_detail = (
            high_prediction
            - high_prediction_trend
        )
        high_truth_detail = (
            high_truth
            - high_truth_trend
        )

        acceleration_raw = per_sample_mean(
            torch.abs(
                high_prediction - high_truth
            )
        )
        acceleration_trend = per_sample_mean(
            torch.abs(
                high_prediction_trend
                - high_truth_trend
            )
        )
        high_waveform = per_sample_mean(
            torch.abs(
                high_prediction_detail
                - high_truth_detail
            )
        )

        prediction_magnitude = acceleration_magnitude(
            waveform
        )
        truth_magnitude = acceleration_magnitude(truth)

        stft = multiresolution_stft_loss(
            prediction_magnitude,
            truth_magnitude,
        ).to(low_waveform.dtype)

        prediction_rms = torch.sqrt(
            torch.mean(
                torch.square(high_prediction_detail),
                dim=(1, 2),
            ).clamp_min(1e-12)
        )
        truth_rms = torch.sqrt(
            torch.mean(
                torch.square(high_truth_detail),
                dim=(1, 2),
            ).clamp_min(1e-12)
        )
        rms_error = torch.abs(
            prediction_rms - truth_rms
        )

    if action == "press":
        total = (
            0.75 * low_waveform
            + 0.55 * low_trend
            + 0.15 * derivative
            + 0.10 * low_boundary
        )

    elif action == "tap":
        prediction_peak = torch.amax(
            torch.abs(waveform[:, 0:1]),
            dim=(1, 2),
        )
        truth_peak = torch.amax(
            torch.abs(truth[:, 0:1]),
            dim=(1, 2),
        )
        peak_error = torch.abs(
            prediction_peak - truth_peak
        )

        total = (
            0.65 * low_waveform
            + 0.20 * low_trend
            + 0.60 * acceleration_raw
            + 0.25 * acceleration_trend
            + 0.45 * high_waveform
            + 0.15 * stft
            + 0.10 * rms_error
            + 0.15 * peak_error
            + 0.10 * low_boundary
        )

    else:
        total = (
            0.55 * low_waveform
            + 0.70 * low_trend
            + 0.65 * high_waveform
            + 0.30 * stft
            + 0.20 * rms_error
            + 0.10 * derivative
            + 0.10 * low_boundary
        )

    all_channels = ACTION_VALID_CHANNELS[action]
    overall_mae = per_sample_mean(
        torch.abs(
            waveform[:, all_channels]
            - truth[:, all_channels]
        )
    )

    return {
        "total_per_sample": total,
        "mae_per_sample": overall_mae,
        "low_waveform_per_sample": low_waveform,
        "low_trend_per_sample": low_trend,
        "acceleration_raw_per_sample": acceleration_raw,
        "acceleration_trend_per_sample": acceleration_trend,
        "high_waveform_per_sample": high_waveform,
        "stft_per_sample": stft,
        "rms_error_per_sample": rms_error,
        "peak_error_per_sample": peak_error,
        "boundary_per_sample": low_boundary,
        "total": total.mean(),
        "mae": overall_mae.mean(),
    }
