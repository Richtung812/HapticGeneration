from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SignalResidualDiffusionConfig:
    signal_channels: int = 3
    signal_length: int = 5000
    padded_length: int = 5120

    semantic_dim: int = 10
    action_count: int = 3
    action_embedding_dim: int = 16
    control_dim: int = 16

    condition_dim: int = 192
    time_embedding_dim: int = 128

    widths: tuple[int, ...] = (
        48,
        64,
        96,
        128,
        160,
        192,
    )

    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02

    def to_dict(self):
        value = asdict(self)
        value["widths"] = list(self.widths)
        return value

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        if "widths" in value:
            value["widths"] = tuple(value["widths"])
        return cls(**value)


def _group_count(channels: int) -> int:
    for groups in (8, 6, 4, 3, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, timestep):
        half = self.dim // 2

        frequencies = torch.exp(
            -torch.log(
                torch.tensor(
                    10000.0,
                    device=timestep.device,
                    dtype=torch.float32,
                )
            )
            * torch.arange(
                half,
                device=timestep.device,
                dtype=torch.float32,
            )
            / max(half - 1, 1)
        )

        angles = timestep.float()[:, None] * frequencies[None]

        embedding = torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles),
            ],
            dim=-1,
        )

        if embedding.shape[-1] < self.dim:
            embedding = F.pad(
                embedding,
                (
                    0,
                    self.dim
                    - embedding.shape[-1],
                ),
            )

        return embedding


class FiLMResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        condition_dim: int,
    ):
        super().__init__()

        groups = _group_count(channels)

        self.norm1 = nn.GroupNorm(
            groups,
            channels,
        )

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
        )

        self.norm2 = nn.GroupNorm(
            groups,
            channels,
        )

        self.condition = nn.Linear(
            condition_dim,
            channels * 2,
        )

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        x,
        condition,
    ):
        h = self.conv1(
            F.silu(
                self.norm1(
                    x
                )
            )
        )

        scale, shift = (
            self.condition(
                condition
            )
            .chunk(
                2,
                dim=-1,
            )
        )

        h = self.norm2(
            h
        )

        h = (
            h
            * (
                1.0
                + scale[
                    :,
                    :,
                    None,
                ]
            )
            + shift[
                :,
                :,
                None,
            ]
        )

        h = self.conv2(
            F.silu(
                h
            )
        )

        return x + h


class DownStage(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        condition_dim,
    ):
        super().__init__()

        self.down = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.block = FiLMResidualBlock(
            out_channels,
            condition_dim,
        )

    def forward(
        self,
        x,
        condition,
    ):
        x = self.down(
            x
        )

        return self.block(
            x,
            condition,
        )


class UpStage(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        condition_dim,
    ):
        super().__init__()

        self.up = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.reduce = nn.Conv1d(
            out_channels
            + skip_channels,
            out_channels,
            kernel_size=1,
        )

        self.block = FiLMResidualBlock(
            out_channels,
            condition_dim,
        )

    def forward(
        self,
        x,
        skip,
        condition,
    ):
        x = self.up(
            x
        )

        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(
                x,
                size=skip.shape[-1],
                mode="linear",
                align_corners=False,
            )

        x = torch.cat(
            [
                x,
                skip,
            ],
            dim=1,
        )

        x = self.reduce(
            x
        )

        return self.block(
            x,
            condition,
        )


class SignalResidualDiffusionUNet(nn.Module):
    """
    Conditional 1-D U-Net that predicts diffusion noise for the
    high-frequency signal residual.

    Local condition:
        deterministic high-frequency signal [3, 5000]

    Global condition:
        structured semantic + action + control + control mask
    """

    def __init__(
        self,
        config: SignalResidualDiffusionConfig | None = None,
    ):
        super().__init__()

        self.config = (
            config
            or SignalResidualDiffusionConfig()
        )

        widths = self.config.widths

        if len(widths) != 6:
            raise ValueError(
                "STEP 6 expects exactly six U-Net widths."
            )

        self.action_embedding = nn.Embedding(
            self.config.action_count,
            self.config.action_embedding_dim,
        )

        global_input_dim = (
            self.config.semantic_dim
            + self.config.action_embedding_dim
            + self.config.control_dim
            + self.config.control_dim
        )

        self.global_condition = nn.Sequential(
            nn.Linear(
                global_input_dim,
                self.config.condition_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                self.config.condition_dim,
                self.config.condition_dim,
            ),
        )

        self.time_embedding = SinusoidalTimeEmbedding(
            self.config.time_embedding_dim
        )

        self.time_condition = nn.Sequential(
            nn.Linear(
                self.config.time_embedding_dim,
                self.config.condition_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                self.config.condition_dim,
                self.config.condition_dim,
            ),
        )

        # noisy residual 3 + deterministic HF 3 + validity mask 1
        self.input_projection = nn.Conv1d(
            self.config.signal_channels
            * 2
            + 1,
            widths[0],
            kernel_size=7,
            padding=3,
        )

        self.input_block = FiLMResidualBlock(
            widths[0],
            self.config.condition_dim,
        )

        self.down1 = DownStage(
            widths[0],
            widths[1],
            self.config.condition_dim,
        )
        self.down2 = DownStage(
            widths[1],
            widths[2],
            self.config.condition_dim,
        )
        self.down3 = DownStage(
            widths[2],
            widths[3],
            self.config.condition_dim,
        )
        self.down4 = DownStage(
            widths[3],
            widths[4],
            self.config.condition_dim,
        )
        self.down5 = DownStage(
            widths[4],
            widths[5],
            self.config.condition_dim,
        )

        self.middle1 = FiLMResidualBlock(
            widths[5],
            self.config.condition_dim,
        )
        self.middle2 = FiLMResidualBlock(
            widths[5],
            self.config.condition_dim,
        )

        self.up5 = UpStage(
            widths[5],
            widths[4],
            widths[4],
            self.config.condition_dim,
        )
        self.up4 = UpStage(
            widths[4],
            widths[3],
            widths[3],
            self.config.condition_dim,
        )
        self.up3 = UpStage(
            widths[3],
            widths[2],
            widths[2],
            self.config.condition_dim,
        )
        self.up2 = UpStage(
            widths[2],
            widths[1],
            widths[1],
            self.config.condition_dim,
        )
        self.up1 = UpStage(
            widths[1],
            widths[0],
            widths[0],
            self.config.condition_dim,
        )

        self.output_norm = nn.GroupNorm(
            _group_count(
                widths[0]
            ),
            widths[0],
        )

        self.output_projection = nn.Conv1d(
            widths[0],
            self.config.signal_channels,
            kernel_size=3,
            padding=1,
        )

    def build_condition(
        self,
        timestep,
        semantic,
        action_id,
        control,
        control_mask,
    ):
        action = self.action_embedding(
            action_id.long()
        )

        global_condition = (
            self.global_condition(
                torch.cat(
                    [
                        semantic,
                        action,
                        control,
                        control_mask,
                    ],
                    dim=-1,
                )
            )
        )

        time_condition = self.time_condition(
            self.time_embedding(
                timestep
            )
        )

        return (
            global_condition
            + time_condition
        )

    def forward(
        self,
        noisy_residual,
        timestep,
        semantic,
        action_id,
        control,
        control_mask,
        deterministic_high,
        valid_mask,
    ):
        valid_mask = valid_mask.to(
            dtype=noisy_residual.dtype
        )

        noisy_residual = (
            noisy_residual
            * valid_mask
        )

        deterministic_high = (
            deterministic_high
            * valid_mask
        )

        x = torch.cat(
            [
                noisy_residual,
                deterministic_high,
                valid_mask,
            ],
            dim=1,
        )

        pad_right = (
            self.config.padded_length
            - x.shape[-1]
        )

        if pad_right < 0:
            raise ValueError(
                "Input signal exceeds configured padded length."
            )

        x = F.pad(
            x,
            (
                0,
                pad_right,
            ),
        )

        condition = self.build_condition(
            timestep,
            semantic,
            action_id,
            control,
            control_mask,
        )

        x0 = self.input_block(
            self.input_projection(
                x
            ),
            condition,
        )

        x1 = self.down1(
            x0,
            condition,
        )
        x2 = self.down2(
            x1,
            condition,
        )
        x3 = self.down3(
            x2,
            condition,
        )
        x4 = self.down4(
            x3,
            condition,
        )
        x5 = self.down5(
            x4,
            condition,
        )

        x5 = self.middle1(
            x5,
            condition,
        )
        x5 = self.middle2(
            x5,
            condition,
        )

        x = self.up5(
            x5,
            x4,
            condition,
        )
        x = self.up4(
            x,
            x3,
            condition,
        )
        x = self.up3(
            x,
            x2,
            condition,
        )
        x = self.up2(
            x,
            x1,
            condition,
        )
        x = self.up1(
            x,
            x0,
            condition,
        )

        output = self.output_projection(
            F.silu(
                self.output_norm(
                    x
                )
            )
        )

        output = output[
            :,
            :,
            : self.config.signal_length,
        ]

        return (
            output
            * valid_mask
        )


class SignalResidualDiffusionSchedule(nn.Module):
    def __init__(
        self,
        config: SignalResidualDiffusionConfig,
    ):
        super().__init__()

        betas = torch.linspace(
            config.beta_start,
            config.beta_end,
            config.timesteps,
            dtype=torch.float32,
        )

        alphas = 1.0 - betas

        alpha_bars = torch.cumprod(
            alphas,
            dim=0,
        )

        self.register_buffer(
            "betas",
            betas,
        )

        self.register_buffer(
            "alphas",
            alphas,
        )

        self.register_buffer(
            "alpha_bars",
            alpha_bars,
        )

        self.timesteps = int(
            config.timesteps
        )

    def q_sample(
        self,
        x0,
        timestep,
        noise,
        valid_mask,
    ):
        alpha_bar = self.alpha_bars[
            timestep
        ].view(
            -1,
            1,
            1,
        )

        output = (
            torch.sqrt(
                alpha_bar
            )
            * x0
            + torch.sqrt(
                1.0
                - alpha_bar
            )
            * noise
        )

        return (
            output
            * valid_mask
        )

    @torch.no_grad()
    def ddim_sample(
        self,
        model,
        shape,
        semantic,
        action_id,
        control,
        control_mask,
        deterministic_high,
        valid_mask,
        device,
        steps=50,
        eta=0.0,
        generator=None,
    ):
        x = torch.randn(
            shape,
            device=device,
            generator=generator,
        )

        x = (
            x
            * valid_mask
        )

        indices = torch.linspace(
            self.timesteps
            - 1,
            0,
            steps,
            device=device,
        ).long()

        for index, t_value in enumerate(
            indices
        ):
            timestep = torch.full(
                (
                    shape[
                        0
                    ],
                ),
                int(
                    t_value.item()
                ),
                device=device,
                dtype=torch.long,
            )

            predicted_noise = model(
                x,
                timestep,
                semantic,
                action_id,
                control,
                control_mask,
                deterministic_high,
                valid_mask,
            )

            alpha_bar_t = self.alpha_bars[
                t_value
            ]

            if index == len(
                indices
            ) - 1:
                alpha_bar_previous = torch.tensor(
                    1.0,
                    device=device,
                    dtype=x.dtype,
                )
            else:
                alpha_bar_previous = self.alpha_bars[
                    indices[
                        index
                        + 1
                    ]
                ]

            x0 = (
                x
                - torch.sqrt(
                    1.0
                    - alpha_bar_t
                )
                * predicted_noise
            ) / torch.sqrt(
                alpha_bar_t
            )

            x0 = torch.clamp(
                x0,
                -6.0,
                6.0,
            )

            sigma = eta * torch.sqrt(
                (
                    1.0
                    - alpha_bar_previous
                )
                / (
                    1.0
                    - alpha_bar_t
                )
                * (
                    1.0
                    - alpha_bar_t
                    / alpha_bar_previous
                )
            )

            direction = torch.sqrt(
                torch.clamp(
                    1.0
                    - alpha_bar_previous
                    - sigma ** 2,
                    min=0.0,
                )
            ) * predicted_noise

            if (
                eta > 0.0
                and index
                < len(
                    indices
                ) - 1
            ):
                random_noise = torch.randn(
                    x.shape,
                    device=device,
                    dtype=x.dtype,
                    generator=generator,
                )
            else:
                random_noise = torch.zeros_like(
                    x
                )

            x = (
                torch.sqrt(
                    alpha_bar_previous
                )
                * x0
                + direction
                + sigma
                * random_noise
            )

            x = (
                x
                * valid_mask
            )

        return x
