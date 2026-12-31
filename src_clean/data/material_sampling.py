# -*- coding: utf-8 -*-

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src_clean.data.dataset import SENS3MultimodalDataset, sens3_collate_fn


ACTION_ORDER = ("press", "tap", "slide")


class MaterialTripletDataset(Dataset):
    """
    Each item contains one Press, one Tap and one Slide sample
    from the same material.

    The selected trial changes deterministically with the epoch.
    No validation/test sample is used for training.
    """

    def __init__(
        self,
        base_dataset: SENS3MultimodalDataset,
        repeats_per_material: int = 8,
        seed: int = 2026,
    ) -> None:
        self.base_dataset = base_dataset
        self.repeats_per_material = int(repeats_per_material)
        self.seed = int(seed)
        self.epoch = 0

        grouped: dict[int, dict[str, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )

        for index, row in self.base_dataset.data.iterrows():
            material_id = int(row["material_id"])
            modality = str(row["modality"]).lower()
            grouped[material_id][modality].append(int(index))

        self.material_ids = sorted(
            material_id
            for material_id, modalities in grouped.items()
            if all(modality in modalities for modality in ACTION_ORDER)
        )

        if not self.material_ids:
            raise ValueError(
                "No materials contain Press, Tap and Slide simultaneously."
            )

        self.indices = {
            material_id: {
                modality: list(grouped[material_id][modality])
                for modality in ACTION_ORDER
            }
            for material_id in self.material_ids
        }

    @property
    def material_count(self) -> int:
        return len(self.material_ids)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.material_count * self.repeats_per_material

    def _select_index(
        self,
        material_id: int,
        modality: str,
        repeat_id: int,
    ) -> int:
        candidates = self.indices[material_id][modality]
        modality_offset = ACTION_ORDER.index(modality) * 100_003
        seed = (
            self.seed
            + self.epoch * 1_000_003
            + material_id * 10_007
            + repeat_id * 503
            + modality_offset
        )
        rng = np.random.default_rng(seed)
        return int(candidates[int(rng.integers(0, len(candidates)))])

    def __getitem__(self, index: int) -> dict[str, Any]:
        material_position = int(index % self.material_count)
        repeat_id = int(index // self.material_count)
        material_id = self.material_ids[material_position]

        output: dict[str, Any] = {
            "material_id": material_id,
        }

        for modality in ACTION_ORDER:
            sample_index = self._select_index(
                material_id,
                modality,
                repeat_id,
            )
            output[modality] = self.base_dataset[sample_index]

        return output


class UniqueMaterialBatchSampler(Sampler[list[int]]):
    """
    A batch never contains the same material twice.

    Each repeat traverses all materials once in a shuffled order.
    This makes cross-action InfoNCE valid because diagonal entries
    are the only positive material pairs in each batch.
    """

    def __init__(
        self,
        dataset: MaterialTripletDataset,
        batch_size: int,
        seed: int = 2026,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        if self.batch_size <= 1:
            raise ValueError(
                "batch_size must be greater than 1 for material contrast."
            )
        if self.batch_size > self.dataset.material_count:
            raise ValueError(
                "batch_size cannot exceed the number of train materials."
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        material_count = self.dataset.material_count

        for repeat_id in range(self.dataset.repeats_per_material):
            rng = np.random.default_rng(
                self.seed
                + self.epoch * 1_000_003
                + repeat_id * 10_007
            )
            positions = np.arange(material_count)
            rng.shuffle(positions)

            batch: list[int] = []
            for position in positions.tolist():
                dataset_index = repeat_id * material_count + int(position)
                batch.append(dataset_index)

                if len(batch) == self.batch_size:
                    yield batch
                    batch = []

            if batch and not self.drop_last:
                yield batch

    def __len__(self) -> int:
        per_repeat = self.dataset.material_count // self.batch_size
        if (
            not self.drop_last
            and self.dataset.material_count % self.batch_size != 0
        ):
            per_repeat += 1
        return per_repeat * self.dataset.repeats_per_material


def material_triplet_collate(
    batch: list[dict[str, Any]],
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "material_id": torch.tensor(
            [int(item["material_id"]) for item in batch],
            dtype=torch.long,
        )
    }

    for modality in ACTION_ORDER:
        output[modality] = sens3_collate_fn(
            [item[modality] for item in batch]
        )

    return output
