import math
import random
from typing import Iterator

import torch
from torch.utils.data import Sampler
from mmdet3d.registry import DATA_SAMPLERS

@DATA_SAMPLERS.register_module()
class StatefulInfiniteSampler(Sampler):
    def __init__(self, dataset, shuffle=True, seed=0, round_up=True):
        self.dataset = dataset
        self.shuffle = shuffle
        self.seed = seed
        self.round_up = round_up

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self.rank = torch.distributed.get_rank()
            self.world_size = torch.distributed.get_world_size()
        else:
            self.rank = 0
            self.world_size = 1

        self.epoch = 0
        self.cursor = 0

    def __len__(self):
        return len(self.dataset)

    def _build_indices(self, epoch: int):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            rng = random.Random(self.seed + epoch)
            rng.shuffle(indices)

        if self.round_up:
            total_size = int(math.ceil(len(indices) / self.world_size)) * self.world_size
            if total_size > len(indices):
                indices += indices[: total_size - len(indices)]

        return indices[self.rank::self.world_size]

    def state_dict(self):
        return {
            'epoch': self.epoch,
            'cursor': self.cursor,
            'seed': self.seed,
            'shuffle': self.shuffle,
            'round_up': self.round_up,
        }

    def load_state_dict(self, state_dict):
        self.epoch = state_dict.get('epoch', 0)
        self.cursor = state_dict.get('cursor', 0)
        self.seed = state_dict.get('seed', self.seed)
        self.shuffle = state_dict.get('shuffle', self.shuffle)
        self.round_up = state_dict.get('round_up', self.round_up)

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self.cursor = 0

    def __iter__(self) -> Iterator[int]:
        while True:
            indices = self._build_indices(self.epoch)
            start = self.cursor
            self.cursor = 0
            for idx in indices[start:]:
                self.cursor += 1
                yield idx
            self.epoch += 1
            self.cursor = 0
