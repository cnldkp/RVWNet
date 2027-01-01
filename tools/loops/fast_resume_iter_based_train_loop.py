import os

import torch
from mmengine.logging import print_log
from mmengine.registry import LOOPS
from mmengine.runner.loops import IterBasedTrainLoop, _InfiniteDataloaderIterator


@LOOPS.register_module()
class FastResumeIterBasedTrainLoop(IterBasedTrainLoop):
    """IterBasedTrainLoop with fast strict-resume support."""

    def __init__(self,
                 *args,
                 resume_state_filename='last_resume_state.pth',
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.resume_state_filename = resume_state_filename

    def _try_restore_sampler_state(self) -> bool:
        path = os.path.join(self.runner.work_dir, self.resume_state_filename)
        if not os.path.isfile(path):
            print_log(
                f'Resume state file not found: {path}. '
                'Fallback to dataloader advancing.',
                logger='current',
                level='WARNING')
            return False

        state = torch.load(path, map_location='cpu')
        sampler_state = state.get('sampler_state', None)
        state_iter = state.get('iter', None)

        sampler = getattr(self.dataloader, 'sampler', None)
        if sampler is None or not hasattr(sampler, 'load_state_dict'):
            print_log(
                'Sampler has no load_state_dict(). '
                'Fallback to dataloader advancing.',
                logger='current',
                level='WARNING')
            return False

        if sampler_state is None:
            print_log(
                'No sampler_state in resume state file. '
                'Fallback to dataloader advancing.',
                logger='current',
                level='WARNING')
            return False

        if state_iter is not None and int(state_iter) != int(self._iter):
            print_log(
                f'Resume state iter ({state_iter}) != checkpoint iter ({self._iter}). '
                'Fallback to dataloader advancing.',
                logger='current',
                level='WARNING')
            return False

        sampler.load_state_dict(sampler_state)
        print_log(
            f'Restored sampler state from {path}. '
            f'Skip dataloader advancing for iter={self._iter}.',
            logger='current',
            level='INFO')
        return True

    def load_state_dict(self, state_dict: dict) -> None:
        self._epoch = state_dict['epoch']
        self._iter = state_dict['iter']

        restored = False
        if self._iter > 0:
            restored = self._try_restore_sampler_state()

        self.dataloader_iterator = _InfiniteDataloaderIterator(self.dataloader)

        if self._iter > 0 and not restored:
            print_log(
                f'Advance dataloader {self._iter} steps to skip data that has already been trained',
                logger='current',
                level='WARNING')
            for _ in range(self._iter):
                next(self.dataloader_iterator)
