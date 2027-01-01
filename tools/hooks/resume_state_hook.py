import os
import random
import numpy as np
import torch

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class ResumeStateHook(Hook):
    priority = 'VERY_LOW'

    def __init__(self, state_filename='last_resume_state.pth', interval=1000):
        self.state_filename = state_filename
        self.interval = interval

    def _state_path(self, runner):
        return os.path.join(runner.work_dir, self.state_filename)

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if not self.every_n_train_iters(runner, self.interval):
            return

        state = {
            'iter': runner.iter,
            'epoch': runner.epoch,
            'python_random_state': random.getstate(),
            'numpy_random_state': np.random.get_state(),
            'torch_random_state': torch.get_rng_state(),
        }

        if torch.cuda.is_available():
            state['torch_cuda_random_state'] = torch.cuda.get_rng_state_all()

        sampler = getattr(runner.train_loop.dataloader, 'sampler', None)
        if sampler is not None and hasattr(sampler, 'state_dict'):
            state['sampler_state'] = sampler.state_dict()

        path = self._state_path(runner)
        tmp_path = path + '.tmp'
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)

    def before_train(self, runner):
        path = self._state_path(runner)
        if not os.path.isfile(path):
            return

        state = torch.load(path, map_location='cpu')

        if 'python_random_state' in state:
            random.setstate(state['python_random_state'])
        if 'numpy_random_state' in state:
            np.random.set_state(state['numpy_random_state'])
        if 'torch_random_state' in state:
            torch.set_rng_state(state['torch_random_state'])
        if torch.cuda.is_available() and 'torch_cuda_random_state' in state:
            torch.cuda.set_rng_state_all(state['torch_cuda_random_state'])

        self._fix_optimizer_state_shapes(runner)

        sampler = getattr(runner.train_loop.dataloader, 'sampler', None)
        if sampler is not None and 'sampler_state' in state and hasattr(sampler, 'load_state_dict'):
            sampler.load_state_dict(state['sampler_state'])

    def _get_optimizers(self, runner):
        optim_wrapper = getattr(runner, 'optim_wrapper', None)
        if optim_wrapper is None:
            return []

        if hasattr(optim_wrapper, 'values'):
            optimizers = []
            for wrapper in optim_wrapper.values():
                optimizer = getattr(wrapper, 'optimizer', None)
                if optimizer is not None:
                    optimizers.append(optimizer)
            if optimizers:
                return optimizers

        optimizer = getattr(optim_wrapper, 'optimizer', None)
        return [optimizer] if optimizer is not None else []


    def _fix_optimizer_state_shapes(self, runner):
        for optimizer in self._get_optimizers(runner):
            for group in optimizer.param_groups:
                for param in group['params']:
                    state = optimizer.state.get(param, None)
                    if not state:
                        continue

                    param_shape = param.shape
                    param_numel = param.numel()
                    for key, value in list(state.items()):
                        if torch.is_tensor(value) and value.numel() == param_numel and value.shape != param_shape:
                            state[key] = value.reshape(param_shape)
