import json
import random
from pathlib import Path

import numpy as np
if not hasattr(np, 'object'):
    np.object = object
import torch
from scipy import sparse


def load_sparse(path):
    with np.load(path) as packed:
        values = packed['values']
        if values.size and np.all((values == 0) | (values == 1)):
            values = values.astype(np.uint8)
        result = np.zeros(tuple(packed['shape']), dtype=values.dtype)
        result[tuple(packed['idx'])] = values
    return result


def save_sparse(path, values):
    indices = np.where(values > 0)
    np.savez_compressed(path, idx=indices, values=values[indices], shape=values.shape)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_config(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_priors(root):
    train = Path(root) / 'standard/train'
    return tuple(
        sparse.csr_matrix(load_sparse(train / name))
        for name in ('transition_T_decay_multi.npz', 'transition_T_llm.npz')
    )


class SparseBatchArray:
    def __init__(self, path, dtype=np.float32):
        with np.load(path) as data:
            self.idx = data['idx'].astype(np.int64)
            self.values = data['values'].astype(dtype, copy=False)
            self.shape = tuple(int(x) for x in data['shape'])
        self.dtype = dtype
        self.sample_ids = self.idx[0]

    def batch(self, sample_indices, max_len=None):
        sample_indices = np.asarray(sample_indices, dtype=np.int64)
        time_dim = self.shape[1] if max_len is None else min(self.shape[1], int(max_len))
        out = np.zeros((len(sample_indices), time_dim, self.shape[2]), dtype=self.dtype)
        sample_to_batch = {int(sid): pos for pos, sid in enumerate(sample_indices.tolist())}
        mask = np.isin(self.sample_ids, sample_indices)
        selected_idx = self.idx[:, mask]
        selected_values = self.values[mask]
        if selected_values.size == 0:
            return out
        if max_len is not None:
            t_mask = selected_idx[1] < time_dim
            selected_idx = selected_idx[:, t_mask]
            selected_values = selected_values[t_mask]
            if selected_values.size == 0:
                return out
        batch_axis = np.fromiter(
            (sample_to_batch[int(sid)] for sid in selected_idx[0]),
            dtype=np.int64,
            count=selected_idx.shape[1],
        )
        out[batch_axis, selected_idx[1], selected_idx[2]] = selected_values
        return out


class Dataset:
    def __init__(self, path, batch_size, device, shuffle=False):
        path = Path(path)
        self.visits = SparseBatchArray(path / 'code_x.npz', dtype=np.float32)
        self.labels = load_sparse(path / 'code_y.npz')
        self.lengths = np.load(path / 'visit_lens.npz')['lens'].astype(np.int64)
        self.indices = np.arange(len(self.labels))
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle

    def __iter__(self):
        for start in range(0, len(self.labels), self.batch_size):
            selected = self.indices[start:start + self.batch_size]
            lens_np = self.lengths[selected]
            max_len = max(1, int(lens_np.max()))
            yield (
                torch.as_tensor(self.visits.batch(selected, max_len=max_len), device=self.device),
                torch.as_tensor(lens_np, dtype=torch.long, device=self.device),
                torch.as_tensor(self.labels[selected], dtype=torch.float32, device=self.device),
            )

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
