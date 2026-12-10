import argparse
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
if not hasattr(np, 'object'):
    np.object = object
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class EmbeddingBundle:
    codes: list
    descriptions: list
    embeddings: torch.Tensor
    model_path: str
    prompt_style: str


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)


def load_code_metadata(root: Path):
    with (root / 'encoded/code_map.pkl').open('rb') as f:
        mapping = pickle.load(f)
    metadata = json.loads((root / 'code_description_map.json').read_text(encoding='utf-8'))
    metadata = metadata.get('code_to_part', metadata)
    codes = [code for code, _ in sorted(mapping.items(), key=lambda item: item[1])]
    return codes, [metadata.get(str(code), '') for code in codes]


def build_label_prompt(code: str, description: str, prompt_style: str) -> str:
    if prompt_style == 'retail':
        return f'product code: {code}\nproduct description: {description}'
    return f'code: {code}\nname and maintenance description: {description}'


class SemanticProjector(nn.Module):
    def __init__(self, embedding_dim, bottleneck_dim=512, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(embedding_dim, bottleneck_dim), nn.ReLU(), nn.Dropout(dropout))
        self.scorer = nn.Sequential(
            nn.Linear(4 * bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward_logits(self, source, target):
        a, b = self.projector(source), self.projector(target)
        return self.scorer(torch.cat([a, b, torch.abs(a - b), a * b], dim=-1)).squeeze(-1)

    def forward_scores(self, source, target):
        return torch.sigmoid(self.forward_logits(source, target))


def row_topk_indices(row, topk, threshold=0.0, exclude=None):
    indices = np.flatnonzero(np.asarray(row) > threshold)
    if exclude is not None:
        indices = indices[indices != exclude]
    indices = indices[np.argsort(-np.asarray(row)[indices], kind='stable')]
    return indices if topk is None else indices[:topk]


def load_sparse_transition(path: Path) -> np.ndarray:
    with np.load(path) as data:
        out = np.zeros(tuple(data['shape']), dtype=np.float32)
        out[tuple(data['idx'])] = data['values']
    return out


def save_sparse_transition(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = np.where(matrix > 0)
    np.savez_compressed(path, idx=idx, values=matrix[idx], shape=matrix.shape)


def extract_embeddings(root: Path, model_path: str, prompt_style: str, device_name: str, batch_size: int = 16) -> Path:
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    configuration = AutoConfig.from_pretrained(model_path)
    if configuration.model_type != 'qwen2':
        raise ValueError('This pipeline requires a Qwen2.5 model using the qwen2 architecture')
    codes, descriptions = load_code_metadata(root)
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='right')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device(device_name)
    dtype = torch.float32 if device.type == 'cpu' else torch.bfloat16
    model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()

    prompts = [build_label_prompt(code, desc, prompt_style) for code, desc in zip(codes, descriptions)]
    batches = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            tokens = tokenizer(
                prompts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors='pt',
            ).to(device)
            hidden = model(**tokens, use_cache=False, return_dict=True).last_hidden_state
            batches.append(l2_normalize(masked_mean_pool(hidden, tokens['attention_mask']).float()).half().cpu())

    emb_path = root / 'intermediate/label_embeddings_qwen25.pt'
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = EmbeddingBundle(codes, descriptions, torch.cat(batches), str(model_path), prompt_style)
    torch.save(vars(bundle), emb_path)
    return emb_path


def positive_edges(transition_dense: np.ndarray, positive_topk: int = 20) -> List[Tuple[int, int]]:
    edges = []
    for src_idx in range(transition_dense.shape[0]):
        pos = row_topk_indices(transition_dense[src_idx], positive_topk, 0.0, exclude=src_idx)
        edges.extend((src_idx, int(tgt)) for tgt in pos.tolist())
    return edges


def build_pairs(transition_dense: np.ndarray, positive_topk: int, negatives_per_positive: int,
                rng: np.random.Generator, heldout_positive_edges: Optional[Set[Tuple[int, int]]] = None):
    heldout = heldout_positive_edges or set()
    src_list, tgt_list, cls_targets, reg_targets = [], [], [], []
    num_labels = transition_dense.shape[0]
    universe = np.arange(num_labels, dtype=np.int64)
    for src_idx in range(num_labels):
        row = transition_dense[src_idx]
        pos_all = row_topk_indices(row, positive_topk, 0.0, exclude=src_idx)
        if pos_all.size == 0:
            continue
        pos = np.asarray([int(t) for t in pos_all.tolist() if (src_idx, int(t)) not in heldout], dtype=np.int64)
        if pos.size > 0:
            src_list.extend([src_idx] * pos.size)
            tgt_list.extend(pos.tolist())
            cls_targets.extend([1.0] * pos.size)
            reg_targets.extend(row[pos].astype(np.float32).tolist())
        banned = np.zeros(num_labels, dtype=bool)
        banned[src_idx] = True
        banned[pos_all] = True
        pool = universe[~banned]
        if pool.size == 0:
            continue
        neg_count = min(pool.size, max(1, negatives_per_positive * max(1, pos_all.size)))
        sampled = rng.choice(pool, size=neg_count, replace=False)
        src_list.extend([src_idx] * sampled.size)
        tgt_list.extend(sampled.tolist())
        cls_targets.extend([0.0] * sampled.size)
        reg_targets.extend([0.0] * sampled.size)
    return (
        np.asarray(src_list, dtype=np.int64),
        np.asarray(tgt_list, dtype=np.int64),
        np.asarray(cls_targets, dtype=np.float32),
        np.asarray(reg_targets, dtype=np.float32),
    )


def train_projector(embeddings: torch.Tensor, transition_dense: np.ndarray, epochs: int, seed: int,
                    device: torch.device, heldout_positive_edges: Optional[Set[Tuple[int, int]]] = None,
                    seed_offset: int = 0) -> SemanticProjector:
    rng = np.random.default_rng(seed + seed_offset)
    src_idx, tgt_idx, cls_targets, reg_targets = build_pairs(
        transition_dense, positive_topk=20, negatives_per_positive=2, rng=rng,
        heldout_positive_edges=heldout_positive_edges,
    )
    order = rng.permutation(src_idx.shape[0])
    src_t = torch.from_numpy(src_idx[order])
    tgt_t = torch.from_numpy(tgt_idx[order])
    cls_t = torch.from_numpy(cls_targets[order])
    reg_t = torch.from_numpy(reg_targets[order])

    model = SemanticProjector(embedding_dim=embeddings.shape[1], bottleneck_dim=512, hidden_dim=512, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batch_size = 512

    for _ in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(src_t.size(0))
        for b in range(math.ceil(src_t.size(0) / batch_size)):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            logits = model.forward_logits(embeddings[src_t[idx].to(device)], embeddings[tgt_t[idx].to(device)])
            loss = F.binary_cross_entropy_with_logits(logits, cls_t[idx].to(device))
            loss = loss + 0.5 * F.mse_loss(torch.sigmoid(logits), reg_t[idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


def build_candidate_pairs(embeddings_cpu: torch.Tensor, transition_dense: np.ndarray,
                          device: torch.device, rng: np.random.Generator):
    z = F.normalize(embeddings_cpu.float().to(device), dim=-1)
    cosine_candidates = []
    for start in range(0, len(z), 256):
        scores = (z[start:start + 256] @ z.T).cpu().numpy()
        cosine_candidates.extend(row_topk_indices(row, 20, -np.inf, exclude=start + i) for i, row in enumerate(scores))

    sources, targets = [], []
    for i, row in enumerate(transition_dense):
        cands = set(row_topk_indices(row, 20, 0.0, exclude=i).tolist())
        cands.update(map(int, cosine_candidates[i]))
        pool = np.array([j for j in range(len(row)) if j != i and j not in cands], dtype=np.int64)
        cands.update(rng.choice(pool, size=min(len(pool), 4), replace=False).tolist())
        selected = sorted(cands - {i})
        sources.extend([i] * len(selected))
        targets.extend(selected)
    return np.asarray(sources, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def score_pairs(projector: SemanticProjector, embeddings: torch.Tensor, src_idx: np.ndarray,
                tgt_idx: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    projector.eval()
    scores = np.zeros((src_idx.shape[0],), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, src_idx.shape[0], batch_size):
            end = min(start + batch_size, src_idx.shape[0])
            bs = torch.from_numpy(src_idx[start:end]).to(device)
            bt = torch.from_numpy(tgt_idx[start:end]).to(device)
            scores[start:end] = projector.forward_scores(embeddings[bs], embeddings[bt]).cpu().numpy()
    return scores


def source_stratified_folds(edges: Sequence[Tuple[int, int]], num_folds: int, rng: np.random.Generator):
    by_source: Dict[int, List[int]] = {}
    for s, t in edges:
        by_source.setdefault(int(s), []).append(int(t))
    folds = [set() for _ in range(num_folds)]
    for s, tgts in by_source.items():
        arr = np.asarray(tgts, dtype=np.int64)
        rng.shuffle(arr)
        for offset, t in enumerate(arr.tolist()):
            folds[offset % num_folds].add((int(s), int(t)))
    return folds


def build_calibrated_prior(root: Path, config: dict, device_name: str) -> Path:
    seed = int(config['seed'])
    epochs = int(config['semantic_epochs'])
    output_topk = int(config['semantic_topk'])
    output_threshold = float(config['semantic_threshold'])

    set_seed(seed)
    device = torch.device(device_name if torch.cuda.is_available() or device_name == 'cpu' else 'cpu')
    transition_dense = load_sparse_transition(root / 'standard/train/transition_T_decay_multi.npz')
    bundle = EmbeddingBundle(**torch.load(root / 'intermediate/label_embeddings_qwen25.pt', map_location='cpu', weights_only=True))

    with (root / 'encoded/code_map.pkl').open('rb') as f:
        mapping = pickle.load(f)
    expected = [code for code, _ in sorted(mapping.items(), key=lambda item: item[1])]
    if bundle.codes != expected:
        raise ValueError('Embedding label order differs from dataset code map')

    embeddings_cpu = bundle.embeddings.float()
    embeddings = embeddings_cpu.to(device)
    rng = np.random.default_rng(seed)

    full_projector = train_projector(embeddings, transition_dense, epochs, seed, device)
    src_idx, tgt_idx = build_candidate_pairs(embeddings_cpu, transition_dense, device, rng)
    scores = score_pairs(full_projector, embeddings, src_idx, tgt_idx, device)

    all_pos = positive_edges(transition_dense, positive_topk=20)
    pair_to_index = {(int(s), int(t)): idx for idx, (s, t) in enumerate(zip(src_idx.tolist(), tgt_idx.tolist()))}
    for fold_id, heldout in enumerate(source_stratified_folds(all_pos, 3, rng), start=1):
        if not heldout:
            continue
        fold_projector = train_projector(embeddings, transition_dense, epochs, seed, device,
                                         heldout_positive_edges=heldout, seed_offset=fold_id * 1000)
        f_src = np.asarray([s for s, _ in heldout], dtype=np.int64)
        f_tgt = np.asarray([t for _, t in heldout], dtype=np.int64)
        f_scores = score_pairs(fold_projector, embeddings, f_src, f_tgt, device)
        for s, t, sc in zip(f_src.tolist(), f_tgt.tolist(), f_scores.tolist()):
            idx = pair_to_index.get((s, t))
            if idx is not None:
                scores[idx] = float(sc)

    n = transition_dense.shape[0]
    output = np.zeros((n, n), dtype=np.float32)
    for row_idx in range(n):
        mask = src_idx == row_idx
        if not np.any(mask):
            continue
        row_dense = np.zeros((n,), dtype=np.float32)
        row_dense[tgt_idx[mask]] = scores[mask]
        keep = row_topk_indices(row_dense, output_topk, output_threshold, exclude=row_idx)
        if keep.size:
            output[row_idx, keep] = row_dense[keep]

    out_path = root / 'standard/train/transition_T_llm.npz'
    save_sparse_transition(out_path, output)
    print('Saved semantic prior:', output.shape, int((output > 0).sum()))
    return out_path


def main():
    parser = argparse.ArgumentParser(description='Build Qwen2.5-7B calibrated semantic prior.')
    parser.add_argument('--config', default='configs/vehicle_qwen25.json')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--model-path', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stage', choices=['embeddings', 'prior', 'all'], default='all')
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    root = Path(args.data_root).resolve()
    prompt_style = config.get('prompt_style', 'automotive')

    if args.stage in ('embeddings', 'all'):
        extract_embeddings(root, args.model_path or config['qwen_model'], prompt_style, args.device, batch_size=16)
    if args.stage in ('prior', 'all'):
        build_calibrated_prior(root, config, args.device)


if __name__ == '__main__':
    main()
