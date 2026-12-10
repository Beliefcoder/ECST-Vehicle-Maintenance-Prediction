import math
import torch
from torch import nn
from .layers import (
    SampleAdaptiveFusionTransitionLayer,
    PredictionHead,
    ImprovedTCRF,
    ResidualInteractionFusion,
)


class Model(nn.Module):
    def __init__(self, code_num, data_prior, semantic_prior, base_rates=None, dropout=0.47, prediction_head='adaptive'):
        super().__init__()
        self.context_interaction = ContextInteractionLayer(code_num, hidden_dim=128, dropout=dropout)
        self.time_layer4 = nn.Linear(10, code_num)
        self.retain = RETAIN(input_dim=code_num, hidden_dim=10)
        self.selfattention = SelfAttention(10)
        self.tcrf = ImprovedTCRF(code_num=code_num)
        self.window_weights = nn.Parameter(torch.ones(3) / 3)
        self.lstm = nn.LSTM(code_num, 10, 10, batch_first=True)
        self.layernorm1 = nn.LayerNorm(10)
        self.layernorm2 = nn.LayerNorm(10)
        self.output1_norm = nn.LayerNorm(code_num)
        self.output2_norm = nn.LayerNorm(code_num)
        self.output1_scale = nn.Parameter(torch.tensor(1.0))
        self.output2_scale = nn.Parameter(torch.tensor(1.0))
        self.residual_interaction_fusion = ResidualInteractionFusion(code_num, max(128, code_num // 2), dropout)
        self.sample_adaptive_fusion_transition_layer = SampleAdaptiveFusionTransitionLayer(code_num, 10, dropout=dropout)
        self.sample_adaptive_fusion_transition_layer.set_transition_matrices(data_prior, semantic_prior)
        if prediction_head == 'linear':
            self.prediction_head = nn.Linear(code_num, code_num)
        elif prediction_head == 'adaptive':
            self.prediction_head = PredictionHead(code_num, data_prior, semantic_prior, base_rates=base_rates, dropout=dropout)
        else:
            raise ValueError(f'Unknown prediction head: {prediction_head!r}')

    def forward(self, code_x, lengths):
        visits = code_x.float()
        codes = self.retain(visits, lengths)
        context = self.output2_norm(self.context_interaction(visits, codes, lengths)) * self.output2_scale

        positions = torch.arange(visits.size(1), device=visits.device)[None, :]
        mask = positions < lengths[:, None]
        packed = nn.utils.rnn.pack_padded_sequence(visits, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=visits.size(1))
        encoded = self.layernorm1(encoded) * mask.unsqueeze(-1)
        encoded = self.selfattention(encoded, mask=mask)
        encoded = self.sample_adaptive_fusion_transition_layer(encoded, mask=mask)
        encoded = self.layernorm2(encoded) * mask.unsqueeze(-1)

        windows = []
        for window in (3, 10, None):
            start = torch.zeros_like(lengths) if window is None else (lengths - window).clamp_min(0)
            window_mask = mask & (positions >= start[:, None])
            windows.append((encoded * window_mask.unsqueeze(-1)).sum(1))
        weights = self.window_weights.softmax(0)
        temporal = self.time_layer4(sum(w * v for w, v in zip(weights, windows)))
        temporal = self.output1_norm(temporal) * self.output1_scale

        fused = self.tcrf(temporal, context, lengths)
        fused = self.residual_interaction_fusion(temporal, context, base_fused=fused)
        if isinstance(self.prediction_head, nn.Linear):
            return self.prediction_head(fused)
        return self.prediction_head(fused, visits, lengths)


class RETAIN(nn.Module):
    def __init__(self, input_dim, hidden_dim=10):
        super().__init__()
        self.rnn_alpha = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=5, batch_first=True)
        self.rnn_beta = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=5, batch_first=True)
        self.w_a = nn.Parameter(torch.rand(hidden_dim, 1))
        self.b_a = nn.Parameter(torch.rand(1))
        self.w_b = nn.Parameter(torch.rand(hidden_dim, 1))
        self.b_b = nn.Parameter(torch.rand(1))

    def forward(self, x, visit_lens):
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < visit_lens[:, None]
        mask_attention = -1e9 * (1.0 - mask.float()).unsqueeze(-1)
        h_a, _ = self.rnn_alpha(x)
        alpha = torch.softmax(torch.matmul(h_a, self.w_a) + self.b_a + mask_attention, dim=1)
        h_b, _ = self.rnn_beta(x)
        beta = torch.tanh(torch.matmul(h_b, self.w_b) + self.b_b)
        return torch.sum(alpha * beta * x, dim=1)


class ContextInteractionLayer(nn.Module):
    def __init__(self, code_num, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.fc_x = nn.Linear(code_num, hidden_dim)
        self.fc_c = nn.Linear(code_num, hidden_dim, bias=False)
        self.fc_mul = nn.Linear(code_num, hidden_dim, bias=False)
        self.fc_diff = nn.Linear(code_num, hidden_dim, bias=False)
        self.post = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, code_num),
        )

    def forward(self, visits, global_context, lengths):
        mask = (torch.arange(visits.size(1), device=visits.device)[None, :] < lengths[:, None]).float()
        ctx = global_context.unsqueeze(1)
        h = (
            self.fc_x(visits)
            + self.fc_c(ctx)
            + self.fc_mul(visits * ctx)
            + self.fc_diff(torch.abs(visits - ctx))
        )
        out = self.post(h) * mask.unsqueeze(-1)
        return out.sum(dim=1) / lengths.float().unsqueeze(-1).clamp_min(1.0)


class SelfAttention(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.embed_size = embed_size
        self.values = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.queries = nn.Linear(embed_size, embed_size, bias=False)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, x, mask=None):
        values = self.values(x)
        keys = self.keys(x)
        queries = self.queries(x)
        energy = torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(self.embed_size)
        if mask is not None:
            energy = energy.masked_fill(~mask.unsqueeze(1), float('-inf'))
        attention = torch.nan_to_num(torch.softmax(energy, dim=2), nan=0.0)
        if mask is not None:
            attention = attention * mask.unsqueeze(-1).to(attention.dtype)
        out = self.fc_out(torch.bmm(attention, values))
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out
