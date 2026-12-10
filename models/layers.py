import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy import sparse


def _to_dense_float(matrix):
    array = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    return array.astype(np.float32, copy=False)


def _row_normalize(matrix):
    array = _to_dense_float(matrix).copy()
    row_sum = array.sum(axis=1, keepdims=True)
    valid = row_sum[:, 0] > 0
    array[valid] = array[valid] / row_sum[valid]
    return array


class SampleAdaptiveFusionTransitionLayer(nn.Module):
    def __init__(self, code_num, hidden_size, init_alpha=0.5, init_beta=0.5, dropout=0.1):
        super().__init__()
        self.code_num = code_num
        self.hidden_size = hidden_size
        self.linear_data = nn.Linear(hidden_size, code_num)
        self.linear_llm = nn.Linear(hidden_size, code_num)
        self.output_linear_data = nn.Linear(code_num, hidden_size)
        self.output_linear_llm = nn.Linear(code_num, hidden_size)
        for layer in [self.linear_data, self.linear_llm, self.output_linear_data, self.output_linear_llm]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.alpha_mlp = nn.Sequential(
            nn.Linear(hidden_size, max(8, hidden_size)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, hidden_size), 1),
        )
        self.alpha_bias = nn.Parameter(torch.tensor(float(init_alpha)))
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('T_data', None)
        self.register_buffer('T_llm', None)

    def set_transition_matrices(self, data_prior, semantic_prior):
        self.T_data = torch.from_numpy(_to_dense_float(data_prior))
        self.T_llm = torch.from_numpy(_to_dense_float(semantic_prior))

    def _select_last_valid(self, h, mask=None):
        if mask is None:
            return h[:, -1, :]
        lengths = mask.long().sum(dim=1).clamp(min=1)
        batch_idx = torch.arange(h.size(0), device=h.device)
        return h[batch_idx, lengths - 1]

    def forward(self, h, mask=None):
        z_data = self.output_linear_data(torch.matmul(self.linear_data(h), self.T_data))
        z_llm = self.output_linear_llm(torch.matmul(self.linear_llm(h), self.T_llm))
        last_context = self._select_last_valid(h, mask)
        alpha = torch.sigmoid(self.alpha_mlp(last_context) + self.alpha_bias).view(-1, 1, 1)
        beta = torch.sigmoid(self.beta)
        fused = self.dropout(alpha * z_data + (1.0 - alpha) * z_llm)
        output = h + beta * fused
        if mask is not None:
            output = output * mask.unsqueeze(-1).to(output.dtype)
        return output


class PredictionHead(nn.Module):
    def __init__(self, code_num, data_prior, semantic_prior, base_rates=None, dropout=0.47):
        super().__init__()
        self.code_num = code_num
        self.dropout = nn.Dropout(p=dropout)
        self.proj = nn.Linear(code_num, code_num)
        self.register_buffer('T_data', torch.from_numpy(_row_normalize(data_prior)))
        self.register_buffer('T_sem', torch.from_numpy(_row_normalize(semantic_prior)))

        self.logit_gamma_short = nn.Parameter(torch.tensor(0.85))
        self.logit_gamma_long = nn.Parameter(torch.tensor(2.20))

        self.item_repeat_scale_s = nn.Parameter(torch.zeros(code_num))
        self.item_repeat_scale_l = nn.Parameter(torch.zeros(code_num))
        self.item_data_scale = nn.Parameter(torch.zeros(code_num))
        self.item_sem_scale = nn.Parameter(torch.zeros(code_num))

        if base_rates is not None:
            p = np.clip(np.asarray(base_rates, dtype=np.float32), 1e-4, 1.0 - 1e-4)
            init_bias = np.log(p / (1.0 - p))
            self.base_bias = nn.Parameter(torch.from_numpy(init_bias))
        else:
            self.base_bias = nn.Parameter(torch.full((code_num,), -4.0, dtype=torch.float32))

        self.sample_gate = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 6),
        )
        with torch.no_grad():
            self.sample_gate[-1].weight.mul_(0.05)
            self.sample_gate[-1].bias.copy_(torch.tensor([2.5, 2.0, 0.0, 1.5, 0.2, 0.8]))

        self.log_temp_self = nn.Parameter(torch.tensor(0.0))
        self.log_temp_data = nn.Parameter(torch.tensor(0.0))
        self.log_temp_sem = nn.Parameter(torch.tensor(0.0))

    def forward(self, fused, visits, lengths):
        neural_logits = self.proj(self.dropout(fused))
        B, T, _ = visits.shape
        device = visits.device
        pos = torch.arange(T, device=device)[None, :]
        mask = (pos < lengths[:, None]).float()
        dist = (lengths[:, None] - 1 - pos).clamp_min(0).float()

        gamma_s = torch.sigmoid(self.logit_gamma_short)
        gamma_l = torch.sigmoid(self.logit_gamma_long)
        w_s = (gamma_s ** dist) * mask
        w_l = (gamma_l ** dist) * mask

        u_s = torch.bmm(w_s.unsqueeze(1), visits).squeeze(1) / w_s.sum(dim=1, keepdim=True).clamp_min(1e-6)
        u_l = torch.bmm(w_l.unsqueeze(1), visits).squeeze(1) / w_l.sum(dim=1, keepdim=True).clamp_min(1e-6)
        u_last = visits[torch.arange(B, device=device), (lengths - 1).clamp_min(0)]

        total_counts = (visits * mask.unsqueeze(-1)).sum(dim=1)
        unique_items = (total_counts > 0).float().sum(dim=1, keepdim=True)
        total_instances = total_counts.sum(dim=1, keepdim=True)
        mean_basket = total_instances / lengths.float().unsqueeze(1).clamp_min(1.0)
        repeat_ratio = (total_instances - unique_items) / total_instances.clamp_min(1.0)
        ctx = torch.cat([
            torch.log1p(lengths.float().unsqueeze(1)),
            torch.log1p(mean_basket),
            torch.log1p(unique_items),
            repeat_ratio,
            u_s.max(dim=1, keepdim=True).values,
            u_l.max(dim=1, keepdim=True).values,
        ], dim=1)

        gates = self.sample_gate(ctx)
        w_self_s = F.softplus(gates[:, 0:1])
        w_self_l = F.softplus(gates[:, 1:2])
        alpha = torch.sigmoid(gates[:, 2:3])
        beta_prop = F.softplus(gates[:, 3:4])
        w_neural = gates[:, 4:5]
        w_last = F.softplus(gates[:, 5:6])

        s_scale = torch.exp(self.item_repeat_scale_s.clamp(-2.0, 2.0))[None, :]
        l_scale = torch.exp(self.item_repeat_scale_l.clamp(-2.0, 2.0))[None, :]
        temp_self = torch.exp(self.log_temp_self.clamp(-2.0, 2.0))
        self_term = (
            w_self_s * torch.log1p(temp_self * u_s) * s_scale
            + w_self_l * torch.log1p(temp_self * u_l) * l_scale
            + w_last * u_last
        )

        u_prop = 0.5 * (u_s + u_l)
        u_prop_norm = u_prop / u_prop.sum(dim=1, keepdim=True).clamp_min(1e-6)

        d_scale = torch.exp(self.item_data_scale.clamp(-2.0, 2.0))[None, :]
        sem_scale = torch.exp(self.item_sem_scale.clamp(-2.0, 2.0))[None, :]
        z_data = torch.log1p(torch.exp(self.log_temp_data.clamp(-2.0, 3.0)) * torch.matmul(u_prop_norm, self.T_data) * 10.0) * d_scale
        z_sem = torch.log1p(torch.exp(self.log_temp_sem.clamp(-2.0, 3.0)) * torch.matmul(u_prop_norm, self.T_sem) * 10.0) * sem_scale
        prior_term = beta_prop * (alpha * z_data + (1.0 - alpha) * z_sem)

        return self.base_bias[None, :] + self_term + prior_term + w_neural * neural_logits


class ResidualInteractionFusion(nn.Module):
    def __init__(self, code_num, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.residual_mlp = nn.Sequential(
            nn.Linear(code_num * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, code_num),
        )
        self.output_norm = nn.LayerNorm(code_num)
        self.residual_scale = nn.Parameter(torch.tensor(-1.0))

    def forward(self, x, y, base_fused):
        interaction = torch.cat([x, y, x - y, x * y], dim=-1)
        residual = self.output_norm(self.residual_mlp(interaction))
        alpha = torch.sigmoid(self.residual_scale)
        return base_fused + alpha * residual


class ImprovedTCRF(nn.Module):
    def __init__(self, code_num, embed_dim=256, hidden_dim=512, num_experts=3, dropout=0.3):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_proj = nn.Sequential(
            nn.Linear(code_num, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Sigmoid(),
        )
        self.router = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_experts),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
            )
            for _ in range(num_experts)
        ])
        self.output_proj = nn.Linear(embed_dim, code_num)
        self.simple_fusion_weight = nn.Parameter(torch.tensor(0.7))
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, y, seq_len):
        simple_fusion = x + y + x * y
        x_feat = self.input_proj(x)
        y_feat = self.input_proj(y)
        time_emb = self.time_encoder(seq_len.float().unsqueeze(-1))
        router_input = torch.cat([x_feat, y_feat, time_emb], dim=-1)
        expert_weights = torch.softmax(self.router(router_input), dim=-1)
        concat_feat = torch.cat([x_feat, y_feat], dim=-1)
        expert_outputs = torch.stack([expert(concat_feat) for expert in self.experts], dim=1)
        tcrf_fused = self.dropout(self.layer_norm(torch.sum(expert_outputs * expert_weights.unsqueeze(-1), dim=1)))
        tcrf_output = self.output_proj(tcrf_fused)
        alpha = torch.sigmoid(self.simple_fusion_weight)
        return alpha * simple_fusion + (1.0 - alpha) * tcrf_output
