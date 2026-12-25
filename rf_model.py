import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RectifiedFlowGenerator(nn.Module):
    def __init__(
        self,
        feature_dim,
        view_num,
        hidden_dim=1024,
        time_embed_dim=64,
        view_embed_dim=32,
        sample_steps=2,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.view_num = view_num
        self.sample_steps = sample_steps
        self.time_embed_dim = time_embed_dim

        self.source_view_embed = nn.Embedding(view_num, view_embed_dim)
        self.target_view_embed = nn.Embedding(view_num, view_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.velocity_net = nn.Sequential(
            nn.Linear(feature_dim + time_embed_dim + 2 * view_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def _time_embedding(self, t):
        if t.dim() == 0:
            t = t[None]
        half_dim = self.time_embed_dim // 2
        device = t.device
        freq = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=device, dtype=t.dtype) / max(half_dim - 1, 1)
        )
        args = t[:, None] * freq[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.time_embed_dim:
            emb = F.pad(emb, (0, self.time_embed_dim - emb.shape[-1]))
        return emb

    def forward(self, x_t, t, source_view, target_view):
        time_emb = self.time_mlp(self._time_embedding(t))
        source_emb = self.source_view_embed(source_view)
        target_emb = self.target_view_embed(target_view)
        return self.velocity_net(torch.cat([x_t, time_emb, source_emb, target_emb], dim=-1))

    @torch.no_grad()
    def ode_solve(self, source_z, source_view, target_view):
        steps = self.sample_steps
        z_t = source_z
        source_ids = torch.full((source_z.shape[0],), int(source_view), dtype=torch.long, device=source_z.device)
        target_ids = torch.full((source_z.shape[0],), int(target_view), dtype=torch.long, device=source_z.device)
        dt = 1.0 / float(steps)

        for step in range(steps):
            t = torch.full((source_z.shape[0],), step * dt, dtype=source_z.dtype, device=source_z.device)
            z_t = z_t + self.forward(z_t, t, source_ids, target_ids) * dt
        return z_t

    def complete(self, individual_zs, view_mask):
        completed = torch.stack(individual_zs, dim=1)
        view_mask = view_mask.to(device=completed.device, dtype=completed.dtype)
        batch_size = completed.shape[0]

        for target_view in range(self.view_num):
            missing_mask = view_mask[:, target_view] <= 0.5
            if not missing_mask.any():
                continue

            pred_sum = torch.zeros(batch_size, self.feature_dim, device=completed.device, dtype=completed.dtype)
            pred_count = torch.zeros(batch_size, 1, device=completed.device, dtype=completed.dtype)

            for source_view in range(self.view_num):
                if source_view == target_view:
                    continue
                pair_mask = missing_mask & (view_mask[:, source_view] > 0.5)
                if not pair_mask.any():
                    continue

                pred = self.ode_solve(
                    completed[pair_mask, source_view, :],
                    source_view=source_view,
                    target_view=target_view,
                )
                pred_sum[pair_mask] += pred
                pred_count[pair_mask] += 1.0

            fill_mask = pred_count.squeeze(1) > 0
            if fill_mask.any():
                completed[fill_mask, target_view, :] = pred_sum[fill_mask] / pred_count[fill_mask]

        return completed
