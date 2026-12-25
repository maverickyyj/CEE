import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear

from rf_model import RectifiedFlowGenerator


class Encoder(nn.Module):
    def __init__(self, n_dim, dims, n_z):
        super().__init__()
        self.enc_1 = Linear(n_dim, dims[0])
        self.enc_2 = Linear(dims[0], dims[1])
        self.enc_3 = Linear(dims[1], dims[2])
        self.z_layer = Linear(dims[2], n_z)
        self.z_b0 = nn.BatchNorm1d(n_z)

    def forward(self, x):
        enc_h1 = F.relu(self.enc_1(x))
        enc_h2 = F.relu(self.enc_2(enc_h1))
        enc_h3 = F.relu(self.enc_3(enc_h2))
        return self.z_b0(self.z_layer(enc_h3))


class Decoder(nn.Module):
    def __init__(self, n_dim, dims, n_z):
        super().__init__()
        self.dec_1 = Linear(n_z, dims[2])
        self.dec_2 = Linear(dims[2], dims[1])
        self.dec_3 = Linear(dims[1], dims[0])
        self.x_bar_layer = Linear(dims[0], n_dim)

    def forward(self, z):
        dec_h1 = F.relu(self.dec_1(z))
        dec_h2 = F.relu(self.dec_2(dec_h1))
        dec_h3 = F.relu(self.dec_3(dec_h2))
        return self.x_bar_layer(dec_h3)


class SampleGraphAttention(nn.Module):
    def __init__(self, n_z, topk=5):
        super().__init__()
        self.topk = int(topk)
        self.query_proj = Linear(n_z, n_z, bias=False)
        self.key_proj = Linear(n_z, n_z, bias=False)
        self.value_proj = Linear(n_z, n_z, bias=False)
        self.residual_gate = Linear(n_z * 2, 1)
        self.scale = n_z ** -0.5

    def build_knn_mask(self, fused_z):
        sample_num = fused_z.shape[0]
        if sample_num <= 1:
            return torch.zeros(sample_num, sample_num, dtype=torch.bool, device=fused_z.device)

        normalized_z = F.normalize(fused_z.detach(), dim=-1)
        similarity = torch.matmul(normalized_z, normalized_z.t())
        similarity.fill_diagonal_(-torch.inf)
        neighbor_num = min(max(self.topk, 1), sample_num - 1)
        neighbor_index = similarity.topk(k=neighbor_num, dim=1).indices
        graph_mask = torch.zeros_like(similarity, dtype=torch.bool)
        graph_mask.scatter_(1, neighbor_index, True)
        graph_mask = graph_mask | graph_mask.t()
        graph_mask.fill_diagonal_(False)
        return graph_mask

    def forward(self, fused_z):
        sample_num = fused_z.shape[0]
        graph_mask = self.build_knn_mask(fused_z)
        if sample_num <= 1:
            neighbor_z = torch.zeros_like(fused_z)
            residual_gate = fused_z.new_zeros(sample_num, 1)
            return neighbor_z, residual_gate

        query = self.query_proj(fused_z)
        key = self.key_proj(fused_z)
        value = self.value_proj(fused_z)
        attention_logits = torch.matmul(query, key.t()) * self.scale
        attention_logits = attention_logits.masked_fill(~graph_mask, -1e9)
        attention = torch.softmax(attention_logits, dim=-1)
        attention = attention.masked_fill(~graph_mask, 0.0)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        neighbor_z = torch.matmul(attention, value)
        residual_gate = 0.1 * torch.sigmoid(self.residual_gate(torch.cat([fused_z, neighbor_z], dim=-1)))
        return F.elu(neighbor_z), residual_gate


class AE(nn.Module):
    def __init__(
        self,
        n_input,
        n_z,
        nLabel,
        sample_graph_topk=5,
        gib_logvar_min=-6.0,
        gib_logvar_max=2.0,
    ):
        super().__init__()
        dims = []
        for width in n_input:
            first = round(width * 0.8)
            dims.append((first, round(first * 0.8), 1500))

        self.encoder_list = nn.ModuleList([Encoder(n_input[i], dims[i], n_z) for i in range(len(n_input))])
        self.decoder_list = nn.ModuleList([Decoder(n_input[i], dims[i], n_z) for i in range(len(n_input))])
        self.regression = Linear(n_z, nLabel)
        self.act = nn.Sigmoid()
        self.sample_gat = SampleGraphAttention(n_z, topk=sample_graph_topk)
        self.gib_logvar_min = float(gib_logvar_min)
        self.gib_logvar_max = float(gib_logvar_max)
        self.gib_mu = Linear(n_z, n_z)
        self.gib_logvar = Linear(n_z, n_z)
        self.view_contrast_projector = nn.Sequential(
            Linear(n_z, n_z),
            nn.ReLU(),
            Linear(n_z, 128),
        )

        self.last_gib_mu = None
        self.last_gib_logvar = None

    def encode_views(self, mul_X):
        return [enc(mul_X[view_idx]) for view_idx, enc in enumerate(self.encoder_list)]

    def decode_views(self, individual_zs):
        return [dec(individual_zs[view_idx]) for view_idx, dec in enumerate(self.decoder_list)]

    def classify_fused_samples(self, fused_z):
        neighbor_z, residual_gate = self.sample_gat(fused_z)

        hidden = F.relu(neighbor_z)
        mu = self.gib_mu(hidden)
        logvar = self.gib_logvar(hidden).clamp(self.gib_logvar_min, self.gib_logvar_max)
        if self.training:
            std = torch.exp(0.5 * logvar)
            graph_information = mu + torch.randn_like(std) * std
        else:
            graph_information = mu

        graph_fused_z = fused_z + residual_gate * graph_information
        prediction = self.act(self.regression(F.relu(graph_fused_z)))

        self.last_gib_mu = mu
        self.last_gib_logvar = logvar
        return prediction


class CEE(nn.Module):
    def __init__(self, dims, classes, n_z=512, sample_graph_topk=5):
        super().__init__()
        self.ae = AE(dims, n_z, classes, sample_graph_topk=sample_graph_topk)
        self.generator = RectifiedFlowGenerator(n_z, len(dims), sample_steps=2)

    def forward(self, views, view_mask):
        encoded = self.ae.encode_views(views)
        reconstruction = self.ae.decode_views(encoded) if self.training else None
        completed = self.generator.complete(encoded, view_mask)
        prediction = self.ae.classify_fused_samples(completed.mean(dim=1))
        return reconstruction, prediction, completed

    def freeze_generator(self):
        self.generator.eval()
        self.generator.requires_grad_(False)
