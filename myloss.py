import torch
import torch.nn.functional as F


class Loss:
    def LCE(self, pre, label, inc_L_ind):
        eps = max(torch.finfo(pre.dtype).eps, 1e-7)
        pre = torch.clamp(pre, eps, 1.0 - eps)
        label = label.to(device=pre.device, dtype=pre.dtype)
        inc_L_ind = inc_L_ind.to(device=pre.device, dtype=pre.dtype)
        bce_loss = -(
            label * torch.log(pre) * inc_L_ind
            + (1.0 - label) * torch.log(1.0 - pre) * inc_L_ind
        )
        return bce_loss.mean()

    def wmse_loss(self, input, target, weight):
        weight = weight.to(device=input.device, dtype=input.dtype).view(-1, 1)
        loss = ((target - input) * weight).pow(2)
        return loss.mean()

    def build_label_graph(self, train_dataset, device, label_graph_topk):
        label_graph_topk = int(label_graph_topk)
        labels = torch.as_tensor(train_dataset.labels, dtype=torch.float32)
        label_mask = torch.as_tensor(train_dataset.label_mask, dtype=torch.float32)
        observed = label_mask > 0.5
        observed_positive = (labels > 0.5) & observed
        label_num = labels.shape[1]

        cooccurrence = torch.zeros(label_num, label_num, dtype=torch.float32)
        for source_label in range(label_num):
            source_positive = observed_positive[:, source_label]
            if not source_positive.any():
                continue
            denominator = (source_positive[:, None] & observed).sum(dim=0).float()
            numerator = (source_positive[:, None] & observed_positive).sum(dim=0).float()
            valid_targets = denominator > 0
            cooccurrence[source_label, valid_targets] = (
                numerator[valid_targets] / denominator[valid_targets]
            )

        cooccurrence.fill_diagonal_(0.0)

        if 0 < label_graph_topk < label_num:
            topk_values, topk_indices = torch.topk(cooccurrence, k=label_graph_topk, dim=1)
            topk_mask = torch.zeros_like(cooccurrence, dtype=torch.bool)
            topk_mask.scatter_(1, topk_indices, topk_values > 0)
            cooccurrence = cooccurrence.masked_fill(~topk_mask, 0.0)

        adjacency = cooccurrence + torch.eye(label_num, dtype=torch.float32)
        adjacency = adjacency / adjacency.sum(dim=1, keepdim=True)
        return adjacency.to(device)

    def calc_label_graph_smooth_loss(self, model, label_adjacency):
        classifier_weight = model.ae.regression.weight
        graph_weight = label_adjacency.to(
            device=classifier_weight.device,
            dtype=classifier_weight.dtype,
        ).clone()
        graph_weight.fill_diagonal_(0.0)
        pair_distance = (
            classifier_weight[:, None, :] - classifier_weight[None, :, :]
        ).pow(2).sum(dim=-1)
        denominator = graph_weight.sum()
        if denominator <= 0:
            return pair_distance.sum() * 0.0
        return (pair_distance * graph_weight).sum() / denominator

    def calc_gib_kl_loss(self, mu, logvar):
        return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean()

    def calc_cross_view_contrastive_loss(self, projected_views, temperature=0.2):
        batch_size, view_num, feature_dim = projected_views.shape
        if batch_size < 2 or view_num < 2:
            return projected_views.sum() * 0.0

        features = F.normalize(projected_views.reshape(-1, feature_dim), dim=-1)
        sample_ids = torch.arange(batch_size, device=features.device).repeat_interleave(view_num)
        view_ids = torch.arange(view_num, device=features.device).repeat(batch_size)

        same_sample = sample_ids[:, None].eq(sample_ids[None, :])
        same_view = view_ids[:, None].eq(view_ids[None, :])
        positive_mask = same_sample & ~same_view
        negative_mask = ~same_sample
        denominator_mask = positive_mask | negative_mask

        logits = torch.matmul(features, features.t()) / max(float(temperature), 1e-6)
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        log_denominator = torch.logsumexp(
            logits.masked_fill(~denominator_mask, -torch.inf),
            dim=1,
        )
        positive_count = positive_mask.sum(dim=1).clamp_min(1)
        positive_log_prob = (
            (logits - log_denominator.unsqueeze(1)).masked_fill(~positive_mask, 0.0).sum(dim=1)
            / positive_count
        )
        return -positive_log_prob.mean()


def compute_observed_view_rf_velocity_loss(generator, observed_zs, inc_v_ind):
    loss_sum = None
    total_elements = 0
    view_num = len(observed_zs)

    for source_view in range(view_num):
        for target_view in range(view_num):
            if source_view == target_view:
                continue

            pair_mask = (inc_v_ind[:, source_view] > 0.5) & (inc_v_ind[:, target_view] > 0.5)
            pair_count = int(pair_mask.sum().item())
            if pair_count == 0:
                continue

            z_0 = observed_zs[source_view][pair_mask]
            z_1 = observed_zs[target_view][pair_mask]
            t = torch.rand(pair_count, device=z_0.device, dtype=z_0.dtype)
            z_t = (1.0 - t[:, None]) * z_0 + t[:, None] * z_1
            target_velocity = z_1 - z_0
            source_ids = torch.full(
                (pair_count,), source_view, dtype=torch.long, device=z_0.device
            )
            target_ids = torch.full(
                (pair_count,), target_view, dtype=torch.long, device=z_0.device
            )
            predicted_velocity = generator(z_t, t, source_ids, target_ids)

            pair_loss = (predicted_velocity - target_velocity).pow(2).sum()
            loss_sum = pair_loss if loss_sum is None else loss_sum + pair_loss
            total_elements += target_velocity.numel()

    return loss_sum / total_elements if total_elements else None
