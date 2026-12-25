import tempfile
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from model_wf import CEE
from myloss import compute_observed_view_rf_velocity_loss


def save_weights(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / "weights.tmp"
        torch.save(state, temp)
        temp.replace(path)


def prepare_generator(dataset, config, directory, device, reuse_only):
    name = f"{config['dataset']}_fold{config['fold_idx']}_rf_generator.pth"
    # The original experiments shared a pretrained generator across rates.
    pretrained = directory / name
    if pretrained.is_file() and config["n_z"] == 512:
        return pretrained

    # Newly trained generators must not cross split or seed boundaries.
    path = directory / f"{config['folds_sha256'][:16]}_seed{config['seed']}_z{config['n_z']}" / name
    if path.is_file():
        return path
    if reuse_only:
        raise FileNotFoundError(f"No compatible generator for {name}")

    loader = DataLoader(dataset, batch_size=512, shuffle=True)
    dims = [x.shape[1] for x in dataset.views]
    model = CEE(dims, dataset.labels.shape[1], config["n_z"]).to(device)
    model.ae.eval()
    generator = model.generator
    epochs = 400
    lr = 2e-4
    warmup = min(5000, max(1, epochs * len(loader) // 10))
    optimizer = Adam(generator.parameters(), lr=lr)
    step = 0
    for epoch in range(epochs):
        total, count = 0.0, 0
        for views, _, view_mask, _ in loader:
            with torch.no_grad():
                encoded = model.ae.encode_views([x.to(device) for x in views])
            loss = compute_observed_view_rf_velocity_loss(generator, encoded, view_mask.to(device))
            if loss is None:
                continue
            step += 1
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            optimizer.param_groups[0]["lr"] = lr * min(1.0, step / warmup)
            optimizer.step()
            total += loss.item()
            count += 1
        if not count:
            raise ValueError("No observed view pairs for generator training")
        if (epoch + 1) % 10 == 0:
            print(f"Generator epoch {epoch + 1}: loss={total / count:.6f}")
    save_weights(path, generator.state_dict())
    return path
