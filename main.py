import argparse
import copy
import hashlib
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import torch
from torch.optim import SGD

sys.dont_write_bytecode = True

from MLdataset import load_fold, make_loader
from evaluation import do_metric
from model_wf import CEE
from myloss import Loss
from rf_pretrain import prepare_generator, save_weights


ROOT = Path(__file__).resolve().parent
LOSS_WEIGHTS = ("beta", "alpha", "gamma", "sigma", "eta")
METRICS = ("AP", "1-HL", "1-RL", "AUC", "1-OE", "1-Cov", "macro_AUC", "macro_F1", "micro_F1")


def experiment(args, data_path, split_path):
    dataset = args.dataset
    view, label, train = args.mask_view_ratio, args.mask_label_ratio, args.training_sample_ratio
    # Keep the original full-model signature so published checkpoints remain usable.
    config = {
        "version": 1, "dataset": dataset,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "folds_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "ablation_variant": "s3", "use_generator": True, "use_reconstruction": True,
        "use_contrast": True, "use_dual_graph": True,
        "mask_view_ratio": view, "mask_label_ratio": label, "training_sample_ratio": train,
        "n_z": args.n_z, "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "lr": args.lr, "momentum": args.momentum, "weight_decay": args.weight_decay,
        "label_graph_topk": args.label_graph_topk, "sample_graph_topk": args.sample_graph_topk,
        **{key: getattr(args, key) for key in LOSS_WEIGHTS},
    }
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    folder = f"s3_V{view:g}_L{label:g}_T{train:g}_{key}"
    return config, args.weights_dir / "models" / dataset / folder


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    predictions, labels = [], []
    for views, target, view_mask, _ in loader:
        _, pred, _ = model([x.to(device) for x in views], view_mask.to(device))
        predictions.append(pred.cpu())
        labels.append(target)
    scores = do_metric(torch.cat(predictions).numpy(), torch.cat(labels).numpy())
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite evaluation metrics: {scores}")
    return scores


def train_epoch(model, loader, optimizer, loss, graph, config, device):
    model.train()
    model.generator.eval()
    total = 0.0
    for views, labels, view_mask, label_mask in loader:
        views = [x.to(device) for x in views]
        view_mask = view_mask.to(device)
        recon, pred, completed = model(views, view_mask)
        classification = loss.LCE(pred, labels, label_mask)
        reconstruction = sum(
            loss.wmse_loss(x_hat, views[v], view_mask[:, v]) for v, x_hat in enumerate(recon)
        )
        smoothness = loss.calc_label_graph_smooth_loss(model, graph)
        gib = loss.calc_gib_kl_loss(model.ae.last_gib_mu, model.ae.last_gib_logvar)
        contrast = loss.calc_cross_view_contrastive_loss(model.ae.view_contrast_projector(completed))
        objective = (
            config["beta"] * classification + config["gamma"] * reconstruction
            + config["alpha"] * smoothness + config["sigma"] * gib + config["eta"] * contrast
        )
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        total += objective.item()
    return total / len(loader)


def train_fold(data, config, path, device, args):
    train = make_loader(data, "train", config["batch_size"])
    val = make_loader(data, "val", config["batch_size"])
    seed = config["seed"] + config["fold_idx"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    generator_path = prepare_generator(train.dataset, config, args.weights_dir / "generators", device, args.reuse_rf_only)
    torch.manual_seed(seed)
    model = CEE(data.dims, data.classes, config["n_z"], config["sample_graph_topk"]).to(device)
    model.generator.load_state_dict(torch.load(generator_path, map_location="cpu", weights_only=True))
    model.freeze_generator()
    loss = Loss()
    graph = loss.build_label_graph(train.dataset, device, config["label_graph_topk"])
    optimizer = SGD(model.ae.parameters(), lr=config["lr"], momentum=config["momentum"],
                    weight_decay=config["weight_decay"])
    best_score = -np.inf
    for epoch in range(config["epochs"]):
        value = train_epoch(model, train, optimizer, loss, graph, config, device)
        scores = evaluate(model, val, device)
        score = 0.5 * scores[0] + 0.25 * scores[2] + 0.25 * scores[3]
        print(f"Epoch {epoch + 1}: loss={value:.4f} val_AP={scores[0]:.4f}")
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    save_weights(path, {"config": config, "best_epoch": best_epoch, "model_state_dict": best_state})
    return model, best_epoch


def run_fold(data, config, path, device, args):
    if path.is_file():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config or not 0 <= checkpoint["best_epoch"] < config["epochs"]:
            raise ValueError(f"Incompatible model: {path}")
        model = CEE(data.dims, data.classes, config["n_z"], config["sample_graph_topk"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        best_epoch = checkpoint["best_epoch"]
        del checkpoint
        model.to(device)
        print(f"Loaded {path.name}. Skipping training and validation.")
    elif args.test_only:
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    else:
        model, best_epoch = train_fold(data, config, path, device, args)

    scores = evaluate(model, make_loader(data, "test", config["batch_size"]), device)
    print(f"Fold {config['fold_idx'] + 1}: test_AP={scores[0]:.4f}")
    return best_epoch, scores


def rounded(value):
    return str(Decimal(str(float(value))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def main(args, file_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataset = args.dataset
    view, label, train = args.mask_view_ratio, args.mask_label_ratio, args.training_sample_ratio
    print(f"{dataset} | view missing: {view} | label missing: {label} | {device}")
    base = args.root_dir / dataset
    data_path = base / f"{dataset}_six_view.mat"
    split_path = base / f"{dataset}_six_view_MaskRatios_{view}_LabelMaskRatio_{label}_TraindataRatio_{train}.mat"
    config, model_dir = experiment(args, data_path, split_path)
    epochs, results = [], []
    for fold in range(args.folds_num):
        data = load_fold(data_path, split_path, fold, train)
        path = model_dir / f"fold_{fold}_best.pth"
        epoch, scores = run_fold(data, {**config, "fold_idx": fold}, path, device, args)
        epochs.append(str(epoch))
        results.append(scores)
        del data

    stats = [f"{rounded(mean)}+{rounded(std)}" for mean, std in zip(np.mean(results, axis=0), np.std(results, axis=0))]
    params = {key: config[key] for key in (*LOSS_WEIGHTS, "label_graph_topk", "sample_graph_topk")}
    header = ["best_epochs", *(f"test_{name}" for name in METRICS), *params]
    values = ["|".join(epochs), *stats, *map(str, params.values())]
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(" ".join(header) + "\n" + " ".join(values) + "\n", encoding="utf-8")
    print(file_path.name, " ".join(f"{key}={val}" for key, val in zip(METRICS, stats)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate CEE for the selected split.")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--root-dir", type=Path, default=ROOT / "data")
    # Prefer bundled weights, then the separate download beside the project.
    weights_dir = ROOT / "weights"
    if not weights_dir.exists() and (ROOT.parent / "weights" / "models").is_dir():
        weights_dir = ROOT.parent / "weights"
    parser.add_argument("--weights-dir", type=Path, default=weights_dir)
    parser.add_argument("--records-dir", type=Path, default=ROOT / "newrecords")
    parser.add_argument("--datasets", nargs="+", default=["corel5k"])  # corel5k or pascal07
    parser.add_argument("--mask-view-ratio", type=float, default=0.5)
    parser.add_argument("--mask-label-ratio", type=float, default=0.5)
    parser.add_argument("--training-sample-ratio", type=float, default=0.7)
    parser.add_argument("--folds-num", type=int, default=10)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n_z", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=10.0)  # 10 for corel5k, 1 for pascal07
    parser.add_argument("--alpha", type=float, default=0.1)  # 0.1 for corel5k, 0.01 for pascal07
    parser.add_argument("--gamma", type=float, default=0.1)  # 0.1 for both datasets
    parser.add_argument("--sigma", type=float, default=1.0)  # 1 for corel5k, 0.1 for pascal07
    parser.add_argument("--eta", type=float, default=1.0)    # 1 for corel5k, 0.1 for pascal07
    parser.add_argument("--label-graph-topk", type=int, default=5)
    parser.add_argument("--sample-graph-topk", type=int, default=5)
    parser.add_argument("--reuse-rf-only", action="store_true", help="Require a pretrained generator for training.")
    parser.add_argument("--test-only", action="store_true", help="Stop instead of training a missing model.")
    args = parser.parse_args()
    if args.folds_num < 1 or args.epochs < 1 or args.batch_size < 2:
        parser.error("Use positive folds and epochs, and a batch size of at least 2.")
    if not 0 < args.training_sample_ratio < 0.85:
        parser.error("The training ratio must leave room for validation and testing.")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    for dataset in args.datasets:
        args.dataset = dataset
        file_path = args.records_dir / (
            f"{args.folds_num}_newfinal_{dataset}_ViewMask_{args.mask_view_ratio}"
            f"_LabelMask_{args.mask_label_ratio}_Training_{args.training_sample_ratio}.txt"
        )
        main(args, file_path)
