"""Compare GPT, CMAT and its ablations under the same settings.

python run_experiments.py --data_path DATA/wikitext103_train.txt --max_chars 2000000
python run_experiments.py --recall
"""
import argparse
import math
from datetime import datetime
from pathlib import Path

import pandas as pd
import tiktoken
import torch

from baseline import GPTModel
from data import create_dataloader, make_needle_recall_data
from model import CMATModel, make_cmat_config
from train_utils import (calc_loss_loader, count_parameters, evaluate_needle_recall,
                         train_model, train_needle_recall_task)

RESULT_DIR = Path(__file__).resolve().parent / "RESULT"


def build_models(vocab_size):
    """name -> (model class, config). Only the listed setting differs."""
    cfg = make_cmat_config(vocab_size)
    return {
        "gpt": (GPTModel, cfg),
        "gpt_7_layers": (GPTModel, {**cfg, "n_layers": 7}),  # about as many layer weights as CMAT
        "local_only": (CMATModel, make_cmat_config(vocab_size, use_memory=False)),
        "no_gate": (CMATModel, make_cmat_config(vocab_size, use_gate=False)),
        "cmat": (CMATModel, cfg),
    }


def layer_parameters(model):
    """Parameters inside the transformer layers (embeddings and output excluded)."""
    return count_parameters(model.transformer_blocks)


def run_language(args, device):
    tokenizer = tiktoken.get_encoding("gpt2")
    text = Path(args.data_path).read_text(encoding="utf-8")[:args.max_chars]
    ids = tokenizer.encode(text, disallowed_special=())
    a, b = int(len(ids) * 0.8), int(len(ids) * 0.9)
    train_ids, val_ids, test_ids = ids[:a], ids[a:b], ids[b:]

    rows = []
    for seed in args.seeds:
        for name, (model_class, cfg) in build_models(tokenizer.n_vocab).items():
            print(f"\n=== {name}, seed {seed} ===")
            length = cfg["context_length"]
            train_loader = create_dataloader(train_ids, length, length, args.batch_size, True, True)
            val_loader = create_dataloader(val_ids, length, length, args.batch_size, False, False)
            test_loader = create_dataloader(test_ids, length, length, args.batch_size, False, False)
            # same seed for every model: same batch order
            train_loader.sampler.generator = torch.Generator().manual_seed(seed)
            torch.manual_seed(seed)
            model = model_class(cfg).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
            result = train_model(model, train_loader, val_loader, optimizer, device,
                                 args.epochs, eval_freq=100, eval_iter=20,
                                 max_train_batches=args.max_train_batches)
            test_loss = calc_loss_loader(model, test_loader, device)  # all test batches
            rows.append({"model": name, "seed": seed,
                         "params_M": count_parameters(model) / 1e6,
                         "layer_params_M": layer_parameters(model) / 1e6,
                         "test_loss": test_loss, "perplexity": math.exp(test_loss),
                         "train_seconds": result["elapsed_sec"]})
    return pd.DataFrame(rows)


def run_recall(args, device):
    """The answer sits in chunk 1 and is asked for at the very end."""
    cfg = make_cmat_config(128)
    length = cfg["context_length"]
    train_x, train_y = make_needle_recall_data(args.recall_examples, length, 128, seed=1)
    test_x, test_y = make_needle_recall_data(1000, length, 128, seed=999)  # never trained on

    rows = []
    for seed in args.seeds:
        for name, (model_class, model_cfg) in build_models(128).items():
            print(f"\n=== {name}, seed {seed} ===")
            torch.manual_seed(seed)
            model = model_class(model_cfg).to(device)
            accuracy = train_needle_recall_task(model, train_x, train_y, test_x, test_y,
                                                device, num_epochs=args.recall_epochs)
            rows.append({"model": name, "seed": seed, "unseen_accuracy": accuracy})
            if name == "cmat":  # same trained model with memory switched off
                model.ignore_memory = True
                accuracy = evaluate_needle_recall(model, test_x, test_y, device)
                rows.append({"model": "cmat_memory_off", "seed": seed, "unseen_accuracy": accuracy})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path")
    parser.add_argument("--recall", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_chars", type=int, default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--recall_epochs", type=int, default=30)
    parser.add_argument("--recall_examples", type=int, default=4000)
    args = parser.parse_args()
    if not args.recall and not args.data_path:
        parser.error("give --data_path or --recall")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table = run_recall(args, device) if args.recall else run_language(args, device)

    RESULT_DIR.mkdir(exist_ok=True)
    kind = "recall" if args.recall else "language"
    path = RESULT_DIR / f"{kind}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    table.to_csv(path, index=False)
    print("\n", table.to_string(index=False))
    print("\nAverage over seeds (mean and std):")
    print(table.drop(columns="seed").groupby("model").agg(["mean", "std"]).T)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
