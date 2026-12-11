import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

import time
import random

from BERT_data import load_data, IRS_IDS, tune_threshold, report


MODEL_DEFAULTS = {"microsoft/deberta-v3-base": dict(lr=2e-5, batch_size=16, epochs=6),
    "microsoft/deberta-v3-large": dict(lr=8e-6, batch_size=8, epochs=6),
    "bert-base-uncased": dict(lr=3e-5, batch_size=16, epochs=5)}


# Parse command-line arguments to the system
def _parse_args():
    parser = argparse.ArgumentParser()
    #TODO add defaults adn help later
    parser.add_argument("--model", type=str, default="bert-base-uncased")
    parser.add_argument("--human-only", action="store_true", default=False)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--load", type=str, help="saved run folder to retest without training")
    args = parser.parse_args()
    # set defaults based off of chosen args.model
    for key, value in MODEL_DEFAULTS.get(args.model, MODEL_DEFAULTS["bert-base-uncased"]).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    data = "human" if args.human_only else "synthetic"
    args.output = Path(args.load or args.output or f"results_BERT/{args.model.split('/')[-1]}-{data}-seed{args.seed}")
    return args


# model predicts on a given list of texts
@torch.no_grad()
def predict(model, tokenizer, texts, args, device):
    model.eval()
    out = []
    # batches in size of 64 texts
    for start in range (0, len(texts), 64):
        batch = tokenizer(texts[start:start+64], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)
        out.append(torch.sigmoid(model(**batch).logits).float().cpu())
    return torch.cat(out).numpy()


# converts every id in the list into a multi hot representation with 0.0 and 1.0
def multi_hot(id_lists):
    targets = torch.zeros(len(id_lists), len(IRS_IDS))
    for row, ids in enumerate(id_lists):
        targets[row, ids] = 1.0
    return targets


def train_model(model, tokenizer, train, val, args, device):
    steps = args.epochs * ((len(train) + args.batch_size - 1) // args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    # training loop
    print("\n----------------------------BEGIN TRAINING----------------------------\n")
    best_hits = -1
    best_state = None
    best_epoch = 0
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(train)       # shuffle training data each epoch
        # For every batch ...
        for start in tqdm(range(0, len(train), args.batch_size), desc=f"Epoch {epoch + 1}"):
            texts, ids = zip(*train[start:start+args.batch_size])
            batch = tokenizer(list(texts), padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)
            loss = model(**batch, labels=multi_hot(ids).to(device)).loss    # Binary Cross Entropy
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)        # cap gradient size
            optimizer.step()
            scheduler.step()
        # Validation
        val_probs = predict(model, tokenizer, [t for t, _ in val], args, device)
        val_hits = sum(int(p.argmax()) in ids for p, (_, ids) in zip(val_probs, val))
        print("\tEpoch: " + str(epoch+1) + " Loss: " + str(loss.item()) + " Number of Hits: " + str(val_hits) + " / " + str(len(val)))
        # store best result
        if val_hits > best_hits:
            best_hits = val_hits
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1

    print("\n----------------------------END TRAINING----------------------------\n")

    model.load_state_dict(best_state)
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    print("Saved model to " + str(args.output / "model"))
    return dict(model=args.model, seed=args.seed, data="human" if args.human_only else "augmented",
                lr=args.lr, batch_size=args.batch_size, epochs=args.epochs, max_length=args.max_length,
                train=len(train), val=len(val), validation_hit1=best_hits, selected_epoch=best_epoch)


if __name__ == '__main__':
    # start time
    start_time = time.time()

    # parse args
    args = _parse_args()
    print(args)

    # setup random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # try to run on gpu if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device used for training: " + str(device))

    # Read in data and split to train, dev, and test
    print("\n----------------------------LOADING DATA----------------------------\n")
    train, val, test = load_data(not args.human_only)
    print("Train " + str(len(train)) + " \tVal " + str(len(val)) + " \tTest " + str(len(test)))

    if args.load:
        # test a saved model
        tokenizer = AutoTokenizer.from_pretrained(args.output / "model")
        model = AutoModelForSequenceClassification.from_pretrained(args.output / "model").float().to(device)
        info = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
        for key in ("threshold", "test_cases", "results"):
            info.pop(key, None)
        print("Loaded model from " + str(args.output / "model"))
    else:
        # train a new model and test
        # setup model, tokenizer, optimizer, and scheduler
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        num_labels = len(IRS_IDS)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=num_labels, problem_type="multi_label_classification").float().to(device)
        info = train_model(model, tokenizer, train, val, args, device)

    
    print("\n----------------------------TEST AND EVAL----------------------------\n")
    best_val_probs = predict(model, tokenizer, [t for t, _ in val], args, device)
    tau = tune_threshold(val, best_val_probs)
    test_probs = predict(model, tokenizer, [t for t, _ in test], args, device)
    report(args.output, test, test_probs, tau, info)

    # end time
    end_time = time.time()
    print("Time to run: " + str(end_time - start_time) + " seconds")