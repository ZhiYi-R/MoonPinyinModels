"""训练 MoonBiLSTM：中文文本 -> 带声调拼音.

用法：
  pixi run python train/train_MoonBiLSTM.py --smoke
  pixi run python train/train_MoonBiLSTM.py --epochs 10 --batch 128
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE)

from train.MoonBiLSTM import (
    PAD,
    UNK,
    Vocab,
    MoonBiLSTM,
    collate_fn,
    pinyin_sequence,
)

PROC = os.path.join(WORKSPACE, "data", "processed")
CKPT_DIR = os.path.join(WORKSPACE, "ckpts", "MoonBiLSTM")
LOG_BASE = os.path.join(WORKSPACE, "logs", "MoonBiLSTM")


def save_checkpoint(path, model, opt, sched, gstep, epoch, config):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "gstep": gstep,
            "epoch": epoch,
            "config": config,
        },
        path,
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    tot_loss = 0.0
    tot_n = 0
    correct = 0
    for x, y, lengths in tqdm(loader, desc="eval", leave=False):
        x = x.to(device)
        y = y.to(device)
        lengths = lengths.to("cpu")
        logits = model(x, lengths)
        loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

        preds = logits.argmax(dim=-1)
        mask = y != 0  # 忽略 pad
        n_nonpad = mask.sum().item()
        tot_loss += loss.item() * n_nonpad
        tot_n += n_nonpad
        correct += ((preds == y) & mask).sum().item()
    avg = tot_loss / max(tot_n, 1)
    acc = correct / max(tot_n, 1)
    return {"loss": avg, "acc": acc, "ppl": math.exp(min(avg, 20))}


class CharPinyinDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(PROC, "corpus.txt"))
    ap.add_argument("--outdir", default=CKPT_DIR)
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--max-lines", type=int, default=0, help="0=全部")
    ap.add_argument("--max-seq-len", type=int, default=300, help="单条样本最大长度，超过会被分块处理")
    ap.add_argument("--smoke", action="store_true", help="快速自检（子集+1 epoch）")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  threads={torch.get_num_threads()}", flush=True)

    if args.smoke:
        args.max_lines = 1000
        args.epochs = 1
        args.log_every = 50

    # ---------- 读取语料 ----------
    print(f"读取语料 {args.corpus}", flush=True)
    with open(args.corpus, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if args.max_lines > 0:
        lines = lines[: args.max_lines]
    print(f"句数 {len(lines):,}", flush=True)

    # ---------- 生成 char/pinyin 序列 ----------
    print("生成 char/pinyin 序列...", flush=True)
    t0 = time.time()
    char_seqs, pinyin_seqs = [], []
    for line in tqdm(lines, desc="pinyin"):
        if args.max_seq_len > 0 and len(line) > args.max_seq_len:
            chunks = [line[i:i + args.max_seq_len] for i in range(0, len(line), args.max_seq_len)]
        else:
            chunks = [line]
        for chunk in chunks:
            chars = list(chunk)
            pys = pinyin_sequence(chunk)
            if len(chars) != len(pys):
                # 安全：长度不一致则跳过
                continue
            char_seqs.append(chars)
            pinyin_seqs.append(pys)
    print(f"有效样本 {len(char_seqs):,}  ({time.time()-t0:.1f}s)", flush=True)

    if not char_seqs:
        raise ValueError("没有有效样本，请检查语料")

    # 让 <unk> 字符学习到 <unk> 标签，使 OOV 字符直接输出 <unk> 而不是 <non>
    for _ in range(100):
        char_seqs.append([UNK])
        pinyin_seqs.append([UNK])

    # ---------- 构建词表 ----------
    char_vocab = Vocab(specials=[PAD, UNK]).build(char_seqs)
    pinyin_vocab = Vocab(specials=[PAD, UNK, "<non>"]).build(pinyin_seqs)
    print(f"字表 {len(char_vocab):,}  拼音表 {len(pinyin_vocab):,}", flush=True)

    # 编码
    samples = [
        (char_vocab.encode(c), pinyin_vocab.encode(p))
        for c, p in zip(char_seqs, pinyin_seqs)
    ]

    # 训练/验证划分
    import random
    random.seed(42)
    idx = list(range(len(samples)))
    random.shuffle(idx)
    n_val = max(1, int(len(idx) * args.val_frac))
    val_idx, train_idx = set(idx[:n_val]), idx[n_val:]
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in sorted(val_idx)]
    print(f"样本 train={len(train_samples):,}  val={len(val_samples):,}", flush=True)

    train_loader = DataLoader(
        CharPinyinDataset(train_samples),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        CharPinyinDataset(val_samples),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    # ---------- 模型 ----------
    model = MoonBiLSTM(
        len(char_vocab),
        len(pinyin_vocab),
        args.embed,
        args.hidden,
        args.num_layers,
        args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数 {n_params:,}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    model_config = {
        "char_vocab_size": len(char_vocab),
        "pinyin_vocab_size": len(pinyin_vocab),
        "embed_dim": args.embed,
        "hidden_dim": args.hidden,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
    }

    # ---------- TensorBoard ----------
    log_dir = os.path.join(LOG_BASE, "run_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    writer.add_text("config", json.dumps(vars(args), ensure_ascii=False, indent=2))

    metrics = {"config": vars(args), "char_vocab_size": len(char_vocab),
               "pinyin_vocab_size": len(pinyin_vocab), "n_params": n_params,
               "epochs": []}

    # 保存词表
    char_vocab.save(os.path.join(args.outdir, "char_vocab.json"))
    pinyin_vocab.save(os.path.join(args.outdir, "pinyin_vocab.json"))

    gstep = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_n, ep_tok, t_start = 0.0, 0, 0, time.time()
        run_loss, run_n = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {ep}/{args.epochs}")
        for bi, (x, y, lengths) in enumerate(pbar, 1):
            x = x.to(device)
            y = y.to(device)
            lengths = lengths.to("cpu")

            logits = model(x, lengths)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item()
            opt.step()

            bs = y.numel()
            n_nonpad = (y != 0).sum().item()
            loss_val = loss.item()
            ep_loss += loss_val * n_nonpad
            ep_n += n_nonpad
            ep_tok += bs
            run_loss += loss_val * n_nonpad
            run_n += n_nonpad
            gstep += 1

            if gstep % 1000 == 0:
                ckpt_path = os.path.join(args.outdir, f"checkpoint_{gstep}.pt")
                save_checkpoint(ckpt_path, model, opt, sched, gstep, ep, model_config)
                pbar.write(f"  saved checkpoint {ckpt_path}")

            pbar.set_postfix({"loss": f"{loss_val:.4f}", "gn": f"{gn:.4f}"})

            if gstep % args.log_every == 0:
                dt = time.time() - t_start
                writer.add_scalar("train/step_loss", run_loss / max(run_n, 1), gstep)
                writer.add_scalar("train/tokens_per_sec", ep_tok / dt, gstep)
                writer.add_scalar("train/grad_norm", gn, gstep)
                writer.add_scalar("train/lr", opt.param_groups[0]["lr"], gstep)
                run_loss, run_n = 0.0, 0

        tr_loss = ep_loss / max(ep_n, 1)
        ep_time = time.time() - t_start

        # 验证
        va = evaluate(model, val_loader, criterion, device)
        sched.step()

        writer.add_scalar("epoch/train_loss", tr_loss, ep)
        writer.add_scalar("epoch/train_ppl", math.exp(min(tr_loss, 20)), ep)
        writer.add_scalar("epoch/val_loss", va["loss"], ep)
        writer.add_scalar("epoch/val_ppl", va["ppl"], ep)
        writer.add_scalar("epoch/val_acc", va["acc"], ep)
        writer.add_scalar("epoch/time_sec", ep_time, ep)

        train_ppl = math.exp(min(tr_loss, 20))
        rec = {"epoch": ep, "train_loss": round(tr_loss, 4),
               "train_ppl": round(train_ppl, 2),
               "val_loss": round(va["loss"], 4),
               "val_ppl": round(va["ppl"], 2),
               "val_acc": round(va["acc"], 4),
               "time_sec": round(ep_time, 1)}
        metrics["epochs"].append(rec)
        print(f"[epoch {ep}] train_loss={tr_loss:.4f} ppl={train_ppl:.1f} | "
              f"val_loss={va['loss']:.4f} ppl={va['ppl']:.1f} val_acc={va['acc']*100:.2f}% "
              f"| {ep_time:.0f}s", flush=True)

        # 保存 checkpoint
        save_checkpoint(
            os.path.join(args.outdir, f"checkpoint_{gstep}.pt"),
            model, opt, sched, gstep, ep, model_config,
        )

        # 释放 cuDNN / torch 缓存的显存，避免跨 epoch 的显存预留持续增长
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    writer.close()

    # 保存最终模型
    torch.save({"state_dict": model.state_dict(), "config": model_config}, os.path.join(args.outdir, "model.pt"))
    with open(os.path.join(args.outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 -> {args.outdir}  (model.pt / char_vocab.json / pinyin_vocab.json / metrics.json)", flush=True)
    print(f"查看训练曲线: pixi run tensorboard --logdir {LOG_BASE}", flush=True)


if __name__ == "__main__":
    main()
