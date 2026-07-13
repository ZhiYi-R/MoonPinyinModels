"""训练 MooNgram 神经 N-gram 语言模型 (PyTorch + TensorBoard).

用法:
  pixi run train/train_MooNgram.py --smoke            # 快速自检
  pixi run train/train_MooNgram.py --epochs 3         # 正式训练
  训练后查看曲线: pixi run tensorboard --logdir logs/MooNgram
"""
import argparse, json, math, os, pickle, time
from collections import Counter

import jieba
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import sys
WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE)
from train.MooNgram import PAD, UNK, BOS, Vocab, MooNgram, build_samples

PROC = r"d:\Projects\MoonPinyin\data\processed"
CKPT_DIR = os.path.join(WORKSPACE, "ckpts", "MooNgram")
LOG_BASE = os.path.join(WORKSPACE, "logs", "MooNgram")


def tokenize_corpus(corpus_path, userdict, cache_path):
    """jieba 分词(带缓存), 返回 list[list[str]]."""
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    jieba.load_userdict(userdict)
    lines = open(corpus_path, encoding="utf-8").read().splitlines()
    out = [list(jieba.cut(s)) for s in lines]
    with open(cache_path, "wb") as f:
        pickle.dump(out, f, protocol=4)
    return out


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot_loss, tot_n, top1, top5 = 0.0, 0, 0, 0
    for x, y in tqdm(loader, desc="eval", leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y, reduction="sum")
        tot_loss += loss.item()
        tot_n += y.numel()
        top1 += (logits.argmax(1) == y).sum().item()
        top5 += (logits.topk(5, dim=1).indices == y.unsqueeze(1)).any(1).sum().item()
    avg = tot_loss / max(tot_n, 1)
    return {"loss": avg, "ppl": math.exp(min(avg, 20)),
            "top1": top1 / max(tot_n, 1), "top5": top5 / max(tot_n, 1)}


def save_checkpoint(path, model, opt, sched, gstep, epoch, config, log_dir=None):
    """保存训练状态，可用于 resume 训练."""
    torch.save({"state_dict": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "gstep": gstep, "epoch": epoch,
                "config": config,
                "log_dir": log_dir},
               path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=PROC + r"\corpus.txt")
    ap.add_argument("--userdict", default=PROC + r"\user_dict.txt")
    ap.add_argument("--outdir", default=CKPT_DIR)
    ap.add_argument("--vocab-size", type=int, default=50000)
    ap.add_argument("--context", type=int, default=3, help="上下文词数 (n-1)")
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--num-hidden-layers", type=int, default=1,
                    help="MLP 隐藏层层数")
    ap.add_argument("--dropout", type=float, default=0.3,
                    help="dropout 概率")
    ap.add_argument("--weight-tie", default=True, action="store_true",
                    help="绑定输入/输出权重（默认启用）")
    ap.add_argument("--no-weight-tie", default=True, action="store_false",
                    dest="weight_tie", help="禁用输入/输出权重绑定")
    ap.add_argument("--label-smoothing", type=float, default=0.1,
                    help="标签平滑系数")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01,
                    help="AdamW 权重衰减 (L2 解耦)")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--freq-weight-alpha", type=float, default=0.0,
                    help="对 CrossEntropyLoss 加类别权重 1/freq^alpha (0=不加, 默认不加以优化 PPL)")
    ap.add_argument("--patience", type=int, default=4,
                    help="val loss 不改善的 early stopping 耐心 epoch 数（0=不早停）")
    ap.add_argument("--smoke", action="store_true", help="快速自检(子集+1epoch)")
    ap.add_argument("--resume", type=str, default=None,
                    help="从指定 checkpoint 恢复训练（恢复后请调大 --epochs）")
    ap.add_argument("--log-dir", type=str, default=None,
                    help="TensorBoard 日志目录；冷启动不指定则自动新建 run_*，恢复训练时必须指定或 checkpoint 中保存 log_dir")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  threads={torch.get_num_threads()}", flush=True)

    # ---------- resume 状态 ----------
    ckpt = None
    start_epoch, gstep = 1, 0
    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"resume checkpoint not found: {args.resume}")
        print(f"从 checkpoint 恢复: {args.resume}", flush=True)
        ckpt = torch.load(args.resume, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        gstep = ckpt["gstep"]
        if start_epoch > args.epochs:
            print(f"警告：checkpoint 已训练到 epoch {ckpt['epoch']}，当前 --epochs {args.epochs} 不会继续训练，请调大 --epochs", flush=True)

    # ---------- 数据 ----------
    t0 = time.time()
    sents = tokenize_corpus(args.corpus, args.userdict, PROC + r"\tok_cache.pkl")
    if args.smoke:
        sents = sents[:40000]
        args.epochs = 1
        args.vocab_size = 8000
    print(f"分词句数 {len(sents):,}  ({time.time()-t0:.1f}s)", flush=True)

    vocab = Vocab(max_size=args.vocab_size, min_freq=2).build(sents)
    print(f"词表 {len(vocab):,}  语料覆盖率 {vocab.coverage*100:.1f}%", flush=True)
    if ckpt and len(vocab) != ckpt["config"]["vocab_size"]:
        raise ValueError(f"checkpoint 词表大小 {ckpt['config']['vocab_size']} 与当前词表 {len(vocab)} 不匹配，无法恢复训练")

    encoded = [vocab.encode(s) for s in sents]
    # 句子级切分 train/val, 避免同句泄漏
    import random
    random.seed(42)
    idx = list(range(len(encoded)))
    random.shuffle(idx)
    n_val = max(1, int(len(idx) * args.val_frac))
    val_idx, train_idx = set(idx[:n_val]), idx[n_val:]
    train_enc = [encoded[i] for i in train_idx]
    val_enc = [encoded[i] for i in sorted(val_idx)]

    t0 = time.time()
    Xtr, ytr = build_samples(train_enc, args.context)
    Xva, yva = build_samples(val_enc, args.context)
    print(f"样本 train={len(Xtr):,}  val={len(Xva):,}  ({time.time()-t0:.1f}s)", flush=True)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=1024,
                            shuffle=False, num_workers=0)

    # ---------- 模型 ----------
    model_config = {"vocab_size": len(vocab), "context": args.context,
                    "embed": args.embed, "hidden": args.hidden,
                    "dropout": args.dropout, "num_hidden_layers": args.num_hidden_layers,
                    "weight_tie": args.weight_tie}
    if ckpt:
        # 保留 checkpoint 的架构参数，新组件（pos_embed/norm/project）会重新学习
        resume_config = dict(model_config)
        for k in ("vocab_size", "context", "embed", "hidden", "num_hidden_layers", "weight_tie"):
            if k in ckpt["config"]:
                resume_config[k] = ckpt["config"][k]
        # dropout 作为正则化超参，允许在恢复时由命令行覆盖
        resume_config["dropout"] = args.dropout
        model = MooNgram(**resume_config).to(device)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        if missing or unexpected:
            print(f"checkpoint 加载差异: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        model_config = resume_config
    else:
        model = MooNgram(**model_config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数 {n_params:,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-6)
    if ckpt:
        opt.load_state_dict(ckpt["optimizer"])
        # 使用新训练参数，避免 checkpoint 旧 lr/weight_decay 覆盖
        for g in opt.param_groups:
            g["lr"] = args.lr
            g["weight_decay"] = args.weight_decay
        try:
            sched.load_state_dict(ckpt["scheduler"])
        except Exception as e:
            print(f"scheduler 状态不兼容，新建 ReduceLROnPlateau: {e}", flush=True)
        print(f"恢复后起始 epoch={start_epoch}  lr={opt.param_groups[0]['lr']:.8f}", flush=True)

    # ---------- 类别权重：削弱资源包高频词的影响（按 1/freq^alpha 反加权并归一化） ----------
    total_tokens = sum(vocab.freq.values())
    raw_weights = torch.ones(len(vocab), dtype=torch.float)
    raw_weights[0] = 0.0  # PAD 不贡献 loss
    unk_freq = max(total_tokens - sum(c for w, c in vocab.freq.items() if w in vocab.stoi), 1)
    for i in range(1, len(vocab)):
        w = vocab.itos[i]
        freq = vocab.freq.get(w, unk_freq if w == UNK else 1)
        raw_weights[i] = 1.0 / (max(freq, 1) ** args.freq_weight_alpha)
    # 让训练样本上的平均权重为 1，保持 loss 量级不变
    weighted_sum = 0.0
    for w, c in vocab.freq.items():
        idx = vocab.stoi[w] if w in vocab.stoi else vocab.stoi[UNK]
        weighted_sum += c * raw_weights[idx].item()
    avg_weight = weighted_sum / max(total_tokens, 1)
    class_weights = (raw_weights / max(avg_weight, 1e-12)).to(device)

    # ---------- TensorBoard ----------
    if ckpt:
        log_dir = args.log_dir or ckpt.get("log_dir")
        if log_dir and not os.path.exists(log_dir):
            log_dir = None
        if not log_dir:
            log_dir = os.path.join(LOG_BASE, "run_" + time.strftime("%Y%m%d_%H%M%S"))
    else:
        log_dir = args.log_dir or os.path.join(LOG_BASE, "run_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    print(f"tensorboard log_dir: {log_dir}", flush=True)
    writer = SummaryWriter(log_dir=log_dir)
    writer.add_text("config", json.dumps(vars(args), ensure_ascii=False, indent=2))

    metrics = {"config": vars(args), "vocab_size": len(vocab),
               "coverage": vocab.coverage, "n_params": n_params, "epochs": []}
    metrics_path = os.path.join(args.outdir, "metrics.json")
    if ckpt and os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            prev_metrics = json.load(f)
        metrics["epochs"] = prev_metrics.get("epochs", [])
        print(f"加载历史 metrics: {len(metrics['epochs'])} 个 epoch", flush=True)
    vocab.save(os.path.join(args.outdir, "vocab.json"))

    # 最佳模型跟踪（恢复时从 best_model.pt 加载）
    best_model_path = os.path.join(args.outdir, "best_model.pt")
    if os.path.exists(best_model_path):
        best_ckpt = torch.load(best_model_path, map_location="cpu")
        best_model_state = best_ckpt["state_dict"]
        # best_model.pt 若旧版本缺少 best_* 元数据，从 metrics 中补齐
        best_loss = best_ckpt.get("best_val_loss", metrics.get("best_val_loss", float("inf")))
        best_ppl = best_ckpt.get("best_val_ppl", metrics.get("best_val_ppl", float("inf")))
        best_epoch = best_ckpt.get("best_epoch", metrics.get("best_epoch", 0))
        print(f"加载历史最佳模型: epoch={best_epoch} val_loss={best_loss:.4f} ppl={best_ppl:.1f}", flush=True)
    else:
        best_loss = float("inf")
        best_ppl = float("inf")
        best_epoch = 0
        best_model_state = None
    patience_counter = 0

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        ep_loss, ep_n, ep_tok, t_start = 0.0, 0, 0, time.time()
        run_loss, run_n = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {ep}/{args.epochs}")
        for bi, (x, y) in enumerate(pbar, 1):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_unw = nn.functional.cross_entropy(
                logits, y, reduction="none", label_smoothing=args.label_smoothing)
            loss = (loss_unw * class_weights[y]).mean()
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item()
            opt.step()

            bs = y.numel()
            loss_val = loss_unw.mean().item()
            ep_loss += loss_val * bs; ep_n += bs; ep_tok += bs
            run_loss += loss_val * bs; run_n += bs; gstep += 1
            pbar.set_postfix({"loss": f"{loss_val:.4f}", "gn": f"{gn:.4f}"})
            if gstep % 1000 == 0:
                ckpt_path = os.path.join(args.outdir, f"checkpoint_{gstep}.pt")
                save_checkpoint(ckpt_path, model, opt, sched, gstep, ep, model_config, log_dir)
                pbar.write(f"  saved checkpoint {ckpt_path}")
            if bi % args.log_every == 0:
                dt = time.time() - t_start
                writer.add_scalar("train/step_loss", run_loss / run_n, gstep)
                writer.add_scalar("train/tokens_per_sec", ep_tok / dt, gstep)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], gstep)
                writer.add_scalar("train/grad_norm", gn, gstep)
                run_loss, run_n = 0.0, 0

        tr_loss = ep_loss / ep_n
        va = evaluate(model, val_loader, device)
        ep_time = time.time() - t_start

        sched.step(va["loss"])
        if va["loss"] < best_loss:
            best_loss = va["loss"]
            best_ppl = va["ppl"]
            best_epoch = ep
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
            torch.save({"state_dict": best_model_state, "config": model_config,
                        "best_val_loss": best_loss, "best_val_ppl": best_ppl,
                        "best_epoch": best_epoch},
                       os.path.join(args.outdir, "best_model.pt"))
        else:
            patience_counter += 1
            if args.patience > 0 and patience_counter >= args.patience:
                print(f"早停：val loss 连续 {args.patience} 个 epoch 未改善 (best epoch={best_epoch}, ppl={best_ppl:.1f})", flush=True)
                break

        writer.add_scalar("epoch/train_loss", tr_loss, ep)
        writer.add_scalar("epoch/train_ppl", math.exp(min(tr_loss, 20)), ep)
        writer.add_scalar("epoch/val_loss", va["loss"], ep)
        writer.add_scalar("epoch/val_ppl", va["ppl"], ep)
        writer.add_scalar("epoch/val_top1", va["top1"], ep)
        writer.add_scalar("epoch/val_top5", va["top5"], ep)
        writer.add_scalar("epoch/time_sec", ep_time, ep)

        rec = {"epoch": ep, "train_loss": round(tr_loss, 4),
               "train_ppl": round(math.exp(min(tr_loss, 20)), 2),
               **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in va.items()},
               "time_sec": round(ep_time, 1)}
        metrics["epochs"].append(rec)
        print(f"[epoch {ep}] train_loss={tr_loss:.4f} ppl={rec['train_ppl']} | "
              f"val_loss={va['loss']:.4f} ppl={va['ppl']:.1f} "
              f"top1={va['top1']*100:.1f}% top5={va['top5']*100:.1f}% | {ep_time:.0f}s", flush=True)

    writer.close()

    # ---------- 保存 ----------
    if best_model_state is not None:
        metrics["best_val_loss"] = best_loss
        metrics["best_val_ppl"] = best_ppl
        metrics["best_epoch"] = best_epoch
        torch.save({"state_dict": best_model_state, "config": model_config,
                    "best_val_loss": best_loss, "best_val_ppl": best_ppl,
                    "best_epoch": best_epoch},
                   os.path.join(args.outdir, "model.pt"))
    else:
        torch.save({"state_dict": model.state_dict(), "config": model_config},
                   os.path.join(args.outdir, "model.pt"))
    vocab.save(os.path.join(args.outdir, "vocab.json"))
    with open(os.path.join(args.outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 -> {args.outdir}  (model.pt / vocab.json / metrics.json)", flush=True)
    print(f"查看训练曲线: pixi run tensorboard --logdir {LOG_BASE}", flush=True)


if __name__ == "__main__":
    main()
