"""MooNgram: 前馈 N-gram 语言模型 (PyTorch).

Bengio 式定长上下文前馈语言模型: 用前 (n-1) 个词预测下一个词.
服务于拼音检索的候选排序、拼音联想(下一词)与多音字消歧.
"""
import json, math
from collections import Counter

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, UNK, BOS = "<pad>", "<unk>", "<bos>"


class Vocab:
    """词表: top-K 高频词 + 特殊符号, 低频词归为 <unk>."""

    def __init__(self, max_size=50000, min_freq=2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.itos = [PAD, UNK, BOS]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.freq = Counter()
        self.coverage = 0.0  # 训练语料中被词表覆盖的 token 比例

    def build(self, tokenized_sentences):
        self.freq = Counter()
        total = 0
        for toks in tokenized_sentences:
            self.freq.update(toks)
            total += len(toks)
        kept = [w for w, c in self.freq.most_common()
                if c >= self.min_freq and w not in self.stoi]
        kept = kept[: max(0, self.max_size - len(self.itos))]
        for w in kept:
            self.stoi[w] = len(self.itos)
            self.itos.append(w)
        covered = sum(c for w, c in self.freq.items() if w in self.stoi)
        self.coverage = covered / total if total else 0.0
        return self

    def encode(self, tokens):
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokens]

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        json.dump({"itos": self.itos, "coverage": self.coverage,
                   "max_size": self.max_size, "min_freq": self.min_freq},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        d = json.load(open(path, encoding="utf-8"))
        v = cls(d["max_size"], d["min_freq"])
        v.itos = d["itos"]
        v.stoi = {w: i for i, w in enumerate(v.itos)}
        v.coverage = d.get("coverage", 0.0)
        return v


class MooNgram(nn.Module):
    """前馈 N-gram LM: embed(context) + pos -> mlp -> project -> tied output."""

    def __init__(self, vocab_size, context, embed=128, hidden=512,
                 dropout=0.3, num_hidden_layers=1, weight_tie=True):
        super().__init__()
        self.context = context
        self.embed = nn.Embedding(vocab_size, embed, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.zeros(1, context, embed))
        self.dropout = nn.Dropout(dropout)

        in_dim = context * embed
        layers = []
        for i in range(num_hidden_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.Dropout(dropout))
            layers.append(nn.Tanh())
        self.mlp = nn.Sequential(*layers)

        self.project = nn.Linear(hidden, embed)
        self.weight_tie = weight_tie
        if not weight_tie:
            self.out = nn.Linear(embed, vocab_size)

    def forward(self, x):                      # x: (B, context) 词索引
        e = self.embed(x) + self.pos_embed     # 广播位置编码
        e = self.dropout(e)
        e = e.reshape(e.size(0), -1)
        h = self.mlp(e)
        z = self.project(h)
        if self.weight_tie:
            return F.linear(z, self.embed.weight)
        return self.out(z)


def build_samples(encoded_sentences, context):
    """由编码后的句子构造 (上下文, 目标) 样本. 返回 X:(M,context) y:(M,) int64.

    每句左侧补 context 个 <bos>, 用 sliding_window_view 向量化取滑窗.
    """
    bos = 2  # <bos> 索引
    Xs, ys = [], []
    for ids in encoded_sentences:
        if not ids:
            continue
        padded = np.concatenate([np.full(context, bos, dtype=np.int64),
                                 np.asarray(ids, dtype=np.int64)])
        w = sliding_window_view(padded, context + 1)   # (len(ids), context+1)
        Xs.append(w[:, :-1])
        ys.append(w[:, -1])
    X = np.ascontiguousarray(np.concatenate(Xs, axis=0))
    y = np.ascontiguousarray(np.concatenate(ys, axis=0))
    return torch.from_numpy(X), torch.from_numpy(y)
