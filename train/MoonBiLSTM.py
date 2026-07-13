"""MoonBiLSTM: 给定中文文本，逐字预测带声调拼音.

模型：Embedding + 双向 LSTM 序列标注器。
标签：每个字符对应一个拼音 token（如 'zhong1', 'de5', 'nü3'），
      非中文字符使用 '<non>' 占位。
"""
import json
import re
import unicodedata
from collections import Counter

import jieba
import numpy as np
import torch
import torch.nn as nn
from pypinyin import pinyin, Style
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, UNK, NON = "<pad>", "<unk>", "<non>"

# CJK 常用汉字范围
CJK_RANGES = [
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0x3400, 0x4DBF),   # CJK Unified Ideographs Extension A
]


def is_chinese_char(ch: str) -> bool:
    """判断一个字符是否是汉字（用于拼音预测任务）."""
    if len(ch) != 1:
        return False
    c = ord(ch)
    for lo, hi in CJK_RANGES:
        if lo <= c <= hi:
            return True
    return False


def normalize_pinyin(py: str) -> str:
    """保留 pypinyin 带声调结果，如果空则返回 NON."""
    return py.strip() if py else NON


def pinyin_sequence(text: str) -> list[str]:
    """将一行中文文本转换为逐字拼音序列.

    对 `jieba` 分词后的中文词组调用 pypinyin，利用词组上下文消歧多音字。
    非汉字字符均标记为 `<non>`。
    """
    text = str(text).strip()
    if not text:
        return []

    result = []
    for word in jieba.lcut(text):
        # 全为中文词 => 用 pypinyin 按词组消歧
        if word and all(is_chinese_char(c) for c in word):
            pys = pinyin(
                word,
                style=Style.TONE3,
                heteronym=False,
                v_to_u=True,
                neutral_tone_with_five=True,
            )
            if len(pys) == len(word):
                for p in pys:
                    result.append(normalize_pinyin(p[0]))
                continue
            # 长度对不齐时降级为逐字

        # 非中文词或混有非中文：逐字处理
        for c in word:
            if is_chinese_char(c):
                pys = pinyin(
                    c,
                    style=Style.TONE3,
                    heteronym=False,
                    v_to_u=True,
                    neutral_tone_with_five=True,
                )
                if pys and pys[0] and pys[0][0]:
                    result.append(normalize_pinyin(pys[0][0]))
                else:
                    result.append(NON)
            else:
                result.append(NON)
    return result


class Vocab:
    """可指定特殊符号的 Vocab（用于 char 和 pinyin）."""

    def __init__(self, specials=None):
        self.specials = list(specials) if specials else [PAD, UNK]
        self.itos = list(self.specials)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.freq = Counter()

    def build(self, token_sequences: list[list[str]]) -> "Vocab":
        self.freq = Counter()
        for toks in token_sequences:
            self.freq.update(toks)
        for w, _ in self.freq.most_common():
            if w not in self.stoi:
                self.stoi[w] = len(self.itos)
                self.itos.append(w)
        return self

    def encode(self, tokens: list[str]) -> list[int]:
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokens]

    def decode(self, ids: list[int] | np.ndarray) -> list[str]:
        return [self.itos[i] for i in ids]

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: str):
        json.dump({"itos": self.itos, "specials": self.specials}, open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        d = json.load(open(path, encoding="utf-8"))
        v = cls(d.get("specials", [PAD, UNK]))
        v.itos = d["itos"]
        v.stoi = {w: i for i, w in enumerate(v.itos)}
        return v


class MoonBiLSTM(nn.Module):
    """双向 LSTM 字符到拼音序列标注模型."""

    def __init__(self, char_vocab_size, pinyin_vocab_size, embed_dim=128,
                 hidden_dim=256, num_layers=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embed = nn.Embedding(char_vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            # dropout=0.0 在部分 CUDA 环境下退出时会触发 cudnn 崩溃，手动在输出后加 dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, pinyin_vocab_size)

    def forward(self, x, lengths):
        # x: (batch, seq_len)  int64
        embedded = self.dropout(self.embed(x))  # (batch, seq_len, embed_dim)
        packed = pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        # out: (batch, seq_len, hidden_dim * 2)
        return self.fc(self.dropout(out))  # (batch, seq_len, pinyin_vocab_size)


def collate_fn(batch: list[tuple[list[int], list[int]]]):
    """对 (char_ids, pinyin_ids) 列表做 padding 并返回 lengths."""
    x, y = zip(*batch)
    x = [torch.tensor(t, dtype=torch.long) for t in x]
    y = [torch.tensor(t, dtype=torch.long) for t in y]
    x_pad = torch.nn.utils.rnn.pad_sequence(x, batch_first=True, padding_value=0)
    y_pad = torch.nn.utils.rnn.pad_sequence(y, batch_first=True, padding_value=0)
    lengths = torch.tensor([len(t) for t in x], dtype=torch.long)
    return x_pad, y_pad, lengths
