"""MoonPinyin 拼音输入 UI Demo (ttkbootstrap).

用法:
  pixi run python train/demo_ui.py

效果：上方输入拼音，下方 Treeview 实时显示候选词及条件概率。
"""
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE)

from pypinyin import lazy_pinyin, Style
from ttkbootstrap import (
    Button,
    Entry,
    Frame,
    Label,
    Notebook,
    Scrollbar,
    StringVar,
    Text,
    Treeview,
    Window,
)

from train.MoonBiLSTM import MoonBiLSTM, Vocab as C2PVocab, PAD as C2P_PAD, UNK as C2P_UNK, NON as C2P_NON
from train.MooNgram import PAD, UNK, BOS, Vocab, MooNgram

# 优先使用 release 版本 models/MooNgram，其次保留对 ckpts/MooNgram 的兼容
RELEASE_DIR = os.path.join(WORKSPACE, "models", "MooNgram")
RELEASE_MODEL_PATH = os.path.join(RELEASE_DIR, "MooNgram.pt")
RELEASE_VOCAB_PATH = os.path.join(RELEASE_DIR, "vocab.json")

CKPT_DIR = os.path.join(WORKSPACE, "ckpts", "MooNgram")
CKPT_MODEL_PATH = os.path.join(CKPT_DIR, "model.pt")
CKPT_VOCAB_PATH = os.path.join(CKPT_DIR, "vocab.json")


def _resolve_model_paths():
    """优先加载 release 版本，不存在则回退到训练 ckpt 目录."""
    if os.path.exists(RELEASE_MODEL_PATH) and os.path.exists(RELEASE_VOCAB_PATH):
        return RELEASE_DIR, RELEASE_MODEL_PATH, RELEASE_VOCAB_PATH
    if os.path.exists(CKPT_MODEL_PATH) and os.path.exists(CKPT_VOCAB_PATH):
        return CKPT_DIR, CKPT_MODEL_PATH, CKPT_VOCAB_PATH
    # 最旧根目录兼容
    fallback = os.path.join(WORKSPACE, "ckpts")
    if os.path.exists(os.path.join(fallback, "model.pt")):
        return fallback, os.path.join(fallback, "model.pt"), os.path.join(fallback, "vocab.json")
    return CKPT_DIR, CKPT_MODEL_PATH, CKPT_VOCAB_PATH


def main():
    print("正在加载模型、词表和拼音索引，请稍候...")
    app = PinyinInputDemo()
    print("加载完成，启动 UI...")
    app.run()


class PinyinInputDemo:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载词表和模型
        _, model_path, vocab_path = _resolve_model_paths()
        self.vocab = Vocab.load(vocab_path)
        self.pad_id = self.vocab.stoi[PAD]
        self.unk_id = self.vocab.stoi[UNK]
        self.bos_id = self.vocab.stoi[BOS]
        self.special_ids = {self.pad_id, self.unk_id, self.bos_id}

        ckpt = torch.load(model_path, map_location="cpu")
        cfg = ckpt["config"]
        self.model = MooNgram(
            cfg["vocab_size"], cfg["context"], cfg["embed"], cfg["hidden"],
            dropout=cfg.get("dropout", 0.3),
            num_hidden_layers=cfg.get("num_hidden_layers", 1),
            weight_tie=cfg.get("weight_tie", True),
        ).to(self.device)
        try:
            self.model.load_state_dict(ckpt["state_dict"])
        except RuntimeError:
            # release 模型是旧架构，尝试训练目录的 checkpoint
            if model_path == RELEASE_MODEL_PATH:
                print(f"release 模型 {RELEASE_MODEL_PATH} 与当前架构不兼容，尝试 {CKPT_MODEL_PATH}")
                self.vocab = Vocab.load(CKPT_VOCAB_PATH)
                self.pad_id = self.vocab.stoi[PAD]
                self.unk_id = self.vocab.stoi[UNK]
                self.bos_id = self.vocab.stoi[BOS]
                self.special_ids = {self.pad_id, self.unk_id, self.bos_id}
                ckpt = torch.load(CKPT_MODEL_PATH, map_location="cpu")
                cfg = ckpt["config"]
                self.model = MooNgram(
                    cfg["vocab_size"], cfg["context"], cfg["embed"], cfg["hidden"],
                    dropout=cfg.get("dropout", 0.3),
                    num_hidden_layers=cfg.get("num_hidden_layers", 1),
                    weight_tie=cfg.get("weight_tie", True),
                ).to(self.device)
                self.model.load_state_dict(ckpt["state_dict"])
            else:
                raise
        self.model.eval()
        self.context_len = cfg["context"]

        # 预计算拼音前缀到候选词 id 的映射，避免每次按键全量扫描
        t0 = time.time()
        self.pinyin_prefix_map = {}
        for i, w in enumerate(self.vocab.itos):
            if i in self.special_ids:
                continue
            py = "".join(lazy_pinyin(w, style=Style.NORMAL)).lower()
            for j in range(1, len(py) + 1):
                self.pinyin_prefix_map.setdefault(py[:j], []).append(i)
        print(f"拼音索引构建完成：{len(self.vocab)} 词，{len(self.pinyin_prefix_map)} 前缀，{time.time()-t0:.1f}s")

        # 上下文状态
        self.context_words = []
        self.context_ids = None
        self.probs = None

        # UI
        self.root = Window(themename="flatly")
        self.root.title("MoonPinyin 拼音输入 Demo")
        self.root.geometry("640x680")
        self.root.minsize(400, 400)
        self._load_MoonBiLSTM()
        self._build_ui()

    def _load_MoonBiLSTM(self):
        self.c2p_ready = False
        c2p_dir = os.path.join(WORKSPACE, "ckpts", "MoonBiLSTM")
        model_path = os.path.join(c2p_dir, "model.pt")
        char_vocab_path = os.path.join(c2p_dir, "char_vocab.json")
        pinyin_vocab_path = os.path.join(c2p_dir, "pinyin_vocab.json")
        if not all(os.path.exists(p) for p in (model_path, char_vocab_path, pinyin_vocab_path)):
            print("MoonBiLSTM 模型未找到，汉字转拼音 tab 将不可用")
            return
        try:
            self.char_vocab = C2PVocab.load(char_vocab_path)
            self.pinyin_vocab = C2PVocab.load(pinyin_vocab_path)
            ckpt = torch.load(model_path, map_location=self.device)
            cfg = ckpt["config"]
            self.c2p_model = MoonBiLSTM(
                cfg["char_vocab_size"],
                cfg["pinyin_vocab_size"],
                cfg["embed_dim"],
                cfg["hidden_dim"],
                cfg["num_layers"],
                cfg["dropout"],
            ).to(self.device)
            self.c2p_model.load_state_dict(ckpt["state_dict"])
            self.c2p_model.eval()
            self.c2p_ready = True
            print("MoonBiLSTM 模型加载完成")
        except Exception as e:
            print(f"MoonBiLSTM 加载失败: {e}")

    def _build_ui(self):
        self.notebook = Notebook(self.root, bootstyle="primary")
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        pinyin_tab = Frame(self.notebook, padding=15)
        self.notebook.add(pinyin_tab, text="拼音输入")
        self._build_pinyin_tab(pinyin_tab)

        c2p_tab = Frame(self.notebook, padding=15)
        self.notebook.add(c2p_tab, text="汉字转拼音")
        self._build_MoonBiLSTM_tab(c2p_tab)

    def _build_pinyin_tab(self, frame):
        Label(frame, text="输入拼音（小写、无音调）:", font=("Microsoft YaHei", 11)).pack(
            anchor="w", pady=(0, 5)
        )

        self.query_var = StringVar()
        self.query_var.trace_add("write", self._on_query_change)
        self.entry = Entry(frame, textvariable=self.query_var, font=("Microsoft YaHei", 14))
        self.entry.pack(fill="x", pady=(0, 10))

        self.context_label = Label(
            frame, text="当前上下文：", font=("Microsoft YaHei", 10), foreground="#666"
        )
        self.context_label.pack(anchor="w", pady=(0, 5))

        btn_frame = Frame(frame)
        btn_frame.pack(fill="x", pady=(0, 10))
        Button(btn_frame, text="清除上下文", command=self._clear_context).pack(side="left")
        Button(btn_frame, text="清空输入", command=self._clear_input).pack(side="left", padx=(10, 0))

        Label(frame, text="候选词（双击选择）:", font=("Microsoft YaHei", 11)).pack(
            anchor="w", pady=(0, 5)
        )

        self.tree = Treeview(
            frame,
            columns=("candidate", "prob", "raw"),
            show="headings",
            height=18,
            bootstyle="primary",
        )
        self.tree.heading("candidate", text="候选词")
        self.tree.heading("prob", text="概率")
        self.tree.heading("raw", text="原始分")
        self.tree.column("candidate", width=220, anchor="w")
        self.tree.column("prob", width=90, anchor="e")
        self.tree.column("raw", width=90, anchor="e")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", self._on_select)
        self.tree.bind("<Return>", self._on_select)

        self.status_label = Label(
            frame, text="", font=("Microsoft YaHei", 9), foreground="#666"
        )
        self.status_label.pack(anchor="w", pady=(10, 0))

        self._update_context_label()
        self._update_candidates()

    def _build_MoonBiLSTM_tab(self, frame):
        Label(frame, text="输入中文文本：", font=("Microsoft YaHei", 11)).pack(
            anchor="w", pady=(0, 5)
        )

        input_frame = Frame(frame)
        input_frame.pack(fill="x", pady=(0, 10))
        self.c2p_input = Text(
            input_frame, height=5, wrap="word", font=("Microsoft YaHei", 11)
        )
        self.c2p_input.pack(side="left", fill="both", expand=True)
        input_scroll = Scrollbar(
            input_frame, orient="vertical", command=self.c2p_input.yview
        )
        input_scroll.pack(side="right", fill="y")
        self.c2p_input.configure(yscrollcommand=input_scroll.set)

        convert_frame = Frame(frame)
        convert_frame.pack(fill="x", pady=(0, 10))
        self.c2p_convert_btn = Button(
            convert_frame, text="转拼音", command=self._on_MoonBiLSTM_convert
        )
        self.c2p_convert_btn.pack(side="left")

        Label(frame, text="逐字拼音结果：", font=("Microsoft YaHei", 11)).pack(
            anchor="w", pady=(0, 5)
        )

        output_frame = Frame(frame)
        output_frame.pack(fill="both", expand=True)
        self.c2p_output = Text(
            output_frame,
            height=8,
            wrap="word",
            font=("Microsoft YaHei", 11),
            state="disabled",
        )
        self.c2p_output.pack(side="left", fill="both", expand=True)
        output_scroll = Scrollbar(
            output_frame, orient="vertical", command=self.c2p_output.yview
        )
        output_scroll.pack(side="right", fill="y")
        self.c2p_output.configure(yscrollcommand=output_scroll.set)

        self.c2p_status_label = Label(
            frame, text="", font=("Microsoft YaHei", 9), foreground="#666"
        )
        self.c2p_status_label.pack(anchor="w", pady=(10, 0))

        if not self.c2p_ready:
            self.c2p_input.configure(state="disabled")
            self.c2p_convert_btn.configure(state="disabled")
            self.c2p_status_label.configure(
                text="MoonBiLSTM 模型未找到，请运行 `pixi run python train/train_MoonBiLSTM.py` 训练后重新启动"
            )

    def _on_MoonBiLSTM_convert(self):
        if not self.c2p_ready:
            return
        text = self.c2p_input.get("1.0", "end-1c").strip()
        if not text:
            return
        results = self._predict_MoonBiLSTM(text)
        lines = []
        for ch, py in results:
            display_py = py
            if py == C2P_PAD:
                continue
            if py == C2P_NON:
                display_py = "—"
            elif py == C2P_UNK:
                display_py = "Unk"
            lines.append(f"{ch}    {display_py}")
        self._set_c2p_output("\n".join(lines))
        self.c2p_status_label.configure(text=f"共转换 {len(results)} 个字符")

    @torch.no_grad()
    def _predict_MoonBiLSTM(self, text):
        chars = list(text)
        if not chars:
            return []
        unk_id = self.char_vocab.stoi[C2P_UNK]
        ids = [self.char_vocab.stoi.get(ch, unk_id) for ch in chars]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        lengths = torch.tensor([len(ids)], dtype=torch.long, device="cpu")
        logits = self.c2p_model(x, lengths)
        preds = logits.argmax(dim=-1).squeeze(0).tolist()
        pinyin_tokens = self.pinyin_vocab.decode(preds[: len(chars)])
        # OOV 字符直接返回 <unk>，而不是模型可能输出的 <non> 或任意拼音
        results = []
        for ch, py in zip(chars, pinyin_tokens):
            if ch not in self.char_vocab.stoi:
                py = C2P_UNK
            results.append((ch, py))
        return results

    def _set_c2p_output(self, text):
        self.c2p_output.configure(state="normal")
        self.c2p_output.delete("1.0", "end")
        self.c2p_output.insert("1.0", text)
        self.c2p_output.configure(state="disabled")

    # ---------- 业务逻辑 ----------

    def _current_context_ids(self):
        ids = [self.vocab.stoi.get(w, self.unk_id) for w in self.context_words]
        if len(ids) < self.context_len:
            pad = [self.bos_id] * (self.context_len - len(ids))
            return pad + ids[-self.context_len:]
        return ids[-self.context_len:]

    def _compute_probs(self):
        context_ids = self._current_context_ids()
        if context_ids == self.context_ids:
            return
        x = torch.tensor([context_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(x).squeeze(0)
        self.probs = F.softmax(logits, dim=0).detach().cpu().numpy()
        self.context_ids = context_ids

    def _update_candidates(self, *_):
        self._compute_probs()

        query = re.sub(r"[^a-zA-Z]", "", self.query_var.get().lower())
        if not query:
            self._clear_tree()
            self.status_label.configure(text="请输入拼音")
            return

        matches = self.pinyin_prefix_map.get(query, [])

        if not matches:
            self._clear_tree()
            self.status_label.configure(text=f"拼音 '{query}' 无匹配候选词")
            return

        total = sum(self.probs[i] for i in matches)
        top_k = 20
        ranked = sorted(matches, key=lambda i: self.probs[i], reverse=True)[:top_k]
        cumulative = sum(self.probs[i] for i in ranked)

        self._clear_tree()
        for i in ranked:
            word = self.vocab.itos[i]
            cond = self.probs[i] / total if total > 0 else 0.0
            self.tree.insert(
                "",
                "end",
                values=(
                    word,
                    f"{cond * 100:.2f}%",
                    f"{self.probs[i] * 100:.4f}%",
                ),
            )

        self.status_label.configure(
            text=f"拼音 '{query}' 共匹配 {len(matches)} 个词，显示前 {len(ranked)} 个"
            f"（累计占拼音匹配总概率 {cumulative/total*100:.1f}%）"
        )

    def _clear_tree(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

    def _on_query_change(self, *_):
        self._update_candidates()

    def _on_select(self, event=None):
        selected = self.tree.focus()
        if not selected:
            return
        values = self.tree.item(selected, "values")
        if not values:
            return
        word = values[0]
        self.context_words.append(word)
        self.context_ids = None  # 强制重新计算概率
        self._update_context_label()
        self.query_var.set("")
        self.entry.focus()

    def _update_context_label(self):
        text = " ".join(self.context_words) if self.context_words else "[无]"
        self.context_label.configure(text=f"当前上下文：{text}")

    def _clear_context(self):
        self.context_words = []
        self.context_ids = None
        self._update_context_label()
        self._update_candidates()

    def _clear_input(self):
        self.query_var.set("")
        self.entry.focus()

    def run(self):
        self.entry.focus()
        self.root.mainloop()


if __name__ == "__main__":
    main()
