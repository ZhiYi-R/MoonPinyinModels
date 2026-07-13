# MoonPinyin

MoonPinyin 是一套为 **Minecraft 拼音输入模组** 定制的轻量级中文语言模型系统，负责完成两个核心任务：

- **多音字消歧**：给定汉字序列，精确预测每个字的带声调拼音（MoonBiLSTM）
- **候选词排序 / 联想补全**：根据上文词序列预测下一个词，提升输入流畅度（MooNgram）

两个模型均针对 **Minecraft 中文本地化语料**（物品名、描述、对话文本等）专项训练，在游戏内词汇上表现远优于通用拼音库。

---

## 目录

- [项目背景](#项目背景)
- [模型：MoonBiLSTM](#模型moonbilstm)
- [模型：MooNgram](#模型moongram)
- [量化与部署](#量化与部署)
- [CPU 推理性能（MoonBiLSTM）](#cpu-推理性能moonbilstm)
- [快速开始](#快速开始)
- [目录结构](#目录结构)

---

## 项目背景

Minecraft 拼音输入模组需要在客户端本地完成拼音转换与词语联想，对模型提出了三个强约束：

| 约束 | 要求 |
|------|------|
| **延迟** | 单次按键响应 < 5 ms（CPU，单核） |
| **内存** | 运行时占用 ≤ 2 GiB |
| **词汇覆盖** | 需覆盖 MC 专有名词、物品名、模组术语 |

MoonPinyin 通过以下设计满足上述约束：定制小型模型结构 + Minecraft 语料专项训练 + ONNX INT8 量化部署。

---

## 模型：MoonBiLSTM

### 任务

序列标注（Sequence Labeling）：将汉字序列 `[字₁, 字₂, …, 字ₙ]` 映射为带声调拼音序列 `[pīn₁, pīn₂, …, pīnₙ]`，处理多音字消歧（如"重"→`zhòng4` / `chóng2`）。

### 结构

![MoonBiLSTM 结构](assets/moonbilstm_arch.png)

| 超参数 | 值 |
|--------|---|
| 字符词表大小 | 5,072 |
| 拼音词表大小 | 1,208（含声调，如 `zhong4`、`de5`） |
| Embedding 维度 | 128 |
| LSTM hidden 维度 | 256（双向 → 512） |
| LSTM 层数 | 2 |
| Dropout | 0.3 |
| **参数量** | **3,636,408（≈ 3.6 M）** |

### 训练

| 配置项 | 值 |
|--------|---|
| 语料 | Minecraft 中文本地化 + 游戏内文本 |
| 优化器 | Adam，lr=1e-3 |
| Batch size | 128 |
| Epochs | 10 |
| Scheduler | StepLR |
| 梯度裁剪 | max_norm=5.0 |
| 验证集比例 | 2% |

### 训练曲线

![MoonBiLSTM Training](assets/bilstm_training.png)

| Epoch | Train Loss | Val Loss | Val Accuracy |
|-------|-----------|----------|-------------|
| 1     | 0.1820    | 0.0067   | 99.88% |
| 3     | 0.0050    | 0.0033   | 99.95% |
| 5     | 0.0023    | 0.0030   | 99.96% |
| 10    | 0.0010    | 0.0029   | **99.97%** |

模型在第 2 个 epoch 后已收敛到 99.9%+ token 准确率，后续 epoch 主要消除长尾多音字错误。

---

## 模型：MooNgram

### 任务

前馈 N-gram 语言模型：给定前 3 个词（上文），预测下一个词的概率分布，用于：
- 候选词排序（拼音对应多个词时选最可能的）
- 下一词联想补全

### 结构

Bengio 式定长上下文前馈语言模型（2003）：

![MooNgram 结构](assets/moongram_arch.png)

| 超参数 | 值 |
|--------|---|
| 词表大小 | 50,000 |
| 上下文长度（n-1） | 3 |
| Embedding 维度 | 128 |
| MLP hidden 维度 | 512 |
| MLP 隐藏层数 | 1 |
| Weight tying | ✅（输入/输出 Embedding 共享） |
| Dropout | 0.3 |
| **参数量** | **6,664,192（≈ 6.7 M）** |
| **词表语料覆盖率** | **88.2%** |

### 训练

| 配置项 | 值 |
|--------|---|
| 优化器 | AdamW，lr=1e-3，weight_decay=0.01 |
| Batch size | 256 |
| Epochs | 20（早停，patience=4） |
| Scheduler | ReduceLROnPlateau |
| Label smoothing | 0.1 |
| 梯度裁剪 | max_norm=5.0 |

### 训练曲线

![MooNgram Training](assets/ngram_training.png)

| Epoch | Val Loss | Val PPL | Val Top-1 | Val Top-5 |
|-------|---------|---------|-----------|-----------|
| 1     | 5.965   | 389.7   | 24.8%     | 37.1% |
| 5     | 5.328   | 206.4   | 28.7%     | 41.7% |
| 10    | 5.151   | 172.8   | 30.2%     | 43.8% |
| 20    | **5.025** | **152.2** | **31.6%** | **45.9%** |

Top-1/Top-5 准确率基于 50,000 词的大词表，实际输入场景中配合拼音约束过滤后候选集大幅缩小，有效精度显著更高。

---

## 量化与部署

两个模型均提供 ONNX INT8 量化版本，供模组直接加载推理。

### 量化方案

| 模型 | 量化方式 | 工具 |
|------|---------|------|
| MooNgram | **Static INT8 (QDQ)** | `onnxruntime.quantization.quantize_static`，200 行语料校准 |
| MoonBiLSTM | **Dynamic INT8** | `onnxruntime.quantization.quantize_dynamic`，LSTM 权重静态 INT8 |

> MoonBiLSTM 导出时去掉了 `pack_padded_sequence`（使用等价的无 padding 前向），消除了 ONNX 图中的 TopK shape inference 问题，ONNX 接口仅需传入 `input` 张量。

### 文件大小对比

| 文件 | 大小 | 压缩比 |
|------|------|--------|
| `MooNgram.pt` (FP32) | 26.7 MB | — |
| `MooNgram_INT8.onnx` | **13.1 MB** | **51%** |
| `MoonBiLSTM.pt` (FP32) | 14.6 MB | — |
| `MoonBiLSTM_INT8.onnx` | **3.7 MB** | **75%** |

### 量化精度（vs. PyTorch FP32）

#### MoonBiLSTM（Dynamic INT8）

| 指标 | 值 |
|------|---|
| KL(PT ‖ ONNX) mean | < 0.000001 nats（实质为 0） |
| KL(PT ‖ ONNX) max | 0.000990 nats |
| JS 散度 mean | ≈ 0 |
| Argmax match | **100.00%**（3,443 / 3,443 tokens） |

#### MooNgram（Static INT8）

| 指标 | 值 |
|------|---|
| KL(PT ‖ ONNX) mean | 0.004022 nats |
| KL(PT ‖ ONNX) p95 | 0.008335 nats |
| JS 散度 mean | 0.001004 nats |
| Argmax match（全部） | 95.73% |
| Argmax match（高置信度，margin > 0.5） | **100.00%** |
| PT top-1 落在 ONNX top-5 | **100.00%** |

> 4.27% 的全量 argmax 不匹配均来自 PyTorch 模型自身 top-1/top-2 logit 差 < 0.5 的低置信度位置（模型本身无法确定），实际应用无影响。

---

## CPU 推理性能（MoonBiLSTM）

**测试环境：** Windows，单 CPU 核心（`intra_op_num_threads=1`），seq_len=32，ORT 1.25.1

![MoonBiLSTM CPU Benchmark](assets/bilstm_cpu_bench.png)

### 延迟（ms，seq_len=32）

| Backend | batch=1 | batch=4 | batch=16 | batch=64 |
|---------|--------:|--------:|---------:|---------:|
| PyTorch FP32 | 5.81 | 10.99 | 35.09 | 143.21 |
| ORT FP32 | 3.74 | 7.79 | 30.09 | 123.18 |
| **ORT INT8 dynamic** | **1.30** | **4.56** | **18.53** | **74.40** |

### 吞吐量（tokens/s，seq_len=32）

| Backend | batch=1 | batch=4 | batch=16 | batch=64 |
|---------|--------:|--------:|---------:|---------:|
| PyTorch FP32 | 5,505 | 11,643 | 14,591 | 14,301 |
| ORT FP32 | 8,549 | 16,433 | 17,013 | 16,627 |
| **ORT INT8 dynamic** | **24,525** | **28,054** | **27,627** | **27,526** |

### 交互式单字场景（batch=1，seq=1）

| Backend | 均值延迟 | 最小延迟 |
|---------|--------:|--------:|
| PyTorch FP32 | 1.690 ms | 1.150 ms |
| ORT FP32 | 0.289 ms | 0.238 ms |
| **ORT INT8 dynamic** | **0.132 ms** | **0.111 ms** |

**ORT INT8 vs PyTorch FP32 单字延迟：约 13× 加速，远低于 5 ms 响应目标。**

### 内存占用

| 阶段 | RSS |
|------|-----|
| 模型加载后 | 0.47 GiB |
| ORT session 加载后 | 0.53 GiB |
| 峰值（推理中） | **0.74 GiB** |
| 限制 | 2.00 GiB ✅ |

---

## 快速开始

### 环境要求

本项目使用 [Pixi](https://prefix.dev/) 管理依赖（CUDA 12.6，Python 3.12）：

```bash
pixi install
```

### 推理示例（MoonBiLSTM）

```python
import onnxruntime as ort
import numpy as np
from train.MoonBiLSTM import Vocab as C2PVocab

cv = C2PVocab.load("models/MoonBiLSTM/char_vocab.json")
pv = C2PVocab.load("models/MoonBiLSTM/pinyin_vocab.json")

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
sess = ort.InferenceSession(
    "models/MoonBiLSTM/MoonBiLSTM_INT8.onnx",
    opts,
    providers=["CPUExecutionProvider"],
)

text = "重要的事情说三遍"
chars = list(text)
x = np.array([cv.encode(chars)], dtype=np.int64)          # (1, seq_len)
logits = sess.run(None, {"input": x})[0]                   # (1, seq_len, 1208)
pinyin_ids = logits[0].argmax(axis=-1)
print([pv.itos[i] for i in pinyin_ids])
# e.g. ['zhong4', 'yao4', 'de5', 'shi4', 'qing2', 'shuo1', 'san1', 'bian4']
```

### 推理示例（MooNgram）

```python
import onnxruntime as ort
import numpy as np
from train.MooNgram import Vocab
import jieba

vocab = Vocab.load("models/MooNgram/vocab.json")

sess = ort.InferenceSession(
    "models/MooNgram/MooNgram_INT8.onnx",
    providers=["CPUExecutionProvider"],
)

context_words = ["使用", "物品", "可以"]
ctx_ids = np.array([vocab.encode(context_words)], dtype=np.int64)  # (1, 3)
logits = sess.run(None, {"input": ctx_ids})[0][0]                   # (vocab_size,)
top5 = logits.argsort()[-5:][::-1]
print([vocab.itos[i] for i in top5])
# e.g. ['获得', '消耗', '增加', '产生', '提供']
```

### Demo UI

```bash
pixi run python train/demo_ui.py
```

---

## 目录结构

```
MoonPinyin/
├── models/
│   ├── MoonBiLSTM/
│   │   ├── MoonBiLSTM.pt          # PyTorch FP32 权重
│   │   ├── MoonBiLSTM_INT8.onnx   # ONNX INT8 dynamic（部署用）
│   │   ├── char_vocab.json        # 字符词表（5,072 词）
│   │   └── pinyin_vocab.json      # 拼音词表（1,208 词）
│   └── MooNgram/
│       ├── MooNgram.pt            # PyTorch FP32 权重
│       ├── MooNgram_INT8.onnx     # ONNX INT8 static（部署用）
│       └── vocab.json             # 词表（50,000 词）
├── train/
│   ├── MoonBiLSTM.py              # 模型定义 + 工具函数
│   ├── MooNgram.py                # 模型定义 + N-gram 数据构建
│   ├── train_MoonBiLSTM.py        # 训练脚本
│   ├── train_MooNgram.py          # 训练脚本
│   └── demo_ui.py                 # 交互式 Demo
├── assets/                        # README 图表
├── logs/                          # TensorBoard 日志
├── pixi.toml                      # 依赖声明
└── README.md
```

---

## License

本项目仅用于 Minecraft 模组研究与开发用途。
