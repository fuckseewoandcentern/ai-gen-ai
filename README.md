# 元 Yuan-0.8B

从随机初始化自己训练的因果语言模型，结构与 Llama 相同，导出为 GGUF，可以用 llama.cpp 直接加载。

权重不是从现有模型转换来的。解码器和训练循环都在这个仓库里，参数从正态分布初始化。参数量是 **799,756,288**（0.800B）。词嵌入和输出层绑定，只计一次。分词器使用公开的 GPT-2 byte-level BPE（词表 50257），这样 GGUF 里的预分词器能被 llama.cpp 识别。

## 规格

| 项目 | 值 |
| --- | --- |
| 名称 | Yuan-0.8B |
| 参数量 | 799,756,288 |
| 层数 | 12 |
| 隐藏维度 | 2048 |
| 注意力 | 16 头，head_dim 128 |
| 前馈 | SwiGLU，中间维度 6720 |
| 词表 | 50257，GPT-2 byte-level BPE |
| 上下文长度 | 2048 |
| 归一化 | RMSNorm（eps 1e-5） |
| 位置编码 | RoPE，theta 10000，Llama half 旋转 |
| 发布格式 | GGUF F16 与 Q8_0 |

结构定义在 `configs/yuan-0.8b.json`。实现在 `yuan800m/model.py`，张量名与 Hugging Face 的 `LlamaForCausalLM` 一致，所以 llama.cpp 的转换脚本可以直接读。

## 训练数据

`yuan800m/corpus.py` 用固定随机种子生成语料：中文短故事、英文短故事、加减乘、中英词对，以及一句重复出现的自检句。文本是为本项目写的，用来在 CPU 上把损失从随机初始化降下来。

这不是通用网页语料。模型只会反映这份小课程，不能当成通用聊天模型。

## 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

CPU 上建议打开本机指令集。这台机器有 AVX-512 和 AMX：

```bash
export OMP_NUM_THREADS=4
export ONEDNN_MAX_CPU_ISA=AVX512_CORE_AMX
```

## 从零训练

```bash
bash scripts/train.sh \
  --epochs 2 \
  --batch-size 4 \
  --seq-len 256 \
  --dtype bfloat16
```

常用开关：

- `--max-minutes 60`：到时间后保存当前权重
- `--max-steps 100`：只跑若干步
- `--probe-steps 20 --probe-only`：用同一个 batch 重复训练，确认损失真的下降
- `--benchmark-gemm`：先量一块和模型 FFN 同形状的 bf16 矩阵乘

训练结束会写出：

- `out/yuan-0.8b-hf/`：Hugging Face 格式（config、tokenizer、fp16 safetensors）
- `logs/training_report.json`：步数、token、损失
- `logs/samples.txt`：贪心续写样本

只做 PyTorch 续写：

```bash
python -m yuan800m.generate \
  --checkpoint out/yuan-0.8b-hf \
  --prompt "从前，河边住着一只白色的小猫，它叫"
```

## 导出 GGUF

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
bash scripts/build_llama_cpp.sh
bash scripts/convert_to_gguf.sh
```

转换使用 llama.cpp 自带的 `convert_hf_to_gguf.py`，再量化成 Q8_0。产物：

- `models/yuan-0.8b-f16.gguf`（本地生成，约 1.7GB，不进 git）
- `models/yuan-0.8b-q8_0.gguf`（仓库里这份，约 915MB，Git LFS）

旁边的 `.sha256` 是对应文件的校验和。Q8_0 的元数据名是 `Yuan-0.8B`，架构标签是 `llama`，`general.size_label` 是 `0.8B`。

用 llama.cpp 做原始续写（不要套聊天模板）：

```bash
bash scripts/infer_gguf.sh -p "从前，河边住着一只白色的小猫，它叫" -n 64 --temp 0.8
```

自检句的前缀是「这是元模型的自检句。猫喜欢」。充分训练后，贪心解码应倾向续出「吃鱼」。

## 测试

```bash
pytest -q
```

单测覆盖参数量公式、前向形状、小模型过拟合、分词器往返，以及和 Hugging Face `LlamaForCausalLM` 的数值对齐。对齐通过后，GGUF 里的 RoPE 才会和训练时一致。

## 这次训练

在 4 核 CPU 上用 bfloat16 从 `N(0, 0.02)` 初始化训练，没有用任何现成权重。矩阵乘走 AVX-512 / AMX。

| 项目 | 值 |
| --- | --- |
| 语料 token | 31,509 |
| 实际看到的 token | 189,440（6.01 个 epoch） |
| 步数 | 185（batch 4，序列 256） |
| 学习率 | 6e-4，warmup 12 步后余弦下降 |
| 耗时 | 878 秒，平均 216 token/s |
| 验证集 NLL | 11.221 → 0.545 |
| 中文自检句 NLL | 10.914 → 0.188 |
| 英文自检句 NLL | 11.402 → 0.443 |
| 随机初始化的参考 NLL | ln(50257) ≈ 10.825 |

贪心续写：

- `这是元模型的自检句。猫喜欢` → `吃鱼，狗喜欢奔跑，鸟喜欢唱歌。`
- `从前，河边住着一只白色的小猫，它叫` → 会按故事模板接出名字、天气和散步。
- `Once upon a time, a little white cat named` → 接出英文小故事。
- `12+7=` 没有稳定得到 19。加法只占语料的一小部分，这个模型不会做可靠算术。

完整记录在 `logs/training_report.json` 和 `logs/samples.txt`。

## 局限

0.8B 的常规预训练要数十亿 token 以上，并且几乎都在 GPU 上完成。这里的检查点只在上面这份约 3 万 token 的课程上重复了 6 个 epoch。验证损失从随机初始化附近降到 0.5 左右，说明它记住了这份语料的写法，不是通用语言模型。发布的 GGUF 是 Q8_0；同一套脚本也会写出 F16。
