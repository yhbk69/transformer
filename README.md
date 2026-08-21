


Transformers 是面向文本、计算机视觉、音频、视频和多模态模型的先进机器学习模型定义框架，同时支持推理与训练。

它将模型定义集中化，使这一定义在整个生态中得到统一共识。`transformers` 是跨框架的关键枢纽：只要某个模型定义被支持，它就能与主流训练框架（Axolotl、Unsloth、DeepSpeed、FSDP、PyTorch-Lightning 等）、推理引擎（vLLM、SGLang、TGI 等）以及相关建模库（llama.cpp、mlx 等）兼容——这些工具都复用 `transformers` 中的模型定义。

我们承诺支持新的先进模型，并通过让模型定义保持简单、可定制、高效来推动其普及使用。

[Hugging Face Hub](https://huggingface.co/models) 上有超过 100 万个 Transformers [模型检查点](https://huggingface.co/models?library=transformers&sort=trending)可供使用。

立即访问 [Hub](https://huggingface.co/) 查找模型，借助 Transformers 快速上手。

## 安装

Transformers 支持 Python 3.10+ 和 [PyTorch](https://pytorch.org/get-started/locally/) 2.5+。

使用 [venv](https://docs.python.org/3/library/venv.html) 或 [uv](https://docs.astral.sh/uv/)（一个基于 Rust 的高速 Python 包和项目管理器）创建并激活虚拟环境。

```py
# venv
python -m venv .my-env
source .my-env/bin/activate
# uv
uv venv .my-env
source .my-env/bin/activate
```

在虚拟环境中安装 Transformers。

```py
# pip
pip install "transformers[torch]"

# uv
uv pip install "transformers[torch]"
```

如果你希望使用库的最新改动，或有意参与贡献，可从源码安装 Transformers。不过*最新*版本可能不够稳定。如遇错误，欢迎提交 [issue](https://github.com/huggingface/transformers/issues)。

```shell
git clone https://github.com/huggingface/transformers.git
cd transformers

# pip
pip install '.[torch]'

# uv
uv pip install '.[torch]'
```

## 快速开始

通过 [Pipeline](https://huggingface.co/docs/transformers/pipeline_tutorial) API 立即上手 Transformers。`Pipeline` 是一个高层推理类，支持文本、音频、视觉和多模态任务，它会处理输入的预处理并返回相应输出。

实例化一个 pipeline 并指定用于文本生成的模型。模型会被下载并缓存，方便日后复用。最后传入一段文本来引导模型生成。

```py
from transformers import pipeline

pipeline = pipeline(task="text-generation", model="Qwen/Qwen2.5-1.5B")
pipeline("the secret to baking a really good cake is ")
[{'generated_text': 'the secret to baking a really good cake is 1) to use the right ingredients and 2) to follow the recipe exactly. the recipe for the cake is as follows: 1 cup of sugar, 1 cup of flour, 1 cup of milk, 1 cup of butter, 1 cup of eggs, 1 cup of chocolate chips. if you want to make 2 cakes, how much sugar do you need? To make 2 cakes, you will need 2 cups of sugar.'}]
```

与模型对话的用法相同，区别仅在于你需要构造一段你与系统之间的对话历史（即 `Pipeline` 的输入）。

> [!TIP]
> 只要 [`transformers serve` 正在运行](https://huggingface.co/docs/transformers/main/en/serving)，你也可以直接在命令行与模型对话。
> ```shell
> transformers chat Qwen/Qwen2.5-0.5B-Instruct
> ```

```py
import torch
from transformers import pipeline

chat = [
    {"role": "system", "content": "You are a sassy, wise-cracking robot as imagined by Hollywood circa 1986."},
    {"role": "user", "content": "Hey, can you tell me any fun things to do in New York?"}
]

pipeline = pipeline(task="text-generation", model="meta-llama/Meta-Llama-3-8B-Instruct", dtype=torch.bfloat16, device_map="auto")
response = pipeline(chat, max_new_tokens=512)
print(response[0]["generated_text"][-1]["content"])
```

展开下方示例，查看 `Pipeline` 如何处理不同模态和任务。

<details>
<summary>自动语音识别</summary>

```py
from transformers import pipeline

pipeline = pipeline(task="automatic-speech-recognition", model="openai/whisper-large-v3")
pipeline("https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac")
{'text': ' I have a dream that one day this nation will rise up and live out the true meaning of its creed.'}
```

</details>

<details>
<summary>图像分类</summary>

```py
from transformers import pipeline

pipeline = pipeline(task="image-classification", model="facebook/dinov2-small-imagenet1k-1-layer")
pipeline("https://huggingface.co/datasets/Narsil/image_dummy/raw/main/parrots.png")
[{'label': 'macaw', 'score': 0.997848391532898},
 {'label': 'sulphur-crested cockatoo, Kakatoe galerita, Cacatua galerita',
  'score': 0.0016551691805943847},
 {'label': 'lorikeet', 'score': 0.00018523589824326336},
 {'label': 'African grey, African gray, Psittacus erithacus',
  'score': 7.85409429227002e-05},
 {'label': 'quail', 'score': 5.502637941390276e-05}]
```

</details>

<details>
<summary>视觉问答</summary>

```py
from transformers import pipeline

pipeline = pipeline(task="visual-question-answering", model="Salesforce/blip-vqa-base")
pipeline(
    image="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/idefics-few-shot.jpg",
    question="What is in the image?",
)
[{'answer': 'statue of liberty'}]
```

</details>

## 为什么要使用 Transformers？

1. 易于上手的先进模型：
    - 在自然语言理解与生成、计算机视觉、音频、视频和多模态任务上表现出色。
    - 对研究人员、工程师和开发者门槛低。
    - 用户侧抽象少，只需学习三个类。
    - 提供统一 API 来使用所有预训练模型。

1. 更低的算力成本，更小的碳足迹：
    - 共享已训练模型，而非从头训练。
    - 减少计算时间和生产成本。
    - 数百种模型架构，涵盖所有模态的 100 万+ 预训练检查点。

1. 为模型生命周期的每个阶段选择合适的框架：
    - 用 3 行代码即可训练先进模型。
    - 在 PyTorch/JAX/TF2.0 框架之间自由迁移同一模型。
    - 为训练、评估和生产分别挑选合适的框架。

1. 轻松按需定制模型或示例：
    - 我们为每种架构提供示例，以复现原作者发表的结果。
    - 尽可能一致地暴露模型内部结构。
    - 模型文件可独立于本库使用，便于快速实验。

## 什么时候不应使用 Transformers？

- 本库并非神经网络构建块的模块化工具箱。模型文件中的代码刻意未做额外抽象重构，以便研究人员能快速迭代各个模型，而无需深入额外的抽象/文件。
- 训练 API 针对 Transformers 提供的 PyTorch 模型进行了优化。对于通用机器学习循环，你应该使用 [Accelerate](https://huggingface.co/docs/accelerate) 等其他库。
- [示例脚本](https://github.com/huggingface/transformers/tree/main/examples)仅作*示例*之用。它们未必能开箱即用地适配你的具体场景，你需要据此调整代码。

## 100 个使用 Transformers 的项目

Transformers 不仅是使用预训练模型的工具包，更是围绕它和 Hugging Face Hub 构建的项目社区。我们希望 Transformers 能助力开发者、研究人员、学生、教授、工程师以及任何其他人实现他们的梦想项目。

为庆祝 Transformers 获得 100,000 个 star，我们通过 [awesome-transformers](./awesome-transformers.md) 页面聚焦社区，其中列出了 100 个用 Transformers 构建的精彩项目。

如果你拥有或使用某个你认为应入选的项目，欢迎提交 PR 加入！

## 示例模型

你可以在模型的 [Hub 模型页面](https://huggingface.co/models)上直接测试大多数模型。

展开下方各模态，查看不同用例的若干示例模型。

<details>
<summary>音频</summary>

- 使用 [CLAP](https://huggingface.co/laion/clap-htsat-fused) 进行音频分类
- 使用 [Parakeet](https://huggingface.co/nvidia/parakeet-ctc-1.1b#transcribing-using-transformers-%F0%9F%A4%97)、[Whisper](https://huggingface.co/openai/whisper-large-v3-turbo)、[GLM-ASR](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) 和 [Moonshine-Streaming](https://huggingface.co/UsefulSensors/moonshine-streaming-medium) 进行自动语音识别
- 使用 [Wav2Vec2](https://huggingface.co/superb/wav2vec2-base-superb-ks) 进行关键词检测
- 使用 [Moshi](https://huggingface.co/kyutai/moshiko-pytorch-bf16) 进行语音到语音生成
- 使用 [MusicGen](https://huggingface.co/facebook/musicgen-large) 进行文本到音频
- 使用 [CSM](https://huggingface.co/sesame/csm-1b) 进行文本到语音

</details>

<details>
<summary>计算机视觉</summary>

- 使用 [SAM](https://huggingface.co/facebook/sam-vit-base) 自动生成掩码
- 使用 [DepthPro](https://huggingface.co/apple/DepthPro-hf) 进行深度估计
- 使用 [DINO v2](https://huggingface.co/facebook/dinov2-base) 进行图像分类
- 使用 [SuperPoint](https://huggingface.co/magic-leap-community/superpoint) 进行关键点检测
- 使用 [SuperGlue](https://huggingface.co/magic-leap-community/superglue_outdoor) 进行关键点匹配
- 使用 [RT-DETRv2](https://huggingface.co/PekingU/rtdetr_v2_r50vd) 进行目标检测
- 使用 [VitPose](https://huggingface.co/usyd-community/vitpose-base-simple) 进行姿态估计
- 使用 [OneFormer](https://huggingface.co/shi-labs/oneformer_ade20k_swin_large) 进行通用分割
- 使用 [VideoMAE](https://huggingface.co/MCG-NJU/videomae-large) 进行视频分类

</details>

<details>
<summary>多模态</summary>

- 使用 [Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)、[Audio Flamingo](https://huggingface.co/nvidia/audio-flamingo-3-hf) 进行音频或文本到文本
- 使用 [LayoutLMv3](https://huggingface.co/microsoft/layoutlmv3-base) 进行文档问答
- 使用 [Qwen-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 进行图像或文本到文本
- 使用 [BLIP-2](https://huggingface.co/Salesforce/blip2-opt-2.7b) 进行图像描述
- 使用 [GOT-OCR2](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf) 进行基于 OCR 的文档理解
- 使用 [TAPAS](https://huggingface.co/google/tapas-base) 进行表格问答
- 使用 [Emu3](https://huggingface.co/BAAI/Emu3-Gen) 进行统一多模态理解与生成
- 使用 [Llava-OneVision](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) 进行视觉到文本
- 使用 [Llava](https://huggingface.co/llava-hf/llava-1.5-7b-hf) 进行视觉问答
- 使用 [Kosmos-2](https://huggingface.co/microsoft/kosmos-2-patch14-224) 进行视觉指代表达式分割

</details>

<details>
<summary>NLP</summary>

- 使用 [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) 进行掩码词补全
- 使用 [Gemma](https://huggingface.co/google/gemma-2-2b) 进行命名实体识别
- 使用 [Mixtral](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) 进行问答
- 使用 [BART](https://huggingface.co/facebook/bart-large-cnn) 进行摘要
- 使用 [T5](https://huggingface.co/google-t5/t5-base) 进行翻译
- 使用 [Llama](https://huggingface.co/meta-llama/Llama-3.2-1B) 进行文本生成
- 使用 [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B) 进行文本分类

</details>


