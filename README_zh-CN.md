<div align="center">

# 优智 OCR Prism（Uzhi-OCR-Prism-3.2）

**优智科技（KingdomAI）研发 · 轻量级 Apache-2.0 统一两阶段文档解析视觉语言模型**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/Release-3.2-green.svg)](./CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![OS](https://img.shields.io/badge/OS-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](./pyproject.toml)
[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20GPU%20%7C%20Huawei%20Ascend-orange.svg)](./docs/deployment.md)
[![GitHub](https://img.shields.io/badge/GitHub-Uzhi--AI%2Fuzhi--ocr--prism-black.svg)](https://github.com/Uzhi-AI/uzhi-ocr-prism)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Uzhi--OCR--Prism--3.2-yellow.svg)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2)

[English](./README.md) | 简体中文

</div>

---

> **优智 OCR（Uzhi-OCR）**是优智科技推出的开源文档解析模型，能把 PDF、扫描件中的文字、表格和公式，转换成可以直接使用的结构化数据。

**Uzhi-OCR-Prism-3.2** 是由**[优智科技（KingdomAI）](https://github.com/Uzhi-AI)**开源的文档解析视觉语言模型与轻量推理 SDK（**1.2B 参数**，Apache-2.0 协议）。模型基于开源 **Qwen 视觉语言架构**（`Qwen2.5-VL` 视觉编码器 + `Qwen3` 语言解码器），采用**统一两阶段解析范式**，可将 PDF、扫描件、财报年报、学术论文、化学分子式及实拍文档转换为**可溯源、结构化的 Markdown 与 JSON**，方便直接接入大模型、RAG 知识库与智能体（Agent）应用。经 `OmniDocBench`、`DP-Bench`、`CC-OCR`、`olmOCR-Bench`、`Real5-OmniDocBench` 等主流公开评测集测试，综合解析表现位居前列。

> **主打推荐系列**：对于绝大多数生产场景——尤其是高吞吐 RAG 知识库、手机翻拍、模糊红章扫描件、图表公式与长文档——我们**优先推荐使用主打旗舰系列 [Uzhi-OCR-Luma-3.1](https://github.com/Uzhi-AI/uzhi-ocr-luma)**（[Hugging Face](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)，`0.85B` 单模型、创新 `1.5-Stage` 架构、**VLM 调用次数减少约 `10–20×`**，`OmniDocBench 97.52%（官方主榜 #1）`、`Real5-OmniDocBench 95.57%`、`DP-Bench 98.04%`、`olmOCR 83.30%`、`CC-OCR 73.68%`）。当业务特别需要超密集合并报表极限精度、原生化学分子式 SMILES 或**单元格级像素坐标溯源**时，推荐搭配使用 **Prism 3.2**。

---

## 核心特点

- **可溯源结构化输出，方便 RAG 与智能体应用**：输出干净的 Markdown 与结构化 JSON，附带版面区块与表格单元格精确坐标，支持原文位置溯源，开箱适配 RAG 检索引用与 Agent 工作流。
- **单一权重，两阶段高精度解析**：全页版面理解、阅读顺序还原与高清区域识别收敛在单一权重内（`~2.8 GB`，`bfloat16`），无需外部版面检测器，单张消费级显卡即可流畅部署。
- **复杂表格与专业元素覆盖**：准确还原跨行/跨列合并单元格、多级表头与跨页续表，自动提取金额、百分比、日期、编号等 14 类结构化字段；同时支持印刷/手写 LaTeX 公式与**原生化学分子式 SMILES** 识别。
- **多语种一致性与生产级稳定**：内置多语种一致性守护与防循环恢复机制，完整保留中、英、日、韩及多语种混排文档；支持大文档流式内存控制与单页异常隔离重试。
- **支持垂域无损定制与持续演进**：支持将金融报表、红章单据、分子式、行业表单等垂域能力融合进单一统一权重，在保持通用解析效果的同时降低新业务版式适配成本。
- **开放协议，双生态原生兼容**：权重与代码均采用 **Apache-2.0** 协议（无 GPL/AGPL 依赖），采用标准 `Qwen2_5_VLForConditionalGeneration` 结构，开箱兼容 `vLLM`、`Transformers`、OpenAI 兼容接口、CLI 与 Docker，同一份权重零转换运行于 **NVIDIA GPU** 与 **华为昇腾等国产信创算力平台**。

---

## 工作原理

Uzhi-OCR-Prism 使用同一个模型分两阶段完成单页解析：

1. **阶段一 · 全局版面与阅读顺序**：整页一次前向定位标题、正文、表格、公式、图片、图注、页眉页脚等区域，并还原自然阅读顺序。
2. **阶段二 · 高清区域并行识别**：从高清原图裁出各区域并按类型并行解码：
   - **表格** → 合并单元格 HTML + 单元格坐标 + 14 类结构化语义 + 可选跨页续表拼接
   - **公式** → 清洗平衡后的 LaTeX 表达式
   - **化学分子式** → 标准 SMILES 字符串
   - **正文 / 代码** → 干净的 Markdown（含多语种一致性守护）
   - **图表 / 架构图**（可选插件）→ 结构化数据表 / 可编辑 Mermaid 图

---

## `Uzhi-OCR` 开源模型系列

欢迎关注优智科技开源主页 **[github.com/Uzhi-AI](https://github.com/Uzhi-AI)** 与 **[huggingface.co/Uzhi-AI](https://huggingface.co/Uzhi-AI)**：

| 模型 | 架构范式 | 核心定位 | 状态 |
| :--- | :--- | :--- | :---: |
| **[Uzhi-OCR-Prism-3.2](https://github.com/Uzhi-AI/uzhi-ocr-prism)**（[权重](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2)） | 统一两阶段 VLM（`1.2B`） | **极致复杂表格与纯原生精排之王**：通用文档、超密集合并表格、**单元格级像素坐标与 14 类语义**、公式、化学分子式 SMILES 与垂域定制 | **已发布** |
| **[Uzhi-OCR-Luma-3.1](https://github.com/Uzhi-AI/uzhi-ocr-luma)**（[权重](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)） | 创新 `1.5-Stage` VLM（`0.85B`，单模型） | **低调用 / 抗退化 / 财报 / 图表 / 全能性价比之王**：VLM 调用次数较两阶段减少约 `10–20×`（常规页 `1.00×` 整页直出，可一键切 `pure_1pass`），擅长手机翻拍、模糊红章扫描件、图表与高吞吐 RAG | **已发布** |
| **Uzhi-OCR-Zero** | 纯 CPU / 零 GPU 引擎 | 无需显卡，原生同时支持**电子版 PDF 与扫描版文档**的高效解析 | *即将发布* |

### 双子星选型指南：`Prism 3.2 (1.2B)` vs `Luma 3.1 (0.85B)`

| 对比维度 | **Uzhi-OCR-Prism-3.2（`1.2B`，统一 `2-Stage`）** | **Uzhi-OCR-Luma-3.1（`0.85B`，创新 `1.5-Stage`）** |
| :--- | :--- | :--- |
| **核心优势** | **纯原生精排电子文档**、超密集跨行跨列合并表格、多栏学术精排与**原生化学分子式 SMILES** 极限精度 | **VLM 调用次数较两阶段减约 `10–20×`**（常规页 `1.00×` 整页直出，支持一键切 `pure_1pass`），领跑**手机歪斜/弯曲翻拍、模糊红章财报、复杂图表、长文档与多语种手写** |
| **可溯源与输出** | **块级 + 单元格级像素坐标**、多级表头与 14 类结构化单元格语义（`tables_structured`） | 干净 Markdown + HTML 表格 + LaTeX 公式 + **块级四点坐标与阅读顺序溯源** |
| **最适合的场景** | 财务报表/年报/招股书等超复杂合并表格、需要**单元格级点击高亮审校溯源**、结构化表格入库与化学专业文档 | 高性价比大批量 RAG 知识库、手机翻拍件、模糊/倾斜/红章扫描件、图表与架构图、合同、研报及海量长 PDF 批量解析 |

> **一句话选型与路由**：日常 90%+ 文档——尤其是**手机翻拍、模糊红章、图表公式、长文档与高吞吐大批量 RAG**——推荐首选 **[Uzhi-OCR-Luma-3.1](https://github.com/Uzhi-AI/uzhi-ocr-luma)**；遇到**超密集跨行复杂表格**、化学分子式，或需要**单元格级像素坐标与多级表头结构化语义**时，选用或路由至 **Uzhi-OCR-Prism-3.2**。

---

## 1 分钟快速开始

### 方式一：`vLLM` + CLI / Python SDK（推荐）

```bash
# 1. 启动 OpenAI 兼容 vLLM 推理服务（NVIDIA GPU 或华为昇腾等国产信创算力卡）
vllm serve Uzhi-AI/Uzhi-OCR-Prism-3.2 \
  --served-model-name uzhi-ocr-prism-3.2 \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --port 8095
```

```bash
# 2. 安装 SDK 并解析任意 PDF / 图片
pip install -e ".[serve]"
uzhi-ocr parse sample.pdf -o ./output --vllm-url http://127.0.0.1:8095/v1 --model uzhi-ocr-prism-3.2
```

```python
from uzhi_ocr import UzhiOCRClient, UzhiOCRConfig

with UzhiOCRClient(UzhiOCRConfig(vllm_url="http://127.0.0.1:8095/v1", model_name="uzhi-ocr-prism-3.2")) as client:
    result = client.parse_file("sample.pdf")
    print(result["md_content"])          # 干净的 Markdown 全文（含 HTML 表格与 LaTeX 公式）
    print(result["tables_structured"])   # 结构化表格（含单元格坐标、表头与 14 类数据类型）
```

### 方式二：Docker 一键部署（NVIDIA CUDA / 华为昇腾）

```bash
# 默认：NVIDIA CUDA（x86_64）
cd docker && UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2 docker compose up -d

# 华为昇腾等信创算力平台（ARM64，同一份 safetensors 权重零转换）
cd docker && UZHI_OCR_MODEL_DIR=/models/Uzhi-OCR-Prism-3.2 ASCEND_RT_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.ascend.yml up -d
```

调用统一接口 **`POST /parse`**（默认 `:18090`）：

```bash
curl -X POST http://127.0.0.1:18090/parse \
  -F "file=@sample.pdf" \
  -F "return_md=true" \
  -F "return_tables_structured=true"
```

---

## 公开基准表现与 OmniDocBench 评估复现

基于官方数据集与未修改官方评测脚本的内部冷启动复现自测，**Uzhi-OCR-Prism-3.2（`1.2B`，统一两阶段）**核心指标如下：

- **通用全要素综合解析（`OmniDocBench v1.6_full`，1,651 页，官方维护团队独立复测确认 [Issue #288](https://github.com/opendatalab/OmniDocBench/issues/288)）**：综合 Overall **`97.79%`**（`97.7910%`；正文编辑距离 `0.0276`、公式 CDM `98.29%`、复杂表格 TEDS **`97.85%`**、表格结构 TEDS-S **`98.77%`**、阅读顺序 `0.1177`）。
- **复杂多栏排版（`DP-Bench`，200 页）**：文本 NID **`97.27%`**（表格 TEDS `96.83%`、表格结构 TEDS-S `97.44%`）。
- **多方向扫描、手写与化学分子式（`CC-OCR Doc`，800 图，10 子集）**：10 子集总均分 **`69.01%`**（原生支持化学分子式 SMILES）。
- **长文档、物理退化与金融图表专项**：`olmOCR-Bench`（1,403 份 PDF）Macro **`80.75%`**、`Real5-OmniDocBench`（243 页）**`89.97%`**、`Wild-1,350` 综合 **`91.38%`**、`FinBlur-40` 数值 F1 **`93.02%`**、`FinChart-60`（图表插件）**`91.71%`**。

> 以上成绩为团队基于官方数据集与未修改评测脚本的内部复现自测结果；客观权威的横向排位建议以独立第三方评测机构与社区实测为准。

### 三步复现 OmniDocBench 全量评测（1,651 页）

本仓库提供完整的推理评测脚本 [scripts/eval_omnidocbench.py](./scripts/eval_omnidocbench.py) 与官方算分脚本 [scripts/score_omnidocbench.sh](./scripts/score_omnidocbench.sh)：

```bash
# 1. 启动 vLLM 推理服务（NVIDIA CUDA；华为昇腾请运行 scripts/launch_vllm_ascend.sh）
UZHI_OCR_MODEL=Uzhi-AI/Uzhi-OCR-Prism-3.2 bash scripts/launch_vllm.sh

# 2. 并发推理生成 predictions/*.md（支持断点续跑）
UZHI_OCR_TEMPERATURE=0.0 python3 scripts/eval_omnidocbench.py \
  --vllm-url http://127.0.0.1:8095/v1 \
  --vllm-model uzhi-ocr-prism-3.2 \
  --images /path/to/OmniDocBench/images \
  --gt-json /path/to/OmniDocBench/OmniDocBench.json \
  --output ./runs/uzhi_ocr_prism_32_v16_full \
  --enable-tts

# 3. 调用未修改的官方 OmniDocBench 评测仓库算分
bash scripts/score_omnidocbench.sh \
  --omnidocbench-dir /path/to/OmniDocBench \
  --gt-json /path/to/OmniDocBench/OmniDocBench.json \
  --predictions-dir ./runs/uzhi_ocr_prism_32_v16_full/predictions
```

如需快速无增强评测，可追加 `--no-tts`。完整打分环境与复现说明见 [docs/evaluation.md](./docs/evaluation.md)；多架构镜像构建与环境变量详见 [docs/deployment.md](./docs/deployment.md)。

---

## 权重获取与完整性校验

- **模型下载**：[Hugging Face（`Uzhi-AI/Uzhi-OCR-Prism-3.2`）](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2) | [ModelScope（`Uzhi-AI/Uzhi-OCR-Prism-3.2`）](https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Prism-3.2)
- **模型架构**：`Qwen2_5_VLForConditionalGeneration`（`bfloat16`，`701` 张量，`1,415,072,768` 参数）
- **发布权重校验值（`model.safetensors`，构建号 `v3.2.3`）**：`8f8d497ee492779db12536c70225defdf8779c118ba6dda31f7b4698133d19d9`

```bash
sha256sum -c SHA256SUMS.txt
```

---

## 开源协议与致谢

**Uzhi-OCR-Prism-3.2** 由**优智科技（KingdomAI）**基于开源 Apache-2.0 **Qwen** 视觉语言体系（`Qwen2.5-VL` / `Qwen3` 生态）与开源 **TeleOCR** 生态研发。优智科技在训练过程中从未让模型接触任何 OmniDocBench 评测样本。本项目采用 [Apache-2.0 协议](./LICENSE)发布。上游致谢见 [NOTICE](./NOTICE)，第三方依赖协议见 [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md)。

## 引用

```bibtex
@misc{uzhiocrprism2026,
  title  = {Uzhi-OCR-Prism-3.2: A Compact Unified Two-Stage Vision-Language Model for Document Parsing},
  author = {KingdomAI},
  year   = {2026},
  url    = {https://github.com/Uzhi-AI/uzhi-ocr-prism}
}
```
