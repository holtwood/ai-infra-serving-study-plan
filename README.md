# AI Infra（LLM Serving）70 小时集训计划

面向 **AI Infra / 大模型推理服务工程师** 面试的集中训练计划，技术栈以 Python / PyTorch 为主。按约 6 天设计，也可按实际时间压缩。

硬件假设：RTX 4090 48GB、CUDA 12.8、128 核 CPU、1TB 内存、`/data` 500G 数据盘。

## 面试考什么

| 考察块 | 典型问题 | 对应模块 |
| --- | --- | --- |
| 推理引擎原理 | PagedAttention、RadixAttention、continuous batching、KV cache、prefill/decode、P/D 分离 | M1、M3、M4 |
| Kernel 与性能 | Triton kernel、CUDA 基础、kernel fusion、CUDA Graph、ncu 指标 | M2、M5 |
| Serving 系统设计 | TTFT / TPOT / SLO、调度与抢占、压测、speculative decoding | M4 |
| Python / 系统工程 | asyncio、流式输出、tokenizer、量化和显存估算 | 贯穿全程 |

自测题库：

- [AI Infra 305 题面经](https://riddlego.github.io/ai-infra-interview-305/study.html)
- [推理引擎 internals 题库](https://inferenceinterviews.com/c/serving-engines)
- [推理框架 28 题](https://ai-interview-guide.cdqyfdbymn.me/topics/19-inference-frameworks/)

## 路线图

| 模块 | 时间 | 内容 | 产出 |
| --- | ---: | --- | --- |
| M0 环境与推理数学 | 3h | 环境、FLOPs / bytes / KV cache 估算 | 硬件参数表 |
| M1 手写推理 | 6h | 不用 `model.generate`，手写带 KV cache 的 decode loop | `scratch-decode/` |
| M2 Kernel 实战 | 14h | Triton fused kernel + CUDA reduction / GEMM / ncu | `kernels/` 和 benchmark |
| M3 生产引擎 | 16h | vLLM 部署、ablation、V1 源码；SGLang 对照；llama.cpp / TRT-LLM 速览 | 引擎对比和架构笔记 |
| M4 迷你 serving | 12h | asyncio、scheduler、KV block pool、continuous batching、SSE | `mini-serving/` |
| M5 量化与 profiling | 8h | 量化、nsys / torch profiler、CUDA Graph、KV offload | 对比表和 profile 证据 |
| M6 面试冲刺 | 7h | 题库自测、整理项目和话术 | 面经笔记 |
| M7 机动 | 4h | OSS PR、打榜或公开 benchmark 报告 | 可公开证据 |

`notes/interview-research.md` 记录了取舍依据。最重要的额外产出是一个真实 merged PR，其次是带原始数据和复现步骤的公开 benchmark。

## 6 天节奏

- Day 1：M0 + M1，装好环境并跑通手写 decode loop。
- Day 2：M2 Triton，fused softmax、layernorm、matmul、flash-attention，全程对拍 PyTorch。
- Day 3：M2 CUDA + M3 起步，reduction / GEMM / ncu，下午部署 vLLM。
- Day 4：M3 主体，做 vLLM 特性 ablation，读 V1 scheduler，并对照 SGLang。
- Day 5：M4，一整天写迷你 serving engine。
- Day 6：M5 + M6，量化与 profiling，题库自测，整理产出。

## 资源

Kernel：

- [GPU MODE Lectures](https://github.com/gpu-mode/lectures)
- [Triton 官方 tutorials](https://triton-lang.org/main/getting-started/tutorials/)
- PMPP 第 1–6 章、CUDA C++ Best Practices、Nsight Compute 文档

推理系统：

- [LLM Inference Arithmetic](https://kipp.ly/blog/llm-inference-arithmetic/)
- vLLM 论文、V1 架构文档和 `vllm/v1/` 源码
- SGLang RadixAttention / cache-aware scheduling 资料与 `python/sglang/srt/`
- SARATHI-Serve、Splitwise / DistServe、speculative decoding survey
- llama.cpp 与 TensorRT-LLM 文档

中文补充：猛猿知乎专栏、DefTruth/Awesome-LLM-Inference、reed-lau 博客。

## 最终产出

1. `scratch-decode/`：手写 KV cache decode loop 和耗时分解。
2. `kernels/`：Triton / CUDA kernel、benchmark 和 ncu 分析。
3. `mini-serving/`：迷你 serving engine，含调度、KV 管理和流式输出。
4. `benchmarks/`：vLLM、SGLang、llama.cpp 对比及 ablation。
5. `notes/`：架构笔记、推理数学 cheatsheet、面试题答案和 debug log。
6. 可选但最有分量：上游 merged PR、公开 benchmark 或 GPU MODE 打榜记录。

## 时间不够怎么砍

可以砍：llama.cpp / TRT-LLM 实操、CUDA GEMM 手写、部分 profiler 实操、SGLang 部署。

不能砍：M2 Triton、M4 mini-serving、M6 复盘。这三项是面试时最能证明能力的材料。

## 环境备忘

- 工作目录放 `/data/ai-learn/`。
- conda 在 `/opt/conda`，CUDA 在 `/usr/local/cuda-12.8`，ncu 在 `/opt/nvidia/nsight-compute`。
- Hugging Face 下载用 `HF_ENDPOINT=https://hf-mirror.com`。
- 测试模型：Qwen2.5-0.5B（手写）、Qwen2.5-7B-Instruct（主力）、已有 27B FP8（大模型体验）。
- `/model/Qwen3.8-27B-FP8` 可直接给 vLLM 使用；`/model` 下的其他脚本不要动。
