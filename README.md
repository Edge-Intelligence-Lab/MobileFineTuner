# MobileFineTuner

**A C++ Framework for Mobile-Native LLM Fine-Tuning**

## News
- **[2026-11-28]** Our application demo "**[Multimodal Stress Monitoring with Split Federated Fine-Tuning on Mobile Devices](https://dl.acm.org/doi/abs/10.1145/3842721.3850096)**" received the **Best Demo Award** at **ACM MobiHoc 2026**~
- **[2026-09-01]** Our paper "**MobileFineTuner: A Mobile-Native Framework for On-Device LLM Fine-Tuning in Real-World Embedded AI Applications**" has been accepted by **Sensys2027**~
- **[2026-07-10]** [MobileRLHF](https://github.com/Edge-Intelligence-Lab/MobileRLHF/tree/a282c57566e3a2f3a184ed27859d8f938b358f37) now supports reinforcement-learning-based preference post-training on smartphones in both standalone and federated settings.
- **[2025-12-01]** We have open-sourced MobileFineTuner, a C++ framework for mobile-native LLM fine-tuning.


[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-C%2B%2B%20Core%20%7C%20Android%20Native-green.svg)]()
[![C++](https://img.shields.io/badge/C%2B%2B-17-orange.svg)]()

<img width="1508" height="916" alt="overview-git" src="https://github.com/user-attachments/assets/1043765f-5841-4317-b3f3-beaeefee2c4d" />

<img width="1992" height="1112" alt="image" src="https://github.com/user-attachments/assets/35cb5c4e-a3bb-4a21-aac2-d38d50899a17" />

https://github.com/user-attachments/assets/6ba63485-34ba-42b6-b9b1-ff980717c77b





## Paper

Our paper is available on arXiv:

**MobileFineTuner: A Mobile-Native Framework for On-Device LLM Fine-Tuning in Real-World Embedded AI Applications**  
Jiaxiang Geng*, Lunyu Zhao*, Yiyi Lu*, and Bing Luo

[![arXiv](https://img.shields.io/badge/arXiv-2512.08211-b31b1b.svg)](https://arxiv.org/abs/2512.08211)

If you find this project useful, please consider citing our paper.

### Citation

```bibtex
@article{geng2025mobilefinetuner,
  title={MobileFineTuner: A Mobile-Native Framework for On-Device LLM Fine-Tuning in Real-World Embedded AI Applications},
  author={Geng, Jiaxiang and Zhao, Lunyu and Lu, Yiyi and Luo, Bing},
  journal={arXiv preprint arXiv:2512.08211},
  year={2025}
}
```

---

## Overview

MobileFineTuner is an open-source C++ framework for fine-tuning Large Language Models (LLMs) directly on mobile devices. It brings model loading, tokenization, automatic differentiation, LoRA training, optimization, and Android integration into one native training stack.

The framework provides GPT-2 small Full Fine-Tuning (Full-FT), GPT-2/Gemma/Qwen LoRA workflows, and memory controls for on-device training. The Android SDK exposes the C++ core through Java and JNI, and the checkpoint runtime supports training across process restarts.

### Key Features

- **Efficiency**: Native C++ execution with modular operators, automatic differentiation, and full backpropagation
- **Scalability**: Supports multiple mainstream decoder-only LLM architectures (GPT-2, Gemma, Qwen) with reusable graph, tokenizer, dataset, and LoRA components
- **Usability**: Simple high-level APIs that abstract away system complexity, enabling rapid prototyping and practical deployment
- **Local Training**: Model and dataset files are processed locally by the native C++ runtime
- **Resource-Aware**: Keeps model weights, datasets, run logs, adapters, and profiling output outside the source package; runtime scripts resolve assets through explicit environment variables
- **Resumable Training**: Dedicated Qwen/Gemma executables persist LoRA, optimizer, scheduler, sampler/RNG, and progress state at committed update boundaries.

---

## Table of Contents

- [Installation & Build](#installation--build)
- [Quick Start](#quick-start)
- [Android SDK / AAR](#android-sdk--aar)
- [Model and Dataset Assets](#model-and-dataset-assets)
- [Supported Models](#supported-models)
- [Core Components](#core-components)
- [Architecture](#architecture)
- [Runtime Memory Controls](#runtime-memory-controls)
- [Checkpoint and Resume](#checkpoint-and-resume)
- [Energy-Aware Throttling](#energy-aware-throttling)
- [Evaluation](#evaluation)
- [Benchmarks](#benchmarks)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

---

## Installation & Build

### Prerequisites

- **Compiler**: C++17 or later
- **Build System**: CMake ≥ 3.16 for the model examples
- **Threading**: pthreads
- **Python helpers**: Python 3.10+ with `transformers` and `sentencepiece` for dataset preparation and tokenizer checks
- **BLAS** (optional): Apple Accelerate, OpenBLAS, or Intel MKL for accelerated matrix operations

### Build Instructions

```bash
cmake -S operator -B operator/build -DUSE_BLAS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build operator/build -j4
ctest --test-dir operator/build --output-on-failure
cmake --install operator/build --prefix /tmp/mobilefinetuner-install
```

**Build Outputs:**
- `liboperators.a` - Core framework library
- self-contained operator tests such as `test_qkt_softmax_grad`, `test_repeat_kv_softmax_grad`, `test_lora_roundtrip`

The default `operator/` build produces the reusable library and unit tests.
Model-specific training/eval CLIs are examples, built from directories under
`examples/`, such as `examples/gpt2_small_lora_finetune/`,
`examples/gpt2_medium_lora_finetune/`, `examples/gemma_3_270m_lora_finetune/`,
`examples/gemma_3_1b_pt_lora_finetune/`, and
`examples/qwen_lora_finetune/`.

The install step exports CMake packages. New downstream projects should use the
`MobileFineTuner` package name:

```cmake
find_package(MobileFineTuner REQUIRED)
target_link_libraries(your_target PRIVATE MobileFineTuner::operators)
```

Use the stable umbrella header in new applications:

```cpp
#include "mobile_finetuner/mobile_finetuner.h"
```

See [docs/PUBLIC_API.md](docs/PUBLIC_API.md) for the API reference.

The legacy package name is still available for existing consumers:
`find_package(Operators REQUIRED)` and `Operators::operators`.

### Android SDK / AAR

MobileFineTuner also provides an Android Library module for app integration:

```bash
bash scripts/android/build_mft_sdk_aar.sh
```

This produces `android-visualizer/mft-sdk/build/outputs/aar/mft-sdk-release.aar`.
The AAR packages the Java API and native JNI bridge, while model weights and
datasets remain external runtime assets. See [docs/ANDROID_SDK.md](docs/ANDROID_SDK.md)
for the Android SDK contract.

For consumer-style integration, publish the SDK to a local Maven repository:

```bash
bash scripts/android/publish_mft_sdk_local.sh
```

The standalone sample consumer app is available at `android-visualizer/sdk-sample`.

---

## Quick Start

### 1. Prepare Data and Model

Prepare local HuggingFace-style model snapshots and datasets, then pass their directories to the training scripts or C++ API.

Use shared asset roots for reproducible local runs:

```bash
export MFT_MODEL_ROOT=/path/to/mft-models
export MFT_DATA_ROOT=/path/to/mft-data
```

Expected layout:

```text
$MFT_MODEL_ROOT/
  gpt2/
  gpt2-medium/
  gemma-3-270m/
  gemma-3-1b-pt/
  Qwen2.5-0.5B/
  Qwen3-0.6B/
  Qwen3.5-0.8B/

$MFT_DATA_ROOT/
  wikitext2/wikitext-2-raw/
  mmlu/data/
```

Each model directory is a HuggingFace-style snapshot containing `config.json`,
tokenizer files, and either `model.safetensors` or a HuggingFace sharded
SafeTensors layout with `model.safetensors.index.json`. Per-model overrides such
as `QWEN_MODEL_DIR`, `GPT2_SMALL_MODEL_DIR`, and `GEMMA_270M_MODEL_DIR` are also
supported.

To verify what this checkout will use on your machine:

```bash
bash scripts/check_local_assets.sh
```

See [docs/MODEL_ASSETS.md](docs/MODEL_ASSETS.md) for exact file requirements
and download examples.

### 2. Validate the Five Training Entrypoints

Build the five training examples in Release mode with BLAS:

```bash
for example in gpt2_small_lora_finetune gpt2_medium_lora_finetune \
  gemma_3_270m_lora_finetune gemma_3_1b_pt_lora_finetune qwen_lora_finetune; do
  cmake -S "examples/$example" -B "examples/$example/build" \
    -DCMAKE_BUILD_TYPE=Release -DUSE_BLAS=ON
  cmake --build "examples/$example/build" -j4
done
```

Run the repo-level smoke suite before using real assets:

```bash
bash scripts/run_training_smoke.sh
```

This performs a two-step synthetic training pass for GPT-2 small, GPT-2 medium, Gemma 270M, Gemma 1B-PT, and Qwen.

To run a one-step real-asset sanity pass across the five training entrypoints:

```bash
bash scripts/run_training_real_assets.sh
```

To verify that C++ tokenization matches HuggingFace token IDs for local
tokenizer snapshots:

```bash
python3 scripts/generate_tokenizer_hf_golden_fixtures.py
MFT_TOKENIZER_GOLDEN_JSONL=runs/tokenizer_golden/hf_tokenizer_golden.jsonl \
  ctest --test-dir operator/build --output-on-failure -R TokenizerHFGolden
```

See [docs/MODEL_ASSETS.md](docs/MODEL_ASSETS.md) for the tokenizer alignment
asset contract.

### 3. Use the Unified C++ API

Use the Auto API for shared model loading and LoRA training:

```cpp
#include "mobile_finetuner/mobile_finetuner.h"

auto tokenizer = ops::TokenizerFactory::from_pretrained(model_dir);
auto model = ops::AutoModelForCausalLM::from_pretrained(model_dir);
model->init_lora(ops::AutoLoraConfig::attention_qkvo());

ops::AutoTrainerConfig trainer_cfg;
trainer_cfg.learning_rate = 2e-4f;
ops::AutoTrainer trainer(*model, trainer_cfg);
auto step = trainer.train_step(input_ids, attention_mask, labels);
```

The lower-level GPT-2, Gemma, and Qwen graph classes remain available for
alignment debugging and model-specific experiment runners.

### 4. Run LoRA Fine-Tuning

#### WikiText-2 LoRA
- **GPT-2 Small (124M):**
  ```bash
  (
    cd examples/gpt2_small_lora_finetune &&
    TRAIN_MODE=wt2 STEPS=200 BATCH_SIZE=4 GRAD_ACCUM_STEPS=2 ./run_train.sh
  )
  ```
- **GPT-2 Medium (355M):**
  ```bash
  (
    cd examples/gpt2_medium_lora_finetune &&
    TRAIN_MODE=wt2 STEPS=200 BATCH_SIZE=2 GRAD_ACCUM_STEPS=2 ./run_train.sh
  )
  ```
- **Gemma 270M:**
  ```bash
  (
    cd examples/gemma_3_270m_lora_finetune &&
    TRAIN_MODE=wt2 STEPS=200 BATCH_SIZE=4 GRAD_ACCUM_STEPS=1 ./run_train.sh
  )
  ```
- **Gemma 1B-PT:**
  ```bash
  (
    cd examples/gemma_3_1b_pt_lora_finetune &&
    TRAIN_MODE=wt2 STEPS=200 BATCH_SIZE=2 GRAD_ACCUM_STEPS=2 ./run_train.sh
  )
  ```
- **Qwen2.5-0.5B:**
  ```bash
  (
    cd examples/qwen_lora_finetune &&
    MAX_STEPS=200 BATCH_SIZE=1 GRAD_ACCUM_STEPS=1 ./run_wikitext.sh
  )
  ```

#### MMLU LoRA

GPT-2 and Gemma consume masked JSONL prepared by `run_prepare_data.sh`. Qwen's MMLU entrypoint reads CSV files under `data/mmlu/data` directly.

- **GPT-2 Small / Medium:**
  ```bash
  (
    cd examples/gpt2_small_lora_finetune &&
    bash ./run_prepare_data.sh &&
    TRAIN_MODE=mmlu STEPS=200 ./run_train.sh
  )
  (
    cd examples/gpt2_medium_lora_finetune &&
    bash ./run_prepare_data.sh &&
    TRAIN_MODE=mmlu STEPS=200 ./run_train.sh
  )
  ```
- **Gemma 270M / 1B-PT:**
  ```bash
  (
    cd examples/gemma_3_270m_lora_finetune &&
    bash ./run_prepare_data.sh &&
    TRAIN_MODE=mmlu STEPS=200 ./run_train.sh
  )
  (
    cd examples/gemma_3_1b_pt_lora_finetune &&
    bash ./run_prepare_data.sh &&
    TRAIN_MODE=mmlu STEPS=200 ./run_train.sh
  )
  ```
- **Qwen2.5-0.5B:**
  ```bash
  (
    cd examples/qwen_lora_finetune &&
    MAX_STEPS=150 BATCH_SIZE=8 ./run_mmlu.sh
  )
  ```

#### GPT-2 Small Full Fine-Tune (WikiText-2)
```bash
export GPT2_SMALL_MODEL_DIR=$MFT_MODEL_ROOT/gpt2
export WT2_DATA_DIR=$MFT_DATA_ROOT/wikitext2/wikitext-2-raw

cmake -S examples/gpt2_small_lora_finetune -B examples/gpt2_small_lora_finetune/build
cmake --build examples/gpt2_small_lora_finetune/build --target train_full -j4
mkdir -p runs
examples/gpt2_small_lora_finetune/build/train_full \
  --data_dir "$WT2_DATA_DIR" \
  --pretrained_dir "$GPT2_SMALL_MODEL_DIR" \
  --output_path runs/gpt2_small_full_ft.safetensors \
  --epochs 1 --batch_size 4 --grad_accum_steps 2 --seq_len 128 \
  --lr 1e-4 --warmup_steps 100
```

### 5. Train Qwen3 and Qwen3.5 Text Models

The existing Qwen C++ entrypoints also accept Qwen3-0.6B and the Qwen3.5-0.8B text backbone. Select the local snapshot with `--model_dir`; model configuration determines the decoder and projection shapes. Pass extended training options directly to the compiled binary.

```bash
export QWEN_MODEL_DIR="$MFT_MODEL_ROOT/Qwen3-0.6B"
# Use "$MFT_MODEL_ROOT/Qwen3.5-0.8B" for the Qwen3.5 text backbone.
cmake -S examples/qwen_lora_finetune -B examples/qwen_lora_finetune/build \
  -DCMAKE_BUILD_TYPE=Release -DUSE_BLAS=ON
cmake --build examples/qwen_lora_finetune/build -j4

examples/qwen_lora_finetune/build/train_wikitext \
  --model_dir "$QWEN_MODEL_DIR" \
  --data_dir "$MFT_DATA_ROOT/wikitext2/wikitext-2-raw" \
  --seq_len 32 --batch_size 1 --max_steps 3 \
  --lora_r 8 --lora_alpha 16 --lora_dropout 0 \
  --lora_targets q_proj,k_proj,v_proj,o_proj \
  --output_dir runs/qwen_adapter
```

Both Qwen training frontends accept `--lora_targets` and `--resume_from`. Standard adapters are written as `adapter_config.json` and `adapter_model.safetensors`, alongside the legacy binary export. `--resume_from` reloads adapter weights/configuration with a fresh optimizer. Use the dedicated [full-state resume workflow](#checkpoint-and-resume) when optimizer, sampler, and schedule continuity are required.

See [Qwen text model support](docs/QWEN_DENSE_SUPPORT.md) for exact targets, adapter interoperability, and supported configuration variants.

## Model and Dataset Assets

The project components are:

- `operator/` provides the reusable C++ training core.
- model app directories provide example CLIs for GPT-2, Gemma, and Qwen.
- pretrained weights, datasets, run logs, and adapters are stored as runtime assets.

Resolution order for maintained scripts is:

1. explicit per-model/data environment variables, for example
   `QWEN_MODEL_DIR` or `QWEN_DATA_DIR`;
2. shared roots `MFT_MODEL_ROOT` and `MFT_DATA_ROOT`;
3. the repo-local fallback directories such as
   `examples/qwen_lora_finetune/pretrained/` and `data/wikitext2/wikitext-2-raw/`.

Use the repository-local fallback directories for local experiments, or set explicit asset roots for another machine. Inspect the resolved paths with:

```bash
bash scripts/check_local_assets.sh
```

Detailed layout and download examples are documented in
[docs/MODEL_ASSETS.md](docs/MODEL_ASSETS.md).

---

## Supported Models

### GPT-2 Family
- **GPT-2 Small**: 124M parameters, 12 layers, 768 hidden dimensions
- **GPT-2 Medium**: 355M parameters, 24 layers, 1024 hidden dimensions
- **GPT-2 Full FT (Small)**: full fine-tuning path for end-to-end reference

### Gemma Family (Google)
- **Gemma-3 270M**: Compact decoder-only transformer with Grouped Query Attention (GQA)
- **Gemma-3 1B-PT**: 26 layers, 1152 hidden dimensions

### Qwen Family (Alibaba)
- **Qwen2.5-0.5B**: Lightweight decoder-only transformer with rotary embeddings and Grouped Query Attention (GQA)

- **Qwen3-0.6B**: Dense text decoder with independent attention head dimensions and Q/K normalization.
- **Qwen3.5-0.8B (text backbone)**: Hybrid decoder combining Gated DeltaNet and gated full-attention layers.

The Qwen loader reads `qwen2`, `qwen3`, `qwen3_5_text`, and the text configuration inside a `qwen3_5` snapshot. It handles shared or separate output heads and derives LoRA target shapes from the model layers. Qwen3.5 uses full-sequence text LoRA with Gated DeltaNet and gated full-attention layers.

See the [model and optimization support matrix](docs/MODEL_SUPPORT.md) for model interfaces and optimization switches. Configure advanced controls through the C++ model APIs and native training CLIs.

### Adding New Models

MobileFineTuner follows the same high-level split used by PyTorch/Transformers:

- `ModelRegistry::inspect_pretrained(model_dir)` reads `config.json` and
  identifies the supported model family, assets, tied-embedding behavior, and
  default LoRA targets.
- `TokenizerFactory::from_pretrained(model_dir)` returns the correct
  model-specific tokenizer behind one `ops::Tokenizer` interface.
- `AutoModelForCausalLM::from_pretrained(model_dir)` constructs the supported
  GPT-2, Gemma, or Qwen graph and loads SafeTensors with correct layout defaults.
- `AutoTrainer` provides a shared one-step causal-LM LoRA training core.
- model graph classes under `finetune_ops/graph/` implement the architecture
  math and HuggingFace weight-name mapping.
- LoRA injection targets named attention and MLP modules.

GPT-2, Gemma, and Qwen retain their model-specific tokenizer algorithms and vocabularies behind one application interface.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the extension contract.

---

## Core Components

### Tensor & Autograd Engine

**Custom Tensor Implementation:**
- Pooled memory allocation for reduced malloc overhead
- Automatic gradient tracking with topological sort-based backward pass
- Reference-counted tensor objects with explicit shape, dtype, and gradient tracking

```cpp
#include "mobile_finetuner/mobile_finetuner.h"

int main() {
    auto x = ops::randn({2, 4});
    auto weight = ops::randn({4, 2});
    weight->set_requires_grad(true);
    auto target = ops::zeros({2, 2});
    auto loss = ops::mse_loss(ops::linear(x, weight), target);
    loss->backward();
}
```

### Model Graphs

**GPT-2 Architecture:**
- Transformer decoder with fused QKV attention
- Causal attention masking for autoregressive generation
- Layer normalization and residual connections

**Gemma Architecture:**
- Grouped Query Attention (GQA) for reduced memory footprint
- RoPE (Rotary Position Embedding) for positional encoding
- GeGLU activation in feed-forward layers

### LoRA Injection

Parameter-Efficient Fine-Tuning (PEFT) via Low-Rank Adaptation:
- Inject trainable low-rank matrices into attention and MLP layers
- Freeze base model parameters to reduce memory and computation
- SafeTensors adapter persistence with model-specific contracts; standard PEFT two-file adapters for Qwen

```text
LoRA injection targets
GPT-2:  Attn QKV + Attn Proj
Gemma:  Q/K/V/O projections + Gate/Up/Down MLP projections
```

Qwen uses exact module suffixes and supports standard PEFT adapter import/export. Qwen2/3 targets include attention and MLP projections; Qwen3.5 also has architecture-specific mixer projections. See [Qwen adapter contracts](docs/QWEN_DENSE_SUPPORT.md) for the accepted target set and file layout.

### SafeTensors I/O

Fast and safe tensor serialization:
- Load pretrained weights from HuggingFace format
- Automatic key mapping for model compatibility
- Optional transpose for linear layer weights
- Save LoRA adapters; Qwen supports standard PEFT import/export, while GPT-2/Gemma retain their MF adapter contracts

---

## Architecture

The reusable library loads HuggingFace-style model snapshots through a shared discovery API:

```cpp
#include "mobile_finetuner/mobile_finetuner.h"

auto spec = ops::ModelRegistry::inspect_pretrained(model_dir);
auto tokenizer = ops::TokenizerFactory::from_pretrained(model_dir);
auto model = ops::AutoModelForCausalLM::from_pretrained(model_dir);
```

`spec.family` selects the graph implementation, `tokenizer` owns the
model-specific tokenization algorithm, and `AutoModelForCausalLM` maps external
checkpoint keys into the selected graph. `AutoTrainer` provides the shared
native C++ one-step LoRA training core. Concrete graph classes remain public for
specialized diagnostics and model-specific experiments.

Detailed design and extension rules are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Runtime Memory Controls

Qwen/Gemma provide **frozen parameter disk offload, activation checkpointing, and trainable streaming attention** for CPU FP32 training. Enable each control through the model API or its training CLI. See [Memory optimizations](docs/MEMORY_OPTIMIZATIONS.md) for configuration.

Both Qwen dataset frontends share execution controls. Qwen3.5 checkpointing and frozen FP32 offload cover complete decoder blocks, including both mixer types; streamed attention affects its full-attention layers. The [model support matrix](docs/MODEL_SUPPORT.md) lists the attention and weight-storage options for each model.

Runtime memory controls include:

- model weights and datasets are loaded from runtime asset paths;
- SafeTensors loading supports HuggingFace single-file and sharded checkpoints;
- the training CLIs expose batch size, sequence length, step count, learning
  rate, and gradient accumulation as runtime knobs;
- the core tensor runtime can use the step arena allocator for selected
  workloads through `-DUSE_ARENA_ALLOCATOR=ON`;
- Android helper scripts can sample RSS and process telemetry during native
  training runs.

### Q8_0 Quantized Base Weights

The frozen LoRA base weights can be stored as 8-bit blocks instead of fp32.
For GPT-2 small, Q8_0 stores the 48 linear layers in 86.1 MiB, compared with 324.0 MiB in FP32, and produces a 236.8 MiB checkpoint. See [quantization results](docs/quantization/RESULTS.md).

```bash
mkdir -p runs
GPT2_TRAIN=(examples/gpt2_small_lora_finetune/build/train
  --pretrained_dir "$MFT_MODEL_ROOT/gpt2"
  --data_dir "$MFT_DATA_ROOT/wikitext2/wikitext-2-raw"
  --steps 1 --seq_len 32 --batch_size 1)

"${GPT2_TRAIN[@]}" --quantize q8_0 --lora_out runs/gpt2_q8.safetensors
"${GPT2_TRAIN[@]}" --quantize q8_0 --save_quantized runs/gpt2-small.q8 \
  --lora_out runs/gpt2_q8_export.safetensors
"${GPT2_TRAIN[@]}" --load_quantized runs/gpt2-small.q8 \
  --lora_out runs/gpt2_q8_reload.safetensors
```

See [docs/quantization/README.md](docs/quantization/README.md) for the file format and usage.

The GPT-2 small CLI supports Q8_0 quantization, checkpoint export, and direct reload. Qwen also provides native F16/BF16 frozen-matrix storage, with FP32 LoRA parameters and gradients.

### Gradient Accumulation

Divide large batches into micro-batches to reduce activation memory:

```bash
mkdir -p runs
examples/gpt2_small_lora_finetune/build/train \
  --pretrained_dir "$MFT_MODEL_ROOT/gpt2" \
  --data_dir "$MFT_DATA_ROOT/wikitext2/wikitext-2-raw" \
  --steps 1 --seq_len 32 --batch_size 2 --grad_accum_steps 4 \
  --lora_out runs/gpt2_accum.safetensors
```

Result: Each forward/backward pass processes 2 samples; four passes give an effective batch of `batch_size * grad_accum_steps = 8` samples per full optimizer update.

---

## Checkpoint and Resume

The dedicated `examples/checkpoint_resume/` runtime provides full-state continuation for Qwen/Gemma frozen-backbone LoRA. It saves LoRA parameters, Adam/AdamW state, scheduler configuration, sampler position/RNG, progress, and committed metrics at completed optimizer-update boundaries. Checkpoint metadata references the frozen model and dataset assets.

Build the resume executables:

```bash
cmake -S examples/checkpoint_resume -B examples/checkpoint_resume/build-final \
  -DCMAKE_BUILD_TYPE=Release -DUSE_BLAS=ON -DBUILD_TESTS=ON
cmake --build examples/checkpoint_resume/build-final -j4
```

They are named `mft_qwen_resume` and `mft_gemma_resume`. The following local example generates a tiny random Qwen model and tokenized data, saves after update 2, and resumes to update 10 with a physical micro-batch cap of 3. Use a fresh run directory each time.

```bash
python3 examples/checkpoint_resume/tools/make_android_fixture.py
TINY_QWEN="$PWD/examples/checkpoint_resume/android/app/src/main/assets/tiny_qwen"
RESUME_RUN="$PWD/runs/readme-resume-$(date +%Y%m%d-%H%M%S)"

examples/checkpoint_resume/build-final/mft_qwen_resume \
  --model_dir "$TINY_QWEN/model" \
  --jsonl_train "$TINY_QWEN/train.jsonl" --jsonl_valid "$TINY_QWEN/valid.jsonl" \
  --steps 10 --batch 8 --seq_len 16 --lora_r 2 --lora_dropout 0 \
  --lr 0.0002 --lr_scheduler cosine --warmup_steps 1 --shuffle \
  --run_dir "$RESUME_RUN" --checkpoint_every_updates 1 --suspend_after_updates 2

python3 examples/checkpoint_resume/tools/resume_control.py status "$RESUME_RUN"
python3 examples/checkpoint_resume/tools/resume_control.py resume "$RESUME_RUN" \
  --resume_microbatch 3 --suspend_after_updates 0
```

For an ongoing task, run `python3 examples/checkpoint_resume/tools/resume_control.py suspend "$RESUME_RUN"` in a second terminal. The trainer acknowledges `SUSPENDED` at an optimizer-update boundary and exits. `--resume_state RUN` restores the full saved training state; `--resume_from` reloads adapter weights with a fresh optimizer. See the [checkpoint/resume guide](examples/checkpoint_resume/README.md) for pretrained Qwen/Gemma runs.

### Elastic Physical Micro-Batches

On resume, `--resume_microbatch` can reduce the physical batch cap while retaining the original effective batch and update schedule, including non-divisor subdivisions. For an original batch of 8 and accumulation 1, physical caps 8, 5, and 3 execute as `8`, `5+3`, and `3+3+2` respectively.

### Android Training Controls

The Android controller provides pause, immediate resource release, a focus window, memory-pressure admission, and CPU-contention controls through `mft_qwen_resume` and `mft_gemma_resume`. These executables run CPU FP32 LoRA with zero dropout and restore the saved configuration, assets, and thread settings.

Recovery restores the latest valid committed checkpoint and replays subsequent work. See [Android continuity](examples/checkpoint_resume/ANDROID_CONTINUITY.md) for app setup and training controls.

---

## Energy-Aware Throttling

The public `ops::energy::PowerMonitor` calculates idle time between optimizer updates from an explicit schedule or application-supplied battery and temperature readings. The training loop applies the requested delay.

Qwen `train_wikitext` exposes scheduled delays through `--pm_schedule`, for example:

```bash
examples/qwen_lora_finetune/build/train_wikitext \
  --model_dir "$MFT_MODEL_ROOT/Qwen2.5-0.5B" \
  --data_dir "$MFT_DATA_ROOT/wikitext2/wikitext-2-raw" \
  --seq_len 32 --batch_size 1 --max_steps 3 \
  --lora_r 8 --lora_alpha 16 --lora_dropout 0 \
  --lora_targets q_proj,k_proj,v_proj,o_proj \
  --output_dir runs/qwen-scheduled \
  --pm_schedule '0-3:100,4-7:0,8-:200'
```

The schedule sets delays after zero-based optimizer updates. See [Energy-Aware Throttling](docs/ENERGY_SCHEDULER.md) for the API and timing details.

---

## Evaluation

### Perplexity (WikiText-2)

Measure language modeling quality:
```bash
cmake -S examples/gpt2_small_lora_finetune -B examples/gpt2_small_lora_finetune/build
cmake --build examples/gpt2_small_lora_finetune/build --target eval_ppl -j
examples/gpt2_small_lora_finetune/build/eval_ppl \
  --data_root "$MFT_DATA_ROOT/wikitext2/wikitext-2-raw" \
  --pretrained_dir "$MFT_MODEL_ROOT/gpt2" \
  --lora_path examples/gpt2_small_lora_finetune/outputs/lora_final.safetensors \
  --lora_merge 1
```

### MMLU Benchmark

Multi-task language understanding. The evaluation CLIs read CSV columns named `subject,question,A,B,C,D,answer`. Create an evaluation view from the original six-column MMLU CSV files, preserving every question and its order, with embedded line breaks converted to spaces:

```bash
export MMLU_ROOT="$PWD/runs/mmlu_eval"
python3 - <<'PYCSV'
import csv
import os
from pathlib import Path

source = Path(os.environ["MFT_DATA_ROOT"]) / "mmlu/data"
target = Path(os.environ["MMLU_ROOT"])
for split in ("dev", "val", "test"):
    for path in sorted((source / split).glob("*.csv")):
        output = target / split / path.name
        output.parent.mkdir(parents=True, exist_ok=True)
        subject = path.stem.removesuffix("_" + split)
        with path.open(newline="", encoding="utf-8") as src, \
                output.open("w", newline="", encoding="utf-8") as dst:
            writer = csv.writer(dst)
            writer.writerow(["subject", "question", "A", "B", "C", "D", "answer"])
            for row in csv.reader(src):
                if row:
                    writer.writerow([subject, *(cell.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ") for cell in row)])
PYCSV


(
  cd examples/gpt2_small_lora_finetune &&
  bash ./run_eval.sh
)
(
  cd examples/gpt2_medium_lora_finetune &&
  bash ./run_eval.sh
)
(
  cd examples/gemma_3_270m_lora_finetune &&
  bash ./run_eval.sh
)
(
  cd examples/gemma_3_1b_pt_lora_finetune &&
  bash ./run_eval.sh
)

# Direct GPT-2 eval binary invocation
examples/gpt2_small_lora_finetune/build/eval_mmlu \
  --mmlu_root "$MMLU_ROOT" \
  --split dev \
  --pretrained_dir "$MFT_MODEL_ROOT/gpt2" \
  --lora_path examples/gpt2_small_lora_finetune/outputs/lora_final.safetensors \
  --lora_merge 1 \
  --fewshot 0
```

The GPT-2/Gemma MMLU evaluators score the A/B/C/D answer tokens. Use `SPLIT` and `FEWSHOT` to select the evaluation split and number of prompt examples. The preparation scripts convert CSV questions into masked training JSONL.

---

## Benchmarks

Run synthetic training, real-asset training, and Android profiling with the repository helpers:

```bash
bash scripts/run_training_smoke.sh
bash scripts/run_training_real_assets.sh
bash scripts/android/run_qwen_qnli_native_phone.sh
```

For Android runs, pair the native training command with
`scripts/android/adb_resource_monitor.sh` to collect RSS and system telemetry.
Store generated logs, adapters, plots, and spreadsheets under `runs/` or an
external artifact directory; these paths are intentionally ignored by Git.

---

## Project Structure

```
MobileFineTuner/
├── operator/                           # Core C++ framework
│   ├── finetune_ops/
│   │   ├── core/                       # Tensor, autograd, memory manager
│   │   ├── graph/                      # GPT-2, Gemma, Qwen graphs
│   │   ├── nn/                         # LoRA layers
│   │   ├── optim/                      # Optimizers and trainers
│   │   └── data/                       # WikiText-2, MMLU dataset loaders/tokenizers
│   ├── include/mobile_finetuner/       # Stable public umbrella header
│   ├── cmake/                          # CMake package config templates
│   └── CMakeLists.txt
├── examples/                           # Runnable model-specific applications
│   ├── common/                         # Shared example-only evaluation helpers
│   ├── gpt2_small_lora_finetune/       # GPT-2 Small LoRA + full FT
│   ├── gpt2_medium_lora_finetune/      # GPT-2 Medium LoRA
│   ├── gemma_3_270m_lora_finetune/     # Gemma 270M LoRA
│   ├── gemma_3_1b_pt_lora_finetune/    # Gemma 1B-PT LoRA
│   ├── qwen_lora_finetune/             # Qwen2.5, Qwen3, Qwen3.5 text LoRA
│   └── checkpoint_resume/              # Full-state continuation and Android controller
├── scripts/                            # Automation and orchestration
│   ├── android/                        # Native Android build/run helpers
│   ├── lib/                            # Shared shell helpers
│   ├── run_training_smoke.sh
│   └── run_training_real_assets.sh
└── README.md
```

---

## Contributing

We welcome contributions from the community! Areas of interest include:

- **New Model Architectures**: Llama, Mistral, Qwen, etc.
- **Mobile Platform Support**: iOS Metal acceleration, Android NNAPI integration
- **Optimization Techniques**: FlashAttention, quantization (INT8/INT4), model pruning
- **Federated Learning**: Distributed training protocols for privacy-preserving aggregation
- **Benchmarking**: Real-world mobile device experiments and profiling

### Development Workflow

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

### Code Style

- C++: Follow Google C++ Style Guide
- Python: Follow PEP 8 with Black formatter
- Documentation: Add inline comments for complex logic, update README for new features

---

## Contact

**Authors:**
- Jiaxiang Geng (Duke Kunshan University, The University of Hong Kong)
- Lunyu Zhao (Duke Kunshan University)
- Yiyi Lu (Duke Kunshan University)
- Bing Luo (Duke Kunshan University)

**Email:** {jg645, lz269, yl996, bl291}@duke.edu

---

## Acknowledgments

We thank the open-source community for foundational tools and datasets:
- HuggingFace Transformers for model implementations and pretrained weights
- Microsoft DeepSpeed for ZeRO optimizer inspiration
- WikiText-2 and MMLU benchmark creators
- Apple and Google for mobile hardware access and development tools

---

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.


---

**Built with passion for privacy-preserving mobile AI**

<br>

<div align="center">
  <img src="logo.jpg" alt="Duke University & Duke Kunshan University" width="250"/>
</div>

