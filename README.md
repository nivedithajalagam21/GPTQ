# GPTQ Quantization Benchmarking Study

## Project Goal

This project studies GPTQ quantization on:
- LLaMA-2-7B
- LLaMA-3-8B

Planned experiments:
- Apply GPTQ at 4-bit and 3-bit precision
- Benchmark perplexity on WikiText-2 and C4
- Measure GPU inference speedup versus full-precision baselines
- Compare GPTQ results against AWQ

## Prerequisites

- CUDA-capable GPU with 16GB+ VRAM
- Python 3.10 or 3.11
- Hugging Face access token (for gated model downloads)

## Model Access

Before downloading models, request access to both gated repositories on Hugging Face:
- [LLaMA-2-7B](https://huggingface.co/meta-llama/Llama-2-7b-hf)
- [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)

Create a Hugging Face token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) with **read** permission, then add it to `.env`:

`HF_TOKEN=hf_...`

## How to Run

Run all commands from the `gptq-project` directory.

### 1) Setup (venv + install)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2) Env check

```powershell
python .\scripts\00_check_env.py
```

### 3) Download model

```powershell
python .\scripts\01_download_model.py --model llama2-7b
```

### 4) Quantize FP16 -> GPTQ-4bit

```powershell
python .\scripts\02_quantize_gptq.py --model-path .\models\llama2-7b --bits 4 --group-size 128 --calib-dataset c4 --n-samples 128 --output-dir .\models\llama2-7b-gptq-4bit
```

### 5) Quantize FP16 -> GPTQ-3bit

```powershell
python .\scripts\02_quantize_gptq.py --model-path .\models\llama2-7b --bits 3 --group-size 128 --calib-dataset c4 --n-samples 128 --output-dir .\models\llama2-7b-gptq-3bit
```

### 6) Quantize FP16 -> AWQ-4bit

```powershell
python .\scripts\05_compare_awq.py --model-path .\models\llama2-7b --output-dir .\models\llama2-7b-awq-4bit
```

### 7) Eval perplexity (fp16, gptq-4bit, gptq-3bit, awq-4bit)

```powershell
python .\scripts\03_eval_perplexity.py --model-path .\models\llama2-7b --backend fp16
python .\scripts\03_eval_perplexity.py --model-path .\models\llama2-7b-gptq-4bit --backend gptq --quantized
python .\scripts\03_eval_perplexity.py --model-path .\models\llama2-7b-gptq-3bit --backend gptq --quantized
python .\scripts\03_eval_perplexity.py --model-path .\models\llama2-7b-awq-4bit --backend awq --quantized
```

### 8) Benchmark speed (fp16, gptq-4bit, gptq-3bit, awq-4bit)

```powershell
python .\scripts\04_benchmark_speed.py --model-path .\models\llama2-7b --backend fp16
python .\scripts\04_benchmark_speed.py --model-path .\models\llama2-7b-gptq-4bit --backend gptq --quantized
python .\scripts\04_benchmark_speed.py --model-path .\models\llama2-7b-gptq-3bit --backend gptq --quantized
python .\scripts\04_benchmark_speed.py --model-path .\models\llama2-7b-awq-4bit --backend awq --quantized
```

### 9) Open the analysis notebook

```powershell
jupyter notebook .\notebooks\analysis.ipynb
```

## Troubleshooting

- **Torch not compiled with CUDA enabled**
  - Reinstall PyTorch from the CUDA 12.1 index URL:
  - `pip install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`
- **gptqmodel build failures**
  - Install Visual Studio Build Tools 2022 with the C++ build workload, then retry `pip install -r requirements.txt`.
- **OOM during quantization**
  - Reduce `--n-samples`, reduce calibration `seq_len`, or quantize in smaller/layer-by-layer chunks.
- **Repo is gated**
  - Request access on Hugging Face for the LLaMA repo and verify your token has `read` scope in `.env`.
- **Slow C4 streaming**
  - Point the datasets cache to a fast SSD path:
  - `setx HF_DATASETS_CACHE "D:\hf_cache"`

## Report (Turn-In Template)

### Abstract

- Briefly state objective, methods (FP16 vs GPTQ vs AWQ), and key findings.

### Setup

- Hardware (GPU, VRAM), software (Windows, Python, CUDA, package versions), and model/dataset choices.

### Results

- Include tables and plots exported from `notebooks/analysis.ipynb`.

### Analysis

- Discuss accuracy-speed-size trade-offs and method comparisons.

### Limitations

- Note dataset scope, hardware constraints, and any reproducibility caveats.

### Conclusion

- Final recommendation and when to choose FP16, GPTQ, or AWQ.

## Results (Placeholder)

### Perplexity Results

| Model | Quant Method | Bit Width | WikiText-2 PPL | C4 PPL |
|---|---|---:|---:|---:|
| _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Inference Speed Results

| Model | Quant Method | Bit Width | Baseline Tokens/s | Quantized Tokens/s | Speedup |
|---|---|---:|---:|---:|---:|
| _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
