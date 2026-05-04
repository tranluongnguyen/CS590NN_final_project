# CS590NN project

## Installation

```bash
pip install \
  torch \
  transformers \
  accelerate \
  datasets \
  sentence-transformers \
  pandas \
  numpy \
  tqdm \
  scikit-learn \
  pyarrow
```

## Generate model outputs

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --condition original \
  --batch_size 4 \
  --max_examples 1000 \
  --out outputs/deepseek_original_1000.jsonl
```

Other conditions: `no_context`, `irrelevant`, `conflicting`

Run Llama as the baseline:

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --condition original \
  --batch_size 4 \
  --max_examples 1000 \
  --out outputs/llama_original_1000.jsonl
```

## Step-support evaluation

```bash
python support_eval.py \
  --input outputs/deepseek_original_1000.jsonl \
  --out outputs/deepseek_original_support_1000.jsonl

python support_eval.py \
  --input outputs/deepseek_irrelevant.jsonl \
  --out outputs/deepseek_irrelevant_support_1000.jsonl

python support_eval.py \
  --input outputs/deepseek_conflicting.jsonl \
  --out outputs/deepseek_conflicting_support_1000.jsonl
```
