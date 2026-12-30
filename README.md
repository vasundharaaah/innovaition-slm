# Our solution

Model: Qwen3-1.7B fine-tuned with LoRA (rank 16).
Data: 8,000 official puzzles (seed 0) and 2,000 generated ranking puzzles.
Training: 1 epoch, learning rate 2e-4, batch 2 x 8 accumulation, FP16,
625 steps on a Kaggle Tesla T4.

## How to reproduce
1. Run generate_data.py to create the puzzles.
2. On Kaggle, attach the starter kit, the puzzles and Qwen3-1.7B.
3. Run train_notebook.ipynb (it removes the old torchao package first).

## Inference
Download the weights into weights/ (base/ and adapter/), then run:

```
pip install -r requirements.txt
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```

## Weights
Link: https://kaggle.com/datasets/7eea69005f0e4647849cab3a4d8e0be65c2fddc819ea98d6816914089d2b9ff1

Parameters: 1720574976

SHA-256:

```
base/model-00001-of-00002.safetensors
169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5

base/model-00002-of-00002.safetensors
912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9

adapter/adapter_model.safetensors
204ec5b93e43e8c3f11a661c0acba909d5c08c146778c0ae4e33548aed9f9f6d
```

---
# Small Brain, Big Reasoning: starter kit

Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad · Epoch, IITH. The problem statement (PS) is binding.

## Files

| File | Purpose |
|---|---|
| `data/train.jsonl` | 50,000 puzzles with answers and step-by-step solutions |
| `data/dev.jsonl` | 1,000 labelled puzzles for local evaluation |
| `data/dev_unlabeled.jsonl` | 1,000 puzzles in the hidden-test format (`id`, `question`) |
| `solve.py` | Inference script in the required submission format |
| `train_sft.py` | Baseline LoRA fine-tuning; also writes the required `logs/` folder |
| `evaluate.py` | Official scorer |
| `validate.py` | Checks your output files before submission |
| `quickstart.ipynb` | End-to-end baseline on Kaggle, about 30 minutes |

Each puzzle has these fields: `id`, `family`, `difficulty` (1-3), `answer_type`, `question`, `answer` and `solution`.

## Quickstart (Kaggle)
1. Upload this zip as a private Kaggle dataset.
2. Create a notebook with a GPU accelerator.
3. Attach your kit dataset and the model **Qwen 3 → transformers → 1.7b**.
4. Import and run `quickstart.ipynb`.

## Commands
```bash
python train_sft.py --model Qwen/Qwen3-1.7B --train data/train.jsonl --out runs/sft --n 8000
python solve.py --input data/dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/   # weights/base, weights/adapter
python evaluate.py out/predictions.csv data/dev.jsonl --details      # score on labelled puzzles
python validate.py out/predictions.csv data/dev_unlabeled.jsonl out/generations.jsonl
```

## Notes
- **Answer extraction:** the answer is read from the last `ANSWER:` line of the model output. Put only the answer on that line.
- **Score:** seen^0.3 × harder^0.3 × unseen^0.4, with accuracy averaged over puzzle families within each split.
- **Baseline objective** (Qwen3-1.7B, on a set built like the hidden test):

  | | Objective |
  |---|---|
  | Zero-shot | 0.245 |
  | LoRA SFT | 0.213 |

  Fine-tuning on this data alone hurts unseen puzzle types.
