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
