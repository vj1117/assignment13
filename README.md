# smolLM2-135M — Training From Scratch

This repository contains a clean PyTorch re-implementation of **SmolLM2-135M**, trained from scratch using a custom GPT-style training loop.

The project includes:

- A **135M parameter** LLM
- **SmolLM2 tokenizer** (`HuggingFaceTB/SmolLM2-135M`)
- GPT-like autoregressive pretraining
- Support for:
  - Step-based training
  - Checkpoint saving
  - Training resumption
  - Live text sampling during training

---

## 📐 Model Architecture

smolLM
├── Embedding (49152 × 576)
├── 30 × LlamaDecoder blocks
│ ├── RopeAttention
│ ├── RMSNorm (pre-attn)
│ ├── MLP (SiLU)
│ └── RMSNorm (pre-mlp)
└── Linear head (576 → 49152)

### Attention layout

- Hidden size: **576**
- Heads: **9**
- KV-heads: **3**
- Head dim: **64**
- Rotary Embeddings (θ = 10000)
- QKV shape:
  - q: 9 × 64 = 576
  - k,v: 3 × 64 = 192

### Parameter Count

Total parameters: 134,515,008 (134.52M)
Trainable parameters: 134,515,008 (134.52M)

---

## 🧠 Tokenizer

The training uses the official **SmolLM2 tokenizer**:

```python
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
tokenizer.save_pretrained("./tokenizer")
Vocabulary size: 49152
Because SmolLM2 uses a SentencePiece unigram tokenizer, its handling of multilingual text and whitespace is excellent.

🚀 Training Procedure
Training uses a step-based loop, not epoch-based.
Features:
•	Train for 5000 steps
•	Live text sampling every 500 steps
•	Save checkpoint every 500 steps
•	Fully stop training
•	Resume training from checkpoint
•	Train for 50 more steps
•	Save a final checkpoint
Single run example:
python train.py \
  --data_path input.txt \
  --tokenizer_path ./tokenizer \
  --steps 5000 \
  --batch_size 4 \
  --block_size 256 \
  --lr 3e-4 \
  --generate_every 500 \
  --save_every 500
Resume later:
python train.py \
  --data_path input.txt \
  --tokenizer_path ./tokenizer \
  --steps 5050 \
  --resume_from ./checkpoints/step_5000.pt \
  --generate_every 50 \
  --save_every 50

📊 Training Logs
Here are real logs from the training:
Loss Curve (selected steps)
Step    Loss
0       406.95
50      36.46
100     25.03
200     13.55
500     7.12
1000    4.17
1500    4.71
2000    2.62
2500    2.78
3000    0.86
3500    1.24
4000    0.50
4500    0.33
4900    0.56
The loss rapidly decreases, showing stable convergence.

✍️ Sample Generations (during training)
Step 500
Hello, my name is.

KING RICHARD II:
I know, sir, sir.
Step 1000
Hello, my name is my husband's death,
To make my brother's life...
Step 2000
Hello, my name is
My born to the purpose.
Step 3500
Hello, my name is here come.

DUKE VINCENTIO:
As in a man, provost, as it is...
Step 4000
Hello, my name iswell.

PETRUCHIO:
Why, is my Kate, I look not with her kind of such beauty...
The model clearly learns structure, Shakespearean dialogue patterns, and punctuation as training progresses.

🔄 Checkpointing & Resuming
Checkpoints created:
step_500.pt
step_1000.pt
step_1500.pt
step_2000.pt
step_2500.pt
step_3000.pt
step_3500.pt
step_4000.pt
step_4500.pt
Final run:
Training complete. Saved: ./checkpoints/final.pt
Resume Example:
Resumed from step 5000
Step 5000 | Loss: 0.9381

📌 Observations
•	The model stabilizes rapidly thanks to RMSNorm + SiLU MLP + Rotary Attention.
•	Even at early steps, the model learns dialog structure.
•	At 3500–4500 steps, the model shows coherent long-range consistency.
•	Training loss dropping below 1.0 indicates strong pattern learning.
•	Generation becomes smoother and more meaningful over time.
