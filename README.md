# Tiny LLM from Scratch - Health Fact Generator# Tiny ML LLM from Scratch

A production-ready transformer-based language model trained on 5,000 health facts with intelligent text generation control.This project implements a tiny transformer-based language model trained on machine learning text data.

Use cd "c:\PROJECTS\ML\TINY LLM FROM SCRATCH" ; python generate_clean.py

**[📖 For complete documentation, see README_COMPREHENSIVE.md](README_COMPREHENSIVE.md)**

## Setup

---

1. Create and activate virtual environment:

## 🚀 Quick Start (30 seconds)

````

```bash   virtualenv venv

# 1. Install dependencies   .\venv\Scripts\activate  # on Windows

pip install -r requirements.txt   ```



# 2. Generate health facts2. Install dependencies:

python generate_production.py   ```

```   pip install -r requirements.txt

````

**Output:**

````## Data

PRODUCTION HEALTH FACT GENERATOR

>>> Regular exercise improves cardiovascular health.The model is trained on machine learning texts extracted from PDFs in the Books ML folder, including:

>>> Drinking water helps maintain proper hydration.

>>> Sleep strengthens the immune system function.- LLM Interview Questions

```- LLMs

- Machine learning

---- ML Engineer Roadmap

- ML

## 📊 Performance- NLP

- Pytorch

| Metric | Value | Rating |

|--------|-------|--------|Run `python download_data.py` to extract and prepare the data.

| **Test Loss** | 0.0107 | ⭐⭐⭐⭐⭐ Excellent |

| **Perplexity** | 1.0108 | ⭐⭐⭐⭐⭐ Outstanding |## Training

| **Training Time** | 3-4 min | ⭐⭐⭐⭐⭐ Fast |

| **Model Size** | 4.47M params | ⭐⭐⭐⭐ Compact |Run the training script:



---```

python train.py

## 📁 Key Files```



| File | Purpose |This will:

|------|---------|

| **generate_production.py** ⭐ | Production-ready generation (USE THIS!) |- Train a SentencePiece tokenizer on `data.txt`

| model.py | TinyTransformer architecture |- Train the TinyTransformer model

| train.py | Training pipeline |- Save the model to `checkpoints/tiny_ml_gpt.pt`

| analyze_params.py | Parameter analysis |- Save the config to `checkpoints/model_config.json`

| data.txt | 5,000 health facts training data |

| checkpoints/ | Trained model weights |## Generation



---Run the generation script:



## 🎓 Usage Examples```

python generate.py

### Single Fact Generation```



```pythonThis will generate text starting from a prompt.

from generate_production import generator

## Model Config

fact = generator.generate(

    prompt="Drinking water helps",The `model_config.json` contains:

    max_tokens=25,

    temperature=0.5- vocab_size: 8000

)- context_length: 128

print(fact)  # "Drinking water helps maintain proper hydration levels."- embedding_dim: 256

```- num_heads: 4

- num_layers: 4

### Batch Generation- ffn_hidden_mult: 4

- dropout: 0.1

```python
prompts = ["Exercise improves", "Sleep strengthens", "Vegetables provide"]
facts = generator.generate_batch(prompts, max_tokens=20, temperature=0.5)

for i, fact in enumerate(facts, 1):
    print(f"{i}. {fact}")
````

### Training from Scratch

```bash
python train.py
```

---

## 🏗️ Model Architecture

```
TinyTransformer (4 layers, 4 attention heads)
├── Token Embeddings: 5,000 vocab → 256 dim
├── Positional Embeddings: 128 context → 256 dim
├── 4 Transformer Blocks (256-dim)
│   ├── Self-Attention (4 heads)
│   ├── Feed-Forward (256 → 1024 → 256)
│   └── Residual Connections
└── Output Projection: 256 → 5,000 vocab

Total Parameters: 4,467,848
Training Data: 5,000 facts
Optimizer: AdamW (lr=1e-4)
```

---

## 🎯 Generation Control

The model uses **3-part stopping mechanism** to prevent endless generation:

1. **Sentence-End Detection**: Stops at `.`, `!`, `?`
2. **Token Limit**: Hard max on tokens (default: 25)
3. **Temperature Control**: Randomness control (default: 0.5)

### Temperature Guide

```
0.2 → Very predictable
0.5 → Balanced (RECOMMENDED)
0.8 → More creative
1.0 → Maximum randomness
```

---

## ⚙️ Configuration

**Model Config** (`checkpoints/model_config.json`):

```json
{
  "vocab_size": 5000,
  "context_length": 128,
  "embedding_dim": 256,
  "num_heads": 4,
  "num_layers": 4,
  "ffn_hidden_mult": 4,
  "dropout": 0.1
}
```

**Training Params** (in `train.py`):

- Batch Size: 32
- Epochs: 12 (with early stopping)
- Data Split: 80/10/10 (train/val/test)
- Learning Rate: 1e-4

---

## 🐛 Troubleshooting

| Issue              | Solution                                                                                     |
| ------------------ | -------------------------------------------------------------------------------------------- |
| CUDA not available | Install CUDA PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| Out of memory      | Reduce batch_size in train.py or context_length                                              |
| Nonsense output    | Lower temperature to 0.3-0.4                                                                 |
| Slow generation    | Verify GPU with: `python -c "import torch; print(torch.cuda.is_available())"`                |

---

## 📚 Documentation Files

- **README_COMPREHENSIVE.md** - Full documentation with examples
- **PERFORMANCE_METRICS.md** - Detailed performance analysis
- **GENERATION_CONTROL.md** - Generation parameters guide
- **STOPPING_SOLUTION.md** - How stopping mechanism works
- **CODE_CLEANUP_SUMMARY.md** - Code organization overview

---

## 📊 Dataset

- **Source**: 5,000 health and wellness facts
- **Format**: `data.txt` (one fact per line)
- **Tokenizer**: SentencePiece BPE (5,000 vocab)
- **Location**: `tokenizer/health_tokenizer.model`

---

## 💾 Checkpoints

| File                      | Purpose                                 |
| ------------------------- | --------------------------------------- |
| `tiny_health_gpt_best.pt` | Best model weights (use for generation) |
| `tiny_health_gpt.pt`      | Final model weights                     |
| `model_config.json`       | Model architecture configuration        |

---

## 🎉 Summary

✅ **Fully trained** - Ready to use immediately  
✅ **Excellent performance** - Test Loss 0.0107, Perplexity 1.0108  
✅ **Intelligent stopping** - Stops at sentence boundaries  
✅ **Production-ready** - Class-based interface, batch support  
✅ **Well documented** - Comprehensive documentation  
✅ **Fast training** - 3-4 minutes on consumer GPU

---

## 🚀 Next Steps

1. **Generate facts**: `python generate_production.py`
2. **Read full docs**: Open `README_COMPREHENSIVE.md`
3. **Retrain model**: `python train.py`
4. **Analyze params**: `python analyze_params.py`

---

_Last Updated: October 2025_  
_Model: TinyTransformer v1.0_  
_Status: ⭐⭐⭐⭐⭐ Production Ready_
