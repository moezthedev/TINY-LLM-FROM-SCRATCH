"""
Training Pipeline for Tiny Health LLM

Trains a small transformer model on health facts data. Pipeline includes:
- SentencePiece tokenizer training (BPE, 5000 vocab)
- Data loading and preprocessing
- Model training with early stopping
- Validation and test evaluation with BLEU scoring
- Model checkpointing
"""

import sentencepiece as spm
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import json
import os
from model import TinyTransformer
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# ============================================================================
# TOKENIZER TRAINING
# ============================================================================

spm.SentencePieceTrainer.train(
    input='data.txt',
    model_prefix='tokenizer/health_tokenizer',
    vocab_size=5000,
    model_type='bpe'
)


sp = spm.SentencePieceProcessor()
sp.load('tokenizer/health_tokenizer.model')

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

config = {
    "vocab_size": 5000,          # Tokens in vocabulary
    "context_length": 128,       # Max sequence length
    "embedding_dim": 256,        # Token embedding dimension
    "num_heads": 4,              # Attention heads per layer
    "num_layers": 4,             # Number of transformer blocks
    "ffn_hidden_mult": 4,        # Feed-forward hidden layer multiplier
    "dropout": 0.1               # Dropout rate for regularization
}

class TextDataset(Dataset):
    """
    PyTorch Dataset for tokenized text sequences.
    
    Creates input-target pairs by shifting sequences by one position.
    This enables autoregressive language modeling where the model predicts
    the next token given previous tokens.
    
    Args:
        data: 1D tensor of token IDs
        block_size: Sequence length for each example
    """
    def __init__(self, data, block_size):
        """Initialize dataset with tokenized data and block size."""
        self.data = data
        self.block_size = block_size

    def __len__(self):
        """Return number of sequences in dataset."""
        return len(self.data) - self.block_size

    def __getitem__(self, i):
        """
        Get input-target pair at index i.
        
        Args:
            i: Index in dataset
            
        Returns:
            Tuple of (input_sequence, target_sequence) where target is 
            input shifted right by one position
        """
        x = self.data[i:i+self.block_size]
        y = self.data[i+1:i+self.block_size+1]
        return x, y

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================


with open('data.txt', 'r', encoding='utf-8') as f:
    text = f.read()


tokens = sp.encode(text)
data = torch.tensor(tokens, dtype=torch.long)


n = len(data)
train_data = data[:int(0.8*n)]
val_data = data[int(0.8*n):int(0.9*n)]
test_data = data[int(0.9*n):]


train_ds = TextDataset(train_data, config["context_length"])
val_ds = TextDataset(val_data, config["context_length"])
test_ds = TextDataset(test_data, config["context_length"])

loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

# ============================================================================
# MODEL INITIALIZATION
# ============================================================================


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")


model = TinyTransformer(config)
model.to(device)

# Count and log total parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params}")
config["num_parameters"] = total_params

# Initialize optimizer (AdamW with low learning rate for stability)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
# ============================================================================
# TRAINING LOOP WITH EARLY STOPPING
# ============================================================================

best_val_loss = float('inf')
patience = 3                    # Stop if validation loss doesn't improve for 3 epochs
patience_counter = 0
num_epochs = 12

for epoch in range(num_epochs):
    # ========== TRAINING PHASE ==========
    model.train()
    for x, y in tqdm(loader, desc=f"Epoch {epoch}/{num_epochs}"):
        # Forward pass through model
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # ========== VALIDATION PHASE ==========
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    
   
    print(f"Epoch {epoch}, Train Loss: {loss.item():.4f}, Val Loss: {val_loss:.4f}")
    
    # ========== EARLY STOPPING CHECK ==========
    # Save model if validation loss improved, otherwise increment patience counter
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "checkpoints/tiny_health_gpt_best.pt")
        print("  → Model saved (validation loss improved)")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping triggered (no improvement for {patience} epochs)")
            break

# Load best model before evaluation
model.load_state_dict(torch.load("checkpoints/tiny_health_gpt_best.pt"))

# ============================================================================
# EVALUATION ON TEST SET
# ============================================================================

model.eval()
test_loss = 0
bleu_scores = []


smoothie = SmoothingFunction().method1

with torch.no_grad():
    for i, (x, y) in enumerate(test_loader):
        x, y = x.to(device), y.to(device)
        
        # Calculate test loss
        _, loss = model(x, y)
        test_loss += loss.item()
        
        # Calculate BLEU score for first 10 batches
        if i < 10:
           
            input_seq = x[:, :config["context_length"]//2]
            generated_seq = input_seq.clone()
      
            for _ in range(config["context_length"]//2):
                logits, _ = model(generated_seq)
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                generated_seq = torch.cat([generated_seq, next_token], dim=1)
            
           
            reference = sp.decode(y[0].tolist())
            generated = sp.decode(generated_seq[0, config["context_length"]//2:].tolist())
  
            ref_tokens = reference.split()
            gen_tokens = generated.split()
            
            if gen_tokens and len(gen_tokens) >= 2:
                bleu = sentence_bleu(
                    [ref_tokens], 
                    gen_tokens, 
                    weights=(0.5, 0.5, 0, 0), 
                    smoothing_function=smoothie
                )
                bleu_scores.append(bleu)

# ============================================================================
# CALCULATE AND REPORT METRICS
# ============================================================================

test_loss /= len(test_loader)
perplexity = torch.exp(torch.tensor(test_loss)).item()
avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0

print()
print("=" * 70)
print("TEST SET EVALUATION")
print("=" * 70)
print(f"Test Loss:      {test_loss:.4f}")
print(f"Perplexity:     {perplexity:.4f}")
print(f"Avg BLEU Score: {avg_bleu:.4f}")
print("=" * 70)
print()

# ============================================================================
# SAVE MODEL AND CONFIGURATION
# ============================================================================


os.makedirs("checkpoints", exist_ok=True)


torch.save(model.state_dict(), "checkpoints/tiny_health_gpt.pt")


with open("checkpoints/model_config.json", "w") as f:
    json.dump(config, f, indent=4)

print("✓ Model and configuration saved to checkpoints/")