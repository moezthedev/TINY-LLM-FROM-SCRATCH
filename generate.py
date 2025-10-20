"""
Basic Health Fact Generator (Deprecated)

⚠️  DEPRECATED: Use generate_production.py instead

This module provides basic text generation without intelligent stopping.
The model will generate text greedily without recognizing sentence boundaries,
often producing repetitive or incomplete output.

For better results with proper stopping mechanisms, use:
  • generate_production.py (Recommended)
  • generate_clean.py (Alternative with post-processing)

This file is kept for reference and educational purposes only.
"""

import torch
import sentencepiece as spm
from model import TinyTransformer
import json

# ============================================================================
# MODEL AND TOKENIZER INITIALIZATION
# ============================================================================

# Load model configuration from checkpoint
with open("checkpoints/model_config.json", "r") as f:
    config = json.load(f)

# Load SentencePiece BPE tokenizer
sp = spm.SentencePieceProcessor()
sp.load('tokenizer/health_tokenizer.model')

# Load trained transformer model
model = TinyTransformer(config)
model.load_state_dict(torch.load("checkpoints/tiny_health_gpt_best.pt"))

# Move model to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()


def generate(model, tokenizer, prompt, max_new_tokens=50):
    """
    Generate text greedily without stopping at sentence boundaries.
    
    WARNING: This function generates indefinitely up to max_new_tokens.
    Output may be repetitive or incomplete. Use generate_production.py instead.
    
    Args:
        model: Trained TinyTransformer model
        tokenizer: SentencePiece tokenizer
        prompt: Starting text
        max_new_tokens: Maximum tokens to generate (default: 50)
        
    Returns:
        Generated text (prompt + generated tokens)
    """
    model.eval()
    
    # Encode prompt to token IDs
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)
    
    # Autoregressive generation (greedy decoding)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(tokens)
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            tokens = torch.cat([tokens, next_token.unsqueeze(-1)], dim=1)
    
    return tokenizer.decode(tokens[0].tolist())


# ============================================================================
# MAIN: Example Generation (Deprecated)
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("⚠️  DEPRECATED: Use generate_production.py instead")
    print("=" * 70)
    print()
    
    # Example generation (will likely be repetitive)
    prompt = "Tell about open communication"
    generated = generate(model, sp, prompt)
    print(f"Prompt: {prompt}")
    print(f"Generated: {generated}")
    print()
    print("Note: Output may be repetitive or incomplete.")
    print("Use generate_production.py for better results!")
    print()