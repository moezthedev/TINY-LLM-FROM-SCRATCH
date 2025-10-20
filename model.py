"""
Tiny Transformer Model Architecture for Health Fact Generation
================================================
A compact transformer model optimized for text generation tasks.
"""

import torch
import torch.nn as nn


class TinyTransformer(nn.Module):
    """
    Compact Transformer model for sequence-to-sequence generation.
    
    Architecture:
    - Token Embedding: Maps vocabulary to embedding space
    - Positional Embedding: Encodes position information
    - Transformer Blocks: Self-attention + Feed-forward layers
    - Output Head: Projects embeddings back to vocabulary logits
    
    Config parameters:
    - vocab_size: Vocabulary size
    - embedding_dim: Embedding dimension (hidden size)
    - context_length: Maximum sequence length
    - num_layers: Number of transformer blocks
    - num_heads: Number of attention heads
    - ffn_hidden_mult: Feed-forward network hidden size multiplier
    - dropout: Dropout rate
    """
    
    def __init__(self, config):
        super().__init__()
        self.tok_emb = nn.Embedding(config["vocab_size"], config["embedding_dim"])
        self.pos_emb = nn.Embedding(config["context_length"], config["embedding_dim"])
        self.blocks = nn.Sequential(*[
            TransformerBlock(config) for _ in range(config["num_layers"])
        ])
        self.ln_f = nn.LayerNorm(config["embedding_dim"])
        self.head = nn.Linear(config["embedding_dim"], config["vocab_size"], bias=False)

    def forward(self, idx, targets=None):
        """
        Forward pass through the model.
        
        Args:
            idx: Input token indices (B, T)
            targets: Target token indices for loss calculation (optional)
            
        Returns:
            logits: Model predictions (B, T, vocab_size)
            loss: Cross-entropy loss (scalar, None if targets not provided)
        """
        B, T = idx.shape
        
        # Embed tokens and positions
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        
        # Pass through transformer blocks
        x = self.blocks(x)
        x = self.ln_f(x)
        
        # Get output logits
        logits = self.head(x)
        
        # Calculate loss if targets provided
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
        
        return logits, loss


class TransformerBlock(nn.Module):
    """
    Single Transformer block with self-attention and feed-forward network.
    
    Architecture:
    - Layer Norm + Multi-head Self-Attention + Residual Connection
    - Layer Norm + Feed-Forward Network + Residual Connection
    """
    
    def __init__(self, config):
        super().__init__()
        
        # Self-attention sub-layer
        self.ln1 = nn.LayerNorm(config["embedding_dim"])
        self.attn = nn.MultiheadAttention(
            config["embedding_dim"], 
            config["num_heads"], 
            dropout=config["dropout"], 
            batch_first=True
        )
        
        # Feed-forward sub-layer
        self.ln2 = nn.LayerNorm(config["embedding_dim"])
        self.ff = nn.Sequential(
            nn.Linear(config["embedding_dim"], config["ffn_hidden_mult"] * config["embedding_dim"]),
            nn.GELU(),
            nn.Linear(config["ffn_hidden_mult"] * config["embedding_dim"], config["embedding_dim"])
        )

    def forward(self, x):
        """
        Forward pass through transformer block.
        
        Args:
            x: Input tensor (B, T, D)
            
        Returns:
            Output tensor (B, T, D)
        """
        # Self-attention with residual connection
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = x + attn_out
        
        # Feed-forward with residual connection
        x = x + self.ff(self.ln2(x))
        
        return x