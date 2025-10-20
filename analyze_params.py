"""
Model Parameter Analysis and Optimization Options

Analyzes the parameter count of the TinyTransformer model and provides
optimization scenarios for reducing model size if needed. Includes detailed
breakdown of parameter distribution and recommendations.
"""

# Current model configuration
config = {
    'vocab_size': 5000,          # Token vocabulary size
    'context_length': 128,       # Max sequence length
    'embedding_dim': 256,        # Token embedding dimension
    'num_heads': 4,              # Attention heads per layer
    'num_layers': 4,             # Number of transformer layers
    'ffn_hidden_mult': 4,        # FFN hidden layer multiplier
    'dropout': 0.1               # Dropout rate
}


def count_params(cfg):
    """
    Calculate total trainable parameters for given configuration.
    
    Parameter breakdown:
    - Token embeddings: vocab_size × embedding_dim
    - Positional embeddings: context_length × embedding_dim
    - Layer normalization: embedding_dim
    - Per transformer block:
        * Layer norm: 2 × embedding_dim
        * Attention: 4 × embedding_dim²
        * Feed-forward: 2 × embedding_dim × ffn_hidden_mult × embedding_dim
    - Output head: vocab_size
    
    Args:
        cfg: Configuration dict with model hyperparameters
        
    Returns:
        int: Total number of trainable parameters
    """
    # Token embeddings layer
    tok_emb = cfg['vocab_size'] * cfg['embedding_dim']
    
    # Positional embeddings layer
    pos_emb = cfg['context_length'] * cfg['embedding_dim']
    
    # Final layer normalization
    ln_final = cfg['embedding_dim']
    
    # Per-block calculations
    ln_per_block = 2 * cfg['embedding_dim']  # Two layer norms per block
    attn_per_block = 4 * (cfg['embedding_dim'] ** 2)  # Q, K, V, output projections
    ffn_per_block = 2 * cfg['embedding_dim'] * cfg['ffn_hidden_mult'] * cfg['embedding_dim']
    
    # Total parameters per block
    params_per_block = ln_per_block * 2 + attn_per_block + ffn_per_block
    
    # Output projection head
    output_head = cfg['vocab_size']
    
    # Total
    total = tok_emb + pos_emb + ln_final + params_per_block * cfg['num_layers'] + output_head
    return total


# ============================================================================
# PARAMETER ANALYSIS
# ============================================================================

print('=' * 70)
print('MODEL PARAMETER ANALYSIS AND OPTIMIZATION')
print('=' * 70)
print()

current = count_params(config)
print(f'CURRENT MODEL: {current:,} parameters')
print()

print('OPTIMIZATION OPTIONS:')
print('-' * 70)

# Option 1: Reduce embedding dimension
cfg1 = config.copy()
cfg1['embedding_dim'] = 128
p1 = count_params(cfg1)
reduction1 = (current - p1) / current * 100
print(f'1. Reduce embedding_dim (256→128):  {p1:,} ({reduction1:.0f}% smaller)')

# Option 2: Reduce number of layers
cfg2 = config.copy()
cfg2['num_layers'] = 2
p2 = count_params(cfg2)
reduction2 = (current - p2) / current * 100
print(f'2. Reduce num_layers (4→2):         {p2:,} ({reduction2:.0f}% smaller)')

# Option 3: Reduce attention heads
cfg3 = config.copy()
cfg3['num_heads'] = 2
p3 = count_params(cfg3)
reduction3 = (current - p3) / current * 100
print(f'3. Reduce num_heads (4→2):          {p3:,} ({reduction3:.0f}% smaller)')

# Option 4: Reduce FFN multiplier
cfg4 = config.copy()
cfg4['ffn_hidden_mult'] = 2
p4 = count_params(cfg4)
reduction4 = (current - p4) / current * 100
print(f'4. Reduce ffn_mult (4→2):           {p4:,} ({reduction4:.0f}% smaller)')

# Option 5: Aggressive combined reduction
cfg5 = {
    'vocab_size': 5000,
    'context_length': 128,
    'embedding_dim': 128,
    'num_heads': 2,
    'num_layers': 2,
    'ffn_hidden_mult': 2,
    'dropout': 0.1
}
p5 = count_params(cfg5)
reduction5 = (current - p5) / current * 100
print(f'5. Combined aggressive reduction:   {p5:,} ({reduction5:.0f}% smaller)')

