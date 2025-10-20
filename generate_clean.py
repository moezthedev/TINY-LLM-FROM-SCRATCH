"""
Clean Health Fact Generator with Intelligent Stopping

This module generates health facts that stop at natural sentence boundaries.
Uses temperature sampling and post-processing to ensure clean output.
"""

import torch
import sentencepiece as spm
from model import TinyTransformer
import json

# Configuration
TEMP = 0.5  # Temperature for sampling (0.1-1.0, lower=more predictable)

# Load model configuration
with open("checkpoints/model_config.json", "r") as f:
    config = json.load(f)

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load('tokenizer/health_tokenizer.model')

# Load trained model
model = TinyTransformer(config)
model.load_state_dict(torch.load("checkpoints/tiny_health_gpt_best.pt", weights_only=False))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()


def post_process_text(text):
    """
    Post-process generated text to remove artifacts.
    
    Steps:
    1. Remove excessive whitespace
    2. Remove consecutive duplicate words
    3. Ensure proper sentence ending
    
    Args:
        text: Raw generated text
        
    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = ' '.join(text.split())
    
    # Remove consecutive duplicate words
    words = text.split()
    cleaned = []
    for i, word in enumerate(words):
        if i == 0 or word != words[i-1]:
            cleaned.append(word)
    
    text = ' '.join(cleaned)
    
    # Ensure proper sentence ending
    if not text.rstrip().endswith(('.', '!', '?')):
        if '.' in text:
            text = text.rsplit('.', 1)[0] + '.'
    
    return text.strip()


def generate_health_fact(model, tokenizer, prompt, max_tokens=30, temperature=0.5):
    """
    Generate a single health fact with intelligent stopping.
    
    Stops generation when:
    - A sentence-ending punctuation mark is detected
    - Maximum tokens limit is reached
    
    Args:
        model: Trained TinyTransformer model
        tokenizer: SentencePiece tokenizer
        prompt: Starting text for generation
        max_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature (0.1-1.0)
        
    Returns:
        Generated and cleaned health fact
    """
    model.eval()
    
    # Encode prompt to token IDs
    token_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device)
    
    generated_ids = []
    
    with torch.no_grad():
        for step in range(max_tokens):
            # Forward pass through model
            logits, _ = model(input_ids)
            logits = logits[:, -1, :] / temperature
            
            # Convert logits to probabilities
            probs = torch.softmax(logits, dim=-1)
            
            # Sample next token
            next_token_id = torch.multinomial(probs, num_samples=1).item()
            generated_ids.append(next_token_id)
            
            # Add token to input sequence
            input_ids = torch.cat([
                input_ids, 
                torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            ], dim=1)
            
            # Decode and check for stopping condition
            full_ids = token_ids + generated_ids
            full_text = tokenizer.decode(full_ids)
            
            # Stop if minimum length reached and sentence is complete
            if step > 8:
                if full_text.rstrip().endswith(('.', '!', '?')):
                    return post_process_text(full_text)
    
    # If max_tokens reached, return what we have
    full_text = tokenizer.decode(token_ids + generated_ids)
    return post_process_text(full_text)


# ============================================================================
# MAIN: Generate and display health facts
# ============================================================================

if __name__ == "__main__":
    test_prompts = [
        "Regular exercise improves",
        "Drinking water helps",
        "Sleep strengthens",
        "Eating healthy foods",
        "Walking daily increases",
        "Meditation reduces stress",
        "Stretching improves flexibility",
        "Deep breathing exercises",
        "Vegetables provide nutrients",
        "Laughing boosts immunity",
    ]
    
    print("=" * 70)
    print(f"HEALTH FACT GENERATION (Temperature: {TEMP})")
    print("=" * 70)
    print()
    
    for prompt in test_prompts:
        fact = generate_health_fact(model, sp, prompt, max_tokens=25, temperature=TEMP)
        if fact and '.' in fact:
            print(f"• {fact}")
    
    print()
    print("=" * 70)

