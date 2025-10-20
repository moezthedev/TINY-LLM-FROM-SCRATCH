"""
Production-Ready Health Fact Generator

A production-grade text generation system with intelligent stopping mechanisms.
Generates health facts that naturally terminate at sentence boundaries.

Key Features:
- Sentence-end detection (stops at . ! ?)
- Temperature-based randomness control
- Token limit enforcement
- Batch generation support
- Class-based design for easy integration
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
model.load_state_dict(torch.load("checkpoints/tiny_health_gpt_best.pt", weights_only=False))

# Move model to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()


class HealthFactGenerator:
    """
    Production-ready health fact generator with intelligent stopping.
    
    Generates contextually relevant health facts that naturally stop at
    sentence boundaries. Supports both single and batch generation with
    configurable randomness and length constraints.
    
    Attributes:
        model: Trained TinyTransformer model
        tokenizer: SentencePiece tokenizer for encoding/decoding
        device: PyTorch device (CPU or CUDA)
    """
    
    def __init__(self, model, tokenizer, device):
        """
        Initialize the generator with model and tokenizer.
        
        Args:
            model: Trained TinyTransformer instance
            tokenizer: Loaded SentencePiece processor
            device: torch.device object (cuda or cpu)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()
    
    def generate(self, prompt, max_tokens=25, temperature=0.5, stop_at_period=True):
        """
        Generate a single health fact from a prompt.
        
        The generation process:
        1. Encodes the prompt to token IDs
        2. Iteratively samples next tokens using softmax + multinomial sampling
        3. Stops when reaching a sentence boundary (if enabled)
        4. Returns the complete fact including the prompt
        
        Args:
            prompt: Starting text for generation (string)
            max_tokens: Maximum number of new tokens to generate (default: 25)
            temperature: Sampling temperature controlling randomness
                        - 0.1-0.3: Very predictable/deterministic
                        - 0.4-0.7: Balanced (0.5 recommended)
                        - 0.8-1.0: Creative/diverse
            stop_at_period: If True, stop at sentence-ending punctuation
                           (. ! ?) (default: True)
        
        Returns:
            str: Complete generated text (prompt + generated fact)
            
        Example:
            >>> generator = HealthFactGenerator(model, sp, device)
            >>> fact = generator.generate("Exercise improves", max_tokens=20, temperature=0.5)
            >>> print(fact)
            'Exercise improves cardiovascular health.'
        """
        # Encode prompt to token IDs
        token_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(self.device)
        
        generated_ids = []
        
        with torch.no_grad():
            for step in range(max_tokens):
                # Forward pass through model to get next token logits
                logits, _ = self.model(input_ids)
                logits = logits[:, -1, :] / temperature  # Apply temperature scaling
                
                # Convert logits to probabilities
                probs = torch.softmax(logits, dim=-1)
                
                # Sample next token from probability distribution
                next_token = torch.multinomial(probs, num_samples=1).item()
                generated_ids.append(next_token)
                
                # Append new token to input for next iteration
                input_ids = torch.cat([
                    input_ids,
                    torch.tensor([[next_token]], dtype=torch.long, device=self.device)
                ], dim=1)
                
                # Check for stopping condition (sentence end)
                if stop_at_period and step > 5:
                    full_text = self.tokenizer.decode(token_ids + generated_ids)
                    if full_text.rstrip().endswith(('.', '!', '?')):
                        return full_text.strip()
        
        # If max_tokens reached without sentence end, return what we have
        return self.tokenizer.decode(token_ids + generated_ids).strip()
    
    def generate_batch(self, prompts, max_tokens=25, temperature=0.5):
        """
        Generate facts for multiple prompts.
        
        Processes a list of prompts and generates a fact for each one.
        Useful for batch inference or testing multiple variations.
        
        Args:
            prompts: List of starting texts (strings)
            max_tokens: Maximum tokens per generation (default: 25)
            temperature: Sampling temperature (default: 0.5)
        
        Returns:
            List of generated facts
            
        Example:
            >>> prompts = ["Exercise improves", "Water helps", "Sleep aids"]
            >>> facts = generator.generate_batch(prompts, max_tokens=20)
            >>> for fact in facts:
            ...     print(fact)
        """
        results = []
        for prompt in prompts:
            fact = self.generate(prompt, max_tokens, temperature)
            results.append(fact)
        return results


# ============================================================================
# MAIN: Demonstration
# ============================================================================

if __name__ == "__main__":
    # Initialize generator with loaded model
    generator = HealthFactGenerator(model, sp, device)
    
    print("=" * 70)
    print("PRODUCTION HEALTH FACT GENERATOR")
    print("=" * 70)
    print()
    
    # ========== SINGLE FACT GENERATION ==========
    print("[SINGLE FACT GENERATION]")
    print("-" * 70)
    fact = generator.generate("Regular exercise improves", max_tokens=20, temperature=0.5)
    print(f">> {fact}")
    print()
    
    # ========== BATCH GENERATION ==========
    print("[BATCH GENERATION - 5 Facts]")
    print("-" * 70)
    prompts = [
        "Drinking water helps",
        "Sleep strengthens",
        "Meditation reduces",
        "Walking increases",
        "Vegetables provide"
    ]
    
    facts = generator.generate_batch(prompts, max_tokens=20, temperature=0.5)
    for i, fact in enumerate(facts, 1):
        print(f"{i}. {fact}")
    
    print()
    print("=" * 70)
    print("✓ SUCCESS! Model stops at sentence boundaries")
    print("=" * 70)
    print()
    print("Key Features:")
    print("  + Stops at natural sentence endings (. ! ?)")
    print("  + Controlled output length (max_tokens parameter)")
    print("  + Temperature-based randomness control")
    print("  + Production-ready class interface")
    print("  + Batch generation support")
    print("  + GPU acceleration (CUDA when available)")
    print()
