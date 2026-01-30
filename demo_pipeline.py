"""
Demo Script - Test Data Pipeline Without TensorFlow
====================================================
This script demonstrates the preprocessing pipeline without requiring TensorFlow.
"""

import numpy as np
import re
from collections import Counter

class SimplifiedPreprocessor:
    """Simplified preprocessor to demonstrate the pipeline."""
    
    def __init__(self, sequence_length=50):
        self.sequence_length = sequence_length
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        self.text = ""
    
    def load_text(self, filepath):
        """Load text from file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"✓ Loaded {len(text)} characters from {filepath}")
        return text
    
    def clean_text(self, text):
        """Clean the text."""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        print(f"✓ Cleaned text: {len(text)} characters")
        return text
    
    def build_vocabulary(self, text):
        """Build character vocabulary."""
        self.text = text
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {char: idx for idx, char in enumerate(chars)}
        self.idx_to_char = {idx: char for idx, char in enumerate(chars)}
        
        print(f"✓ Vocabulary built: {self.vocab_size} unique characters")
        return chars
    
    def show_statistics(self):
        """Display text statistics."""
        print("\n" + "="*70)
        print("TEXT STATISTICS")
        print("="*70)
        print(f"Total characters: {len(self.text):,}")
        print(f"Unique characters: {self.vocab_size}")
        
        char_freq = Counter(self.text)
        print(f"\nTop 15 most common characters:")
        for i, (char, count) in enumerate(char_freq.most_common(15), 1):
            char_display = repr(char) if char in [' ', '\n', '\t'] else char
            percentage = count / len(self.text) * 100
            print(f"  {i:2}. {char_display:5} : {count:6,} ({percentage:5.2f}%)")
        
        print(f"\nCharacter distribution:")
        print(f"  Letters: {sum(1 for c in self.text if c.isalpha()):,}")
        print(f"  Digits: {sum(1 for c in self.text if c.isdigit()):,}")
        print(f"  Spaces: {sum(1 for c in self.text if c.isspace()):,}")
        print(f"  Punctuation: {sum(1 for c in self.text if not c.isalnum() and not c.isspace()):,}")
        print("="*70)
    
    def preview_sequences(self, num_examples=5):
        """Show example input-output pairs."""
        print("\n" + "="*70)
        print("EXAMPLE TRAINING SEQUENCES")
        print("="*70)
        
        for i in range(num_examples):
            start_idx = i * 200
            if start_idx + self.sequence_length + 1 > len(self.text):
                break
            
            input_seq = self.text[start_idx:start_idx + self.sequence_length]
            target_char = self.text[start_idx + self.sequence_length]
            
            print(f"\nExample {i+1}:")
            print(f"Input sequence ({self.sequence_length} chars):")
            print(f"  '{input_seq[:80]}...'")
            print(f"Target (next character): '{target_char}'")
            print(f"Encoded target: {self.char_to_idx.get(target_char, -1)}")
        
        print("="*70)
    
    def estimate_sequences(self):
        """Estimate number of training sequences."""
        num_sequences = len(self.text) - self.sequence_length
        print(f"\n✓ Will create {num_sequences:,} training sequences")
        
        # Estimate memory requirements
        bytes_per_sequence = self.sequence_length * 4  # int32
        bytes_per_target = self.vocab_size * 4  # float32 for one-hot
        total_bytes = num_sequences * (bytes_per_sequence + bytes_per_target)
        total_mb = total_bytes / (1024 * 1024)
        
        print(f"✓ Estimated memory requirement: {total_mb:.1f} MB")
        print(f"  - Input data (X): {num_sequences * bytes_per_sequence / (1024*1024):.1f} MB")
        print(f"  - Target data (y): {num_sequences * bytes_per_target / (1024*1024):.1f} MB")


def create_demo_text():
    """Create a demo text file."""
    demo_text = """
The history of artificial intelligence (AI) began in antiquity, with myths, stories 
and rumors of artificial beings endowed with intelligence or consciousness by master 
craftsmen. The seeds of modern AI were planted by philosophers who attempted to describe 
the process of human thinking as the mechanical manipulation of symbols. This work 
culminated in the invention of the programmable digital computer in the 1940s, a machine 
based on the abstract essence of mathematical reasoning.

In the first decades of the 21st century, highly mathematical statistical machine learning 
has dominated the field, and this technique has proved highly successful. Deep learning 
is a form of machine learning that uses many layers of computation to form multiple levels 
of abstraction in representing data. Neural networks are a set of algorithms, modeled 
loosely after the human brain, that are designed to recognize patterns.

Long Short-Term Memory networks, usually just called LSTMs, are a special kind of RNN, 
capable of learning long-term dependencies. They were introduced by Hochreiter and 
Schmidhuber in 1997 and were refined and popularized by many people in following work. 
They work tremendously well on a large variety of problems and are now widely used.

All LSTM models have a chain-like structure of repeating modules. In standard RNNs, 
this repeating module will have a very simple structure, such as a single tanh layer. 
LSTMs also have this chain-like structure, but the repeating module has a different 
structure. Instead of having a single neural network layer, there are four, interacting 
in a very special way.
    """ * 20  # Repeat for more data
    
    with open('demo_text.txt', 'w', encoding='utf-8') as f:
        f.write(demo_text)
    
    print("✓ Created demo_text.txt")
    return 'demo_text.txt'


def main():
    """Run the demo."""
    print("\n" + "="*70)
    print("LSTM TEXT GENERATION - DATA PIPELINE DEMO")
    print("="*70)
    print("\nThis demo shows the preprocessing pipeline without TensorFlow.\n")
    
    # Create demo text
    print("[1/5] Creating demo text file...")
    filepath = create_demo_text()
    
    # Initialize preprocessor
    print("\n[2/5] Initializing preprocessor...")
    preprocessor = SimplifiedPreprocessor(sequence_length=100)
    
    # Load and clean text
    print("\n[3/5] Loading and cleaning text...")
    text = preprocessor.load_text(filepath)
    text = preprocessor.clean_text(text)
    
    # Build vocabulary
    print("\n[4/5] Building vocabulary...")
    chars = preprocessor.build_vocabulary(text)
    
    print(f"\nVocabulary (first 50 chars): {chars[:50]}")
    
    # Show statistics
    print("\n[5/5] Analyzing text...")
    preprocessor.show_statistics()
    preprocessor.preview_sequences(num_examples=3)
    preprocessor.estimate_sequences()
    
    print("\n" + "="*70)
    print("DEMO COMPLETED!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Install TensorFlow: pip install tensorflow numpy")
    print("  2. Run full training: python lstm_text_generator.py")
    print("  3. Experiment with architectures: python experiment_architectures.py")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
