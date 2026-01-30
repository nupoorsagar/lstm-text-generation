"""
Quick Start Guide - LSTM Text Generation
=========================================
Simple examples for different use cases
"""

from lstm_text_generator import TextPreprocessor, LSTMTextGenerator

# Example 1: Training a New Model
# ================================
def train_new_model():
    """Train a model from scratch on your text data."""
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor(sequence_length=100)
    
    # Load your text file (replace with your file path)
    text = preprocessor.load_text('your_text_file.txt')
    
    # Clean and prepare
    text = preprocessor.clean_text(text)
    preprocessor.build_vocabulary(text)
    X, y = preprocessor.create_sequences()
    
    # Split data
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Build and train model
    generator = LSTMTextGenerator(preprocessor)
    generator.build_model()
    generator.compile_model()
    generator.train(X_train, y_train, X_val, y_val, epochs=30)
    
    # Save everything
    generator.save_model('my_model.keras')
    preprocessor.save_preprocessor('my_preprocessor.pkl')
    
    return generator, preprocessor


# Example 2: Loading and Using a Trained Model
# =============================================
def use_existing_model():
    """Load a trained model and generate text."""
    
    # Load preprocessor
    preprocessor = TextPreprocessor()
    preprocessor.load_preprocessor('my_preprocessor.pkl')
    
    # Load model
    generator = LSTMTextGenerator(preprocessor)
    generator.load_model('my_model.keras')
    
    # Generate text
    generated = generator.generate_text(
        seed_text="once upon a time",
        num_chars=500,
        temperature=1.0
    )
    
    print(generated)
    return generated


# Example 3: Comparing Different Temperature Settings
# ====================================================
def compare_temperatures():
    """See how temperature affects generation."""
    
    preprocessor = TextPreprocessor()
    preprocessor.load_preprocessor('preprocessor.pkl')
    
    generator = LSTMTextGenerator(preprocessor)
    generator.load_model('lstm_model.keras')
    
    seed = "to be or not to be"
    temperatures = [0.5, 1.0, 1.5, 2.0]
    
    for temp in temperatures:
        print(f"\n{'='*70}")
        print(f"Temperature: {temp}")
        print(f"{'='*70}")
        
        text = generator.generate_text(seed, num_chars=300, temperature=temp)
        print(text)


# Example 4: Batch Text Generation
# =================================
def batch_generate():
    """Generate multiple samples at once."""
    
    preprocessor = TextPreprocessor()
    preprocessor.load_preprocessor('preprocessor.pkl')
    
    generator = LSTMTextGenerator(preprocessor)
    generator.load_model('lstm_model.keras')
    
    seeds = [
        "the king said",
        "in the beginning",
        "once upon a time",
        "it was the best",
        "call me ishmael"
    ]
    
    outputs = []
    for i, seed in enumerate(seeds, 1):
        print(f"\nGenerating sample {i}/{len(seeds)}...")
        text = generator.generate_text(seed, num_chars=200, temperature=1.0)
        outputs.append({'seed': seed, 'generated': text})
        print(f"Seed: {seed}")
        print(text[:100] + "...")
    
    return outputs


# Example 5: Interactive Text Generation
# =======================================
def interactive_mode():
    """Interactive text generation session."""
    
    print("Loading model...")
    preprocessor = TextPreprocessor()
    preprocessor.load_preprocessor('preprocessor.pkl')
    
    generator = LSTMTextGenerator(preprocessor)
    generator.load_model('lstm_model.keras')
    
    print("\nInteractive Text Generation")
    print("Type 'quit' to exit")
    print("="*70)
    
    while True:
        seed = input("\nEnter seed text: ")
        if seed.lower() == 'quit':
            break
        
        try:
            length = int(input("Characters to generate (default 300): ") or "300")
            temp = float(input("Temperature 0.5-2.0 (default 1.0): ") or "1.0")
        except ValueError:
            print("Invalid input, using defaults")
            length = 300
            temp = 1.0
        
        print("\nGenerating...\n")
        text = generator.generate_text(seed, num_chars=length, temperature=temp)
        print(text)
        print("\n" + "="*70)


# Example 6: Fine-tuning on New Data
# ===================================
def fine_tune_model():
    """Fine-tune an existing model on new data."""
    
    # Load existing model
    preprocessor = TextPreprocessor()
    preprocessor.load_preprocessor('preprocessor.pkl')
    
    generator = LSTMTextGenerator(preprocessor)
    generator.load_model('lstm_model.keras')
    
    # Load new text data
    new_text = preprocessor.load_text('new_data.txt')
    new_text = preprocessor.clean_text(new_text)
    
    # Create sequences from new data
    X_new, y_new = preprocessor.create_sequences(new_text)
    
    # Continue training (with lower learning rate)
    generator.compile_model(learning_rate=0.0001)
    
    split_idx = int(len(X_new) * 0.8)
    X_train, X_val = X_new[:split_idx], X_new[split_idx:]
    y_train, y_val = y_new[:split_idx], y_new[split_idx:]
    
    generator.train(
        X_train, y_train,
        X_val, y_val,
        epochs=10,
        model_name='fine_tuned_model'
    )
    
    generator.save_model('fine_tuned_model.keras')


# Example 7: Character-Level vs Word-Level
# =========================================
"""
Note: The main implementation uses character-level generation.
For word-level generation, modify the TextPreprocessor class:

1. In clean_text(): tokenize into words instead of characters
2. In build_vocabulary(): use words instead of characters
3. Adjust sequence_length to word count (e.g., 20-50 words)
4. Update create_sequences() to work with word tokens

Word-level generally produces more coherent text but is less flexible
with vocabulary. Character-level is more flexible but requires more
training data and longer sequences.
"""


# Example 8: Using Different Dataset Sources
# ===========================================
def download_shakespeare():
    """
    Download Shakespeare's complete works from Project Gutenberg.
    
    To use this, you'll need to install requests:
    pip install requests
    """
    import requests
    
    url = "https://www.gutenberg.org/files/100/100-0.txt"
    
    print("Downloading Shakespeare's Complete Works...")
    response = requests.get(url)
    
    if response.status_code == 200:
        with open('shakespeare_complete.txt', 'w', encoding='utf-8') as f:
            f.write(response.text)
        print("Download complete!")
        return 'shakespeare_complete.txt'
    else:
        print(f"Download failed with status code: {response.status_code}")
        return None


def download_from_kaggle():
    """
    Instructions for downloading from Kaggle:
    
    1. Create a Kaggle account at kaggle.com
    2. Go to your account settings and create an API token
    3. Install kaggle API: pip install kaggle
    4. Move kaggle.json to ~/.kaggle/kaggle.json
    5. Use commands like:
       
       kaggle datasets download -d kingburrito666/shakespeare-plays
       
    Popular text datasets on Kaggle:
    - Shakespeare plays and sonnets
    - Book corpus
    - News articles
    - Reddit comments
    - Wikipedia articles
    """
    pass


# Example 9: Evaluation Metrics
# ==============================
def evaluate_model():
    """Calculate perplexity and other metrics."""
    import numpy as np
    
    preprocessor = TextPreprocessor()
    preprocessor.load_preprocessor('preprocessor.pkl')
    
    generator = LSTMTextGenerator(preprocessor)
    generator.load_model('lstm_model.keras')
    
    # Load test data
    test_text = preprocessor.load_text('test_data.txt')
    test_text = preprocessor.clean_text(test_text)
    X_test, y_test = preprocessor.create_sequences(test_text)
    
    # Evaluate
    loss, accuracy = generator.model.evaluate(X_test, y_test, verbose=1)
    perplexity = np.exp(loss)
    
    print(f"\nTest Results:")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Perplexity: {perplexity:.4f}")
    
    return {'loss': loss, 'accuracy': accuracy, 'perplexity': perplexity}


# Example 10: Visualization
# ==========================
def plot_training_history():
    """Plot training history."""
    import json
    import matplotlib.pyplot as plt
    
    # Load history
    with open('shakespeare_lstm_history.json', 'r') as f:
        history = json.load(f)
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(history['loss'], label='Training Loss')
    ax1.plot(history['val_loss'], label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Model Loss Over Time')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['accuracy'], label='Training Accuracy')
    ax2.plot(history['val_accuracy'], label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Model Accuracy Over Time')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'training_history.png'")


if __name__ == "__main__":
    print("LSTM Text Generation - Quick Start Examples")
    print("="*70)
    print("\nThis file contains various usage examples.")
    print("Uncomment the example you want to run.\n")
    
    # Uncomment the example you want to run:
    
    # train_new_model()
    # use_existing_model()
    # compare_temperatures()
    # batch_generate()
    # interactive_mode()
    # fine_tune_model()
    # evaluate_model()
    # plot_training_history()
