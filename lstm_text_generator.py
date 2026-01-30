"""
LSTM Text Generation System
============================
This script implements a character-level LSTM model for text generation.
It can be trained on any text corpus and generate new text based on learned patterns.

Author: Interview Task Solution
Date: January 2026
"""

import numpy as np
import re
import pickle
from collections import Counter
import json

# Note: When running this script, ensure you have TensorFlow installed:
# pip install tensorflow numpy

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import Dense, LSTM, Dropout, Embedding
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
except ImportError:
    print("TensorFlow not found. Please install it using: pip install tensorflow")
    print("This script will show the structure but cannot run without TensorFlow.")


class TextPreprocessor:
    """
    Handles all text preprocessing tasks including cleaning, tokenization,
    and sequence generation.
    """
    
    def __init__(self, sequence_length=100):
        """
        Initialize the preprocessor.
        
        Args:
            sequence_length (int): Length of input sequences for training
        """
        self.sequence_length = sequence_length
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        self.text = ""
        
    def load_text(self, filepath):
        """
        Load text from a file.
        
        Args:
            filepath (str): Path to the text file
            
        Returns:
            str: The loaded text
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"Successfully loaded text file with {len(text)} characters")
            return text
        except FileNotFoundError:
            print(f"Error: File {filepath} not found.")
            return None
        except Exception as e:
            print(f"Error loading file: {e}")
            return None
    
    def clean_text(self, text):
        """
        Clean the input text by converting to lowercase and handling special characters.
        
        Args:
            text (str): Raw input text
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Option 1: Keep punctuation (better for coherent text generation)
        # Just remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Option 2: Remove punctuation (uncomment if desired)
        # text = re.sub(r'[^a-z0-9\s]', '', text)
        
        print(f"Text cleaned. Final length: {len(text)} characters")
        return text
    
    def build_vocabulary(self, text):
        """
        Build character-to-index and index-to-character mappings.
        
        Args:
            text (str): The text corpus
        """
        self.text = text
        
        # Get unique characters
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        
        # Create mappings
        self.char_to_idx = {char: idx for idx, char in enumerate(chars)}
        self.idx_to_char = {idx: char for idx, char in enumerate(chars)}
        
        # Print vocabulary statistics
        print(f"\nVocabulary Statistics:")
        print(f"Total unique characters: {self.vocab_size}")
        print(f"Characters: {chars[:50]}..." if len(chars) > 50 else f"Characters: {chars}")
        
        # Show most common characters
        char_freq = Counter(text)
        print(f"\nMost common characters:")
        for char, count in char_freq.most_common(10):
            print(f"  '{char}': {count} ({count/len(text)*100:.2f}%)")
    
    def create_sequences(self, text=None):
        """
        Create input-output sequence pairs for training.
        
        Args:
            text (str): Text to create sequences from (uses self.text if None)
            
        Returns:
            tuple: (X, y) numpy arrays for training
        """
        if text is None:
            text = self.text
            
        sequences = []
        next_chars = []
        
        # Create overlapping sequences
        for i in range(0, len(text) - self.sequence_length):
            sequences.append(text[i:i + self.sequence_length])
            next_chars.append(text[i + self.sequence_length])
        
        print(f"\nCreated {len(sequences)} sequences")
        
        # Convert to numerical format
        X = np.zeros((len(sequences), self.sequence_length), dtype=np.int32)
        y = np.zeros((len(sequences), self.vocab_size), dtype=np.float32)
        
        for i, sequence in enumerate(sequences):
            for j, char in enumerate(sequence):
                X[i, j] = self.char_to_idx[char]
            y[i, self.char_to_idx[next_chars[i]]] = 1
        
        print(f"X shape: {X.shape}, y shape: {y.shape}")
        return X, y
    
    def save_preprocessor(self, filepath='preprocessor.pkl'):
        """Save preprocessor state for later use."""
        state = {
            'sequence_length': self.sequence_length,
            'char_to_idx': self.char_to_idx,
            'idx_to_char': self.idx_to_char,
            'vocab_size': self.vocab_size
        }
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath='preprocessor.pkl'):
        """Load preprocessor state."""
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        self.sequence_length = state['sequence_length']
        self.char_to_idx = state['char_to_idx']
        self.idx_to_char = state['idx_to_char']
        self.vocab_size = state['vocab_size']
        print(f"Preprocessor loaded from {filepath}")


class LSTMTextGenerator:
    """
    LSTM-based text generation model with training and generation capabilities.
    """
    
    def __init__(self, preprocessor, embedding_dim=256, lstm_units=256, 
                 dropout_rate=0.2, num_lstm_layers=2):
        """
        Initialize the LSTM model.
        
        Args:
            preprocessor (TextPreprocessor): The text preprocessor instance
            embedding_dim (int): Dimension of embedding layer
            lstm_units (int): Number of units in LSTM layers
            dropout_rate (float): Dropout rate for regularization
            num_lstm_layers (int): Number of LSTM layers to stack
        """
        self.preprocessor = preprocessor
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.num_lstm_layers = num_lstm_layers
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build the LSTM model architecture.
        """
        model = Sequential(name='LSTM_Text_Generator')
        
        # Embedding layer to learn character representations
        model.add(Embedding(
            input_dim=self.preprocessor.vocab_size,
            output_dim=self.embedding_dim,
            input_length=self.preprocessor.sequence_length,
            name='embedding_layer'
        ))
        
        # Stack multiple LSTM layers
        for i in range(self.num_lstm_layers):
            return_sequences = (i < self.num_lstm_layers - 1)
            model.add(LSTM(
                self.lstm_units,
                return_sequences=return_sequences,
                name=f'lstm_layer_{i+1}'
            ))
            model.add(Dropout(self.dropout_rate, name=f'dropout_{i+1}'))
        
        # Output layer with softmax activation for character prediction
        model.add(Dense(
            self.preprocessor.vocab_size,
            activation='softmax',
            name='output_layer'
        ))
        
        self.model = model
        
        # Print model summary
        print("\n" + "="*70)
        print("MODEL ARCHITECTURE")
        print("="*70)
        self.model.summary()
        print("="*70 + "\n")
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model with loss function and optimizer.
        
        Args:
            learning_rate (float): Learning rate for Adam optimizer
        """
        self.model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=learning_rate),
            metrics=['accuracy']
        )
        print(f"Model compiled with learning_rate={learning_rate}")
    
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=50, batch_size=128, model_name='lstm_text_gen'):
        """
        Train the model with callbacks for checkpointing and early stopping.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            model_name (str): Name for saving model checkpoints
            
        Returns:
            History object containing training metrics
        """
        # Define callbacks
        checkpoint = ModelCheckpoint(
            f'{model_name}_best.keras',
            monitor='val_loss',
            verbose=1,
            save_best_only=True,
            mode='min'
        )
        
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            verbose=1,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            verbose=1,
            min_lr=1e-6
        )
        
        print("\n" + "="*70)
        print("TRAINING STARTED")
        print("="*70)
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}")
        print("="*70 + "\n")
        
        # Train the model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[checkpoint, early_stop, reduce_lr],
            verbose=1
        )
        
        # Save training history
        history_dict = {
            'loss': [float(x) for x in self.history.history['loss']],
            'accuracy': [float(x) for x in self.history.history['accuracy']],
            'val_loss': [float(x) for x in self.history.history['val_loss']],
            'val_accuracy': [float(x) for x in self.history.history['val_accuracy']]
        }
        
        with open(f'{model_name}_history.json', 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print("\n" + "="*70)
        print("TRAINING COMPLETED")
        print("="*70)
        print(f"Final training loss: {self.history.history['loss'][-1]:.4f}")
        print(f"Final validation loss: {self.history.history['val_loss'][-1]:.4f}")
        print(f"Final training accuracy: {self.history.history['accuracy'][-1]:.4f}")
        print(f"Final validation accuracy: {self.history.history['val_accuracy'][-1]:.4f}")
        print("="*70 + "\n")
        
        return self.history
    
    def generate_text(self, seed_text, num_chars=500, temperature=1.0):
        """
        Generate text based on a seed sequence.
        
        Args:
            seed_text (str): Starting text for generation
            num_chars (int): Number of characters to generate
            temperature (float): Sampling temperature (higher = more random)
                                0.5: Conservative, predictable
                                1.0: Balanced
                                1.5: Creative, diverse
            
        Returns:
            str: Generated text
        """
        # Prepare seed text
        seed_text = seed_text.lower()
        
        # Ensure seed text is long enough
        if len(seed_text) < self.preprocessor.sequence_length:
            seed_text = seed_text * (self.preprocessor.sequence_length // len(seed_text) + 1)
        
        seed_text = seed_text[-self.preprocessor.sequence_length:]
        generated_text = seed_text
        
        print(f"\n{'='*70}")
        print(f"GENERATING TEXT (temperature={temperature})")
        print(f"{'='*70}")
        print(f"Seed text: '{seed_text}'")
        print(f"{'='*70}\n")
        
        # Generate characters one by one
        for i in range(num_chars):
            # Prepare input sequence
            x_pred = np.zeros((1, self.preprocessor.sequence_length), dtype=np.int32)
            for j, char in enumerate(seed_text):
                if char in self.preprocessor.char_to_idx:
                    x_pred[0, j] = self.preprocessor.char_to_idx[char]
            
            # Predict next character
            predictions = self.model.predict(x_pred, verbose=0)[0]
            
            # Apply temperature sampling
            predictions = np.log(predictions + 1e-10) / temperature
            predictions = np.exp(predictions)
            predictions = predictions / np.sum(predictions)
            
            # Sample next character
            next_idx = np.random.choice(len(predictions), p=predictions)
            next_char = self.preprocessor.idx_to_char[next_idx]
            
            # Update generated text and seed
            generated_text += next_char
            seed_text = seed_text[1:] + next_char
            
            # Show progress
            if (i + 1) % 50 == 0:
                print(f"Generated {i + 1}/{num_chars} characters...")
        
        return generated_text
    
    def save_model(self, filepath='lstm_model.keras'):
        """Save the trained model."""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='lstm_model.keras'):
        """Load a trained model."""
        self.model = load_model(filepath)
        print(f"Model loaded from {filepath}")


def create_sample_dataset(filepath='sample_shakespeare.txt'):
    """
    Create a sample dataset for demonstration purposes.
    This is a small excerpt from Shakespeare for testing.
    """
    sample_text = """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause—there's the respect
That makes calamity of so long life.

All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances;
And one man in his time plays many parts,
His acts being seven ages. At first the infant,
Mewling and puking in the nurse's arms;
And then the whining school-boy, with his satchel
And shining morning face, creeping like snail
Unwillingly to school. And then the lover,
Sighing like furnace, with a woeful ballad
Made to his mistress' eyebrow. Then a soldier,
Full of strange oaths, and bearded like the pard,
Jealous in honour, sudden and quick in quarrel,
Seeking the bubble reputation
Even in the cannon's mouth.
    """ * 10  # Repeat to have more training data
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(sample_text)
    
    print(f"Sample dataset created at {filepath}")
    return filepath


def main():
    """
    Main function to demonstrate the complete workflow.
    """
    print("\n" + "="*70)
    print("LSTM TEXT GENERATION SYSTEM")
    print("="*70 + "\n")
    
    # Configuration
    SEQUENCE_LENGTH = 100
    EMBEDDING_DIM = 256
    LSTM_UNITS = 256
    DROPOUT_RATE = 0.2
    NUM_LSTM_LAYERS = 2
    EPOCHS = 30
    BATCH_SIZE = 128
    VALIDATION_SPLIT = 0.2
    
    # Step 1: Create sample dataset (or use your own)
    # For real use, download Shakespeare's complete works or another text corpus
    dataset_path = create_sample_dataset()
    
    # Alternative: Use your own dataset
    # dataset_path = 'path/to/your/text/file.txt'
    
    # Step 2: Initialize preprocessor
    print("\n[1/6] Initializing Text Preprocessor...")
    preprocessor = TextPreprocessor(sequence_length=SEQUENCE_LENGTH)
    
    # Step 3: Load and preprocess text
    print("\n[2/6] Loading and Preprocessing Text...")
    text = preprocessor.load_text(dataset_path)
    if text is None:
        return
    
    text = preprocessor.clean_text(text)
    preprocessor.build_vocabulary(text)
    
    # Step 4: Create training sequences
    print("\n[3/6] Creating Training Sequences...")
    X, y = preprocessor.create_sequences()
    
    # Split into training and validation sets
    split_idx = int(len(X) * (1 - VALIDATION_SPLIT))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"Training set: {X_train.shape}, Validation set: {X_val.shape}")
    
    # Save preprocessor
    preprocessor.save_preprocessor('preprocessor.pkl')
    
    # Step 5: Build and train model
    print("\n[4/6] Building LSTM Model...")
    generator = LSTMTextGenerator(
        preprocessor,
        embedding_dim=EMBEDDING_DIM,
        lstm_units=LSTM_UNITS,
        dropout_rate=DROPOUT_RATE,
        num_lstm_layers=NUM_LSTM_LAYERS
    )
    
    generator.build_model()
    generator.compile_model(learning_rate=0.001)
    
    print("\n[5/6] Training Model...")
    print("(This may take a while depending on your hardware)")
    generator.train(
        X_train, y_train,
        X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        model_name='shakespeare_lstm'
    )
    
    # Save model
    generator.save_model('shakespeare_lstm_final.keras')
    
    # Step 6: Generate text
    print("\n[6/6] Generating Text with Different Temperatures...")
    
    seed_texts = [
        "to be or not to be",
        "all the world's a stage",
        "the quality of mercy"
    ]
    
    temperatures = [0.5, 1.0, 1.5]
    
    results = []
    for seed in seed_texts:
        for temp in temperatures:
            generated = generator.generate_text(
                seed_text=seed,
                num_chars=300,
                temperature=temp
            )
            results.append({
                'seed': seed,
                'temperature': temp,
                'generated_text': generated
            })
            print(f"\nSeed: '{seed}' | Temperature: {temp}")
            print("-" * 70)
            print(generated)
            print("\n" + "="*70 + "\n")
    
    # Save results
    with open('generated_samples.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*70)
    print("PROCESS COMPLETED!")
    print("="*70)
    print("\nGenerated files:")
    print("  - shakespeare_lstm_best.keras (best model during training)")
    print("  - shakespeare_lstm_final.keras (final model)")
    print("  - shakespeare_lstm_history.json (training history)")
    print("  - preprocessor.pkl (preprocessor state)")
    print("  - generated_samples.json (sample outputs)")
    print("="*70 + "\n")


if __name__ == "__main__":
    # Check TensorFlow availability
    try:
        print(f"TensorFlow version: {tf.__version__}")
        print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
        main()
    except NameError:
        print("\nPlease install TensorFlow to run this script:")
        print("  pip install tensorflow")
        print("\nThe script structure is complete and ready to run once TensorFlow is installed.")
