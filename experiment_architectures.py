"""
LSTM Text Generator - Architecture Experiments
===============================================
This script demonstrates different LSTM architectures and compares their performance.
"""

import numpy as np
import json
from lstm_text_generator import TextPreprocessor, LSTMTextGenerator, create_sample_dataset

try:
    import tensorflow as tf
    from tensorflow.keras.layers import Bidirectional, LSTM, GRU
except ImportError:
    print("TensorFlow not installed. Please install: pip install tensorflow")


class ExperimentalLSTMGenerator(LSTMTextGenerator):
    """
    Extended LSTM generator with experimental architectures.
    """
    
    def build_bidirectional_model(self):
        """Build a bidirectional LSTM model for better context understanding."""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, LSTM, Dropout, Embedding, Bidirectional
        
        model = Sequential(name='Bidirectional_LSTM')
        
        model.add(Embedding(
            input_dim=self.preprocessor.vocab_size,
            output_dim=self.embedding_dim,
            input_length=self.preprocessor.sequence_length
        ))
        
        for i in range(self.num_lstm_layers):
            return_sequences = (i < self.num_lstm_layers - 1)
            model.add(Bidirectional(LSTM(
                self.lstm_units,
                return_sequences=return_sequences
            )))
            model.add(Dropout(self.dropout_rate))
        
        model.add(Dense(self.preprocessor.vocab_size, activation='softmax'))
        
        self.model = model
        print("\nBidirectional LSTM Model Built")
        self.model.summary()
        return model
    
    def build_gru_model(self):
        """Build a GRU-based model (faster alternative to LSTM)."""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, GRU, Dropout, Embedding
        
        model = Sequential(name='GRU_Text_Generator')
        
        model.add(Embedding(
            input_dim=self.preprocessor.vocab_size,
            output_dim=self.embedding_dim,
            input_length=self.preprocessor.sequence_length
        ))
        
        for i in range(self.num_lstm_layers):
            return_sequences = (i < self.num_lstm_layers - 1)
            model.add(GRU(
                self.lstm_units,
                return_sequences=return_sequences
            ))
            model.add(Dropout(self.dropout_rate))
        
        model.add(Dense(self.preprocessor.vocab_size, activation='softmax'))
        
        self.model = model
        print("\nGRU Model Built")
        self.model.summary()
        return model
    
    def build_deep_model(self, num_layers=4):
        """Build a deeper LSTM model with more layers."""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, LSTM, Dropout, Embedding
        
        model = Sequential(name=f'Deep_LSTM_{num_layers}_layers')
        
        model.add(Embedding(
            input_dim=self.preprocessor.vocab_size,
            output_dim=self.embedding_dim,
            input_length=self.preprocessor.sequence_length
        ))
        
        for i in range(num_layers):
            return_sequences = (i < num_layers - 1)
            # Decreasing units in deeper layers
            units = self.lstm_units // (2 ** (i // 2))
            model.add(LSTM(units, return_sequences=return_sequences))
            model.add(Dropout(self.dropout_rate))
        
        model.add(Dense(self.preprocessor.vocab_size, activation='softmax'))
        
        self.model = model
        print(f"\nDeep LSTM Model Built ({num_layers} layers)")
        self.model.summary()
        return model


def run_experiments():
    """
    Run experiments with different architectures and compare results.
    """
    print("\n" + "="*70)
    print("LSTM ARCHITECTURE EXPERIMENTS")
    print("="*70 + "\n")
    
    # Configuration
    SEQUENCE_LENGTH = 100
    EPOCHS = 20
    BATCH_SIZE = 128
    
    # Prepare data
    dataset_path = create_sample_dataset('sample_text.txt')
    preprocessor = TextPreprocessor(sequence_length=SEQUENCE_LENGTH)
    
    text = preprocessor.load_text(dataset_path)
    text = preprocessor.clean_text(text)
    preprocessor.build_vocabulary(text)
    
    X, y = preprocessor.create_sequences()
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Experiment configurations
    experiments = [
        {
            'name': 'Baseline_LSTM',
            'build_fn': 'build_model',
            'params': {'lstm_units': 256, 'num_lstm_layers': 2}
        },
        {
            'name': 'Small_LSTM',
            'build_fn': 'build_model',
            'params': {'lstm_units': 128, 'num_lstm_layers': 1}
        },
        {
            'name': 'Large_LSTM',
            'build_fn': 'build_model',
            'params': {'lstm_units': 512, 'num_lstm_layers': 2}
        },
        {
            'name': 'Deep_LSTM',
            'build_fn': 'build_deep_model',
            'params': {'lstm_units': 256, 'num_lstm_layers': 4}
        },
        {
            'name': 'Bidirectional_LSTM',
            'build_fn': 'build_bidirectional_model',
            'params': {'lstm_units': 256, 'num_lstm_layers': 2}
        },
        {
            'name': 'GRU_Model',
            'build_fn': 'build_gru_model',
            'params': {'lstm_units': 256, 'num_lstm_layers': 2}
        }
    ]
    
    results = []
    
    for exp in experiments:
        print(f"\n{'='*70}")
        print(f"EXPERIMENT: {exp['name']}")
        print(f"{'='*70}\n")
        
        # Create model
        generator = ExperimentalLSTMGenerator(
            preprocessor,
            embedding_dim=256,
            dropout_rate=0.2,
            **exp['params']
        )
        
        # Build appropriate architecture
        if exp['build_fn'] == 'build_model':
            generator.build_model()
        elif exp['build_fn'] == 'build_deep_model':
            generator.build_deep_model(num_layers=exp['params']['num_lstm_layers'])
        elif exp['build_fn'] == 'build_bidirectional_model':
            generator.build_bidirectional_model()
        elif exp['build_fn'] == 'build_gru_model':
            generator.build_gru_model()
        
        generator.compile_model(learning_rate=0.001)
        
        # Train
        history = generator.train(
            X_train, y_train,
            X_val, y_val,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            model_name=exp['name']
        )
        
        # Generate sample
        sample = generator.generate_text(
            seed_text="to be or not to be",
            num_chars=200,
            temperature=1.0
        )
        
        # Save results
        result = {
            'name': exp['name'],
            'params': exp['params'],
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'final_train_acc': float(history.history['accuracy'][-1]),
            'final_val_acc': float(history.history['val_accuracy'][-1]),
            'sample_output': sample,
            'model_params': generator.model.count_params()
        }
        results.append(result)
        
        print(f"\nResults for {exp['name']}:")
        print(f"  Final validation loss: {result['final_val_loss']:.4f}")
        print(f"  Final validation accuracy: {result['final_val_acc']:.4f}")
        print(f"  Total parameters: {result['model_params']:,}")
    
    # Save comparison results
    with open('experiment_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Print comparison
    print("\n" + "="*70)
    print("EXPERIMENT COMPARISON")
    print("="*70)
    print(f"{'Model':<25} {'Val Loss':<12} {'Val Acc':<12} {'Params':<12}")
    print("-" * 70)
    
    for result in results:
        print(f"{result['name']:<25} "
              f"{result['final_val_loss']:<12.4f} "
              f"{result['final_val_acc']:<12.4f} "
              f"{result['model_params']:<12,}")
    
    print("="*70)
    
    # Find best model
    best_model = min(results, key=lambda x: x['final_val_loss'])
    print(f"\nBest Model: {best_model['name']}")
    print(f"  Validation Loss: {best_model['final_val_loss']:.4f}")
    print(f"  Validation Accuracy: {best_model['final_val_acc']:.4f}")
    print("\nSample Output:")
    print("-" * 70)
    print(best_model['sample_output'])
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        print(f"TensorFlow version: {tf.__version__}")
        run_experiments()
    except NameError:
        print("Please install TensorFlow: pip install tensorflow")
