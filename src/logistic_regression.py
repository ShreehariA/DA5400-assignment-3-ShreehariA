import math
import random

class LogisticRegressionClassifier:
    def __init__(self, learning_rate=0.01, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = []
        self.bias = 0.0
        self.vocab = {} # word -> index
        self.vocab_size = 0

    def sigmoid(self, z):
        # Clip z to avoid overflow
        if z > 500: return 1.0
        if z < -500: return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    def build_vocab(self, data):
        """
        Builds vocabulary from data.
        """
        unique_words = set()
        for words, label in data:
            unique_words.update(words)
        
        self.vocab = {word: i for i, word in enumerate(unique_words)}
        self.vocab_size = len(self.vocab)
        print(f"Logistic Regression Vocabulary Size: {self.vocab_size}")

    def text_to_vector(self, words):
        """
        Converts a list of words to a sparse feature vector (indices of present words).
        Returns a set of indices for efficiency.
        """
        indices = set()
        for word in words:
            if word in self.vocab:
                indices.add(self.vocab[word])
        return indices

    def train(self, train_data):
        """
        Trains the Logistic Regression model using Gradient Descent.
        """
        print("Training Logistic Regression Classifier...")
        self.build_vocab(train_data)
        
        # Initialize weights
        self.weights = [0.0] * self.vocab_size
        self.bias = 0.0
        
        # Pre-convert data to feature sets for speed
        print("Vectorizing training data...")
        vectorized_data = []
        for words, label in train_data:
            indices = self.text_to_vector(words)
            vectorized_data.append((indices, label))
        
        m = len(train_data)
        
        print(f"Starting Gradient Descent for {self.num_iterations} iterations...")
        for i in range(self.num_iterations):
            dw = [0.0] * self.vocab_size
            db = 0.0
            
            total_loss = 0.0
            
            for indices, y in vectorized_data:
                # Forward pass: z = w.x + b
                # Since x is sparse (1 at indices, 0 elsewhere), dot product is sum of weights at indices
                z = self.bias
                for idx in indices:
                    z += self.weights[idx]
                
                a = self.sigmoid(z)
                
                # Loss (Binary Cross Entropy) - optional for monitoring
                # epsilon = 1e-15
                # total_loss += -(y * math.log(a + epsilon) + (1 - y) * math.log(1 - a + epsilon))
                
                # Backward pass
                dz = a - y
                
                # Gradients
                db += dz
                for idx in indices:
                    dw[idx] += dz
            
            # Average gradients
            db /= m
            for idx in range(self.vocab_size):
                dw[idx] /= m
            
            # Update weights
            self.bias -= self.learning_rate * db
            for idx in range(self.vocab_size):
                self.weights[idx] -= self.learning_rate * dw[idx]
            
            if (i + 1) % 100 == 0:
                print(f"Iteration {i+1}/{self.num_iterations} completed.")

    def predict(self, words):
        """
        Predicts class (0 or 1).
        """
        indices = self.text_to_vector(words)
        z = self.bias
        for idx in indices:
            z += self.weights[idx]
        
        prob = self.sigmoid(z)
        return 1 if prob >= 0.5 else 0

    def evaluate(self, test_data):
        """
        Evaluates the classifier.
        """
        print("Evaluating Logistic Regression...")
        correct = 0
        total = len(test_data)
        
        if total == 0: return 0.0

        true_pos = 0
        false_pos = 0
        true_neg = 0
        false_neg = 0
        
        for words, label in test_data:
            prediction = self.predict(words)
            if prediction == label:
                correct += 1
            
            if prediction == 1 and label == 1:
                true_pos += 1
            elif prediction == 1 and label == 0:
                false_pos += 1
            elif prediction == 0 and label == 0:
                true_neg += 1
            elif prediction == 0 and label == 1:
                false_neg += 1
        
        accuracy = correct / total
        print(f"Accuracy: {accuracy:.4f}")
        
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        return accuracy
