import math
from collections import defaultdict

class NaiveBayesClassifier:
    def __init__(self):
        self.vocab = set()
        self.word_counts = {'spam': defaultdict(int), 'ham': defaultdict(int)}
        self.class_counts = {'spam': 0, 'ham': 0}
        self.priors = {'spam': 0.0, 'ham': 0.0}
        self.cond_probs = {'spam': {}, 'ham': {}}

    def train(self, train_data):
        """
        Trains the Naive Bayes classifier.
        train_data: list of tuples (words, label)
        """
        print("Training Naive Bayes Classifier...")
        self.class_counts['ham'] = 0
        self.class_counts['spam'] = 0
        self.word_counts['ham'].clear()
        self.word_counts['spam'].clear()
        self.vocab.clear()
        
        for words, label in train_data:
            label_str = 'spam' if label == 1 else 'ham'
            self.class_counts[label_str] += 1
            for word in words:
                self.vocab.add(word)
                self.word_counts[label_str][word] += 1
        
        total_docs = self.class_counts['ham'] + self.class_counts['spam']
        if total_docs == 0:
            print("Error: No training data provided.")
            return

        self.priors['ham'] = math.log(self.class_counts['ham'] / total_docs)
        self.priors['spam'] = math.log(self.class_counts['spam'] / total_docs)
        
        vocab_size = len(self.vocab)
        print(f"Vocabulary size: {vocab_size}")
        
        # Calculate conditional probabilities with Laplace smoothing
        for label in ['ham', 'spam']:
            total_words_in_class = sum(self.word_counts[label].values())
            denominator = total_words_in_class + vocab_size
            
            for word in self.vocab:
                count = self.word_counts[label].get(word, 0)
                # P(w|c) = (count(w, c) + 1) / (count(c) + |V|)
                self.cond_probs[label][word] = math.log((count + 1) / denominator)
            
            # Store a default probability for unknown words during prediction
            self.cond_probs[label]['<UNK>'] = math.log(1 / denominator)

    def predict(self, words):
        """
        Predicts the class for a list of words.
        Returns 1 for spam, 0 for ham.
        """
        scores = {'ham': self.priors['ham'], 'spam': self.priors['spam']}
        
        for word in words:
            if word in self.vocab:
                scores['ham'] += self.cond_probs['ham'][word]
                scores['spam'] += self.cond_probs['spam'][word]
            else:
                # Ignore unknown words (standard Bag of Words NB approach)
                pass
        
        return 1 if scores['spam'] > scores['ham'] else 0

    def evaluate(self, test_data):
        """
        Evaluates the classifier on test data.
        """
        print("Evaluating...")
        correct = 0
        total = len(test_data)
        
        if total == 0:
            print("No test data to evaluate.")
            return 0.0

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
