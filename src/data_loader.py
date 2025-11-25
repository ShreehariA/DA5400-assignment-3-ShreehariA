import os
import glob
import random
import re
import string

class DataPreprocessor:
    def __init__(self):
        pass

    def preprocess(self, filepath):
        """
        Reads a file and returns a list of tokens.
        Extracts Subject and Body.
        """
        try:
            with open(filepath, 'r', encoding='latin-1') as f:
                content = f.read()
                
            # Simple heuristic to separate headers from body
            parts = content.split('\n\n', 1)
            if len(parts) == 2:
                headers, body = parts
            else:
                headers, body = content, ""
            
            # Extract Subject from headers
            subject = ""
            subject_match = re.search(r'^Subject: (.*)$', headers, re.MULTILINE | re.IGNORECASE)
            if subject_match:
                subject = subject_match.group(1)
            
            text = subject + " " + body
            
            # Tokenization
            text = text.lower()
            # Remove punctuation
            text = text.translate(str.maketrans('', '', string.punctuation))
            # Split by whitespace
            tokens = text.split()
            
            # Filter short words and non-alphabetic tokens
            tokens = [t for t in tokens if len(t) > 2 and t.isalpha()]
            
            return tokens
        except Exception as e:
            # print(f"Error reading {filepath}: {e}")
            return []

    def load_data(self, ham_dir, spam_dir, split_ratio=0.8):
        """
        Loads emails from ham and spam directories.
        Returns train_data and test_data.
        Each data point is a tuple (words, label).
        label: 0 for ham, 1 for spam.
        """
        data = []
        
        # Load Ham
        print(f"Loading Ham from {ham_dir}...")
        if not os.path.exists(ham_dir):
            print(f"ERROR: Ham directory does not exist: {ham_dir}")
            return [], []
            
        ham_files = glob.glob(os.path.join(ham_dir, '*'))
        print(f"Found {len(ham_files)} files in ham directory.")
        for filepath in ham_files:
            if os.path.isfile(filepath):
                words = self.preprocess(filepath)
                if words:
                    data.append((words, 0))
        
        # Load Spam
        print(f"Loading Spam from {spam_dir}...")
        if not os.path.exists(spam_dir):
            print(f"ERROR: Spam directory does not exist: {spam_dir}")
            return [], []

        spam_files = glob.glob(os.path.join(spam_dir, '*'))
        print(f"Found {len(spam_files)} files in spam directory.")
        for filepath in spam_files:
            if os.path.isfile(filepath):
                words = self.preprocess(filepath)
                if words:
                    data.append((words, 1))
        
        random.shuffle(data)
        
        split_idx = int(len(data) * split_ratio)
        train_data = data[:split_idx]
        test_data = data[split_idx:]
        
        print(f"Total data: {len(data)}")
        print(f"Train size: {len(train_data)}")
        print(f"Test size: {len(test_data)}")
        
        return train_data, test_data
