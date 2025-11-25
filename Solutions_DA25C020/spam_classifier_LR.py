import os
import sys
import glob
import csv
from typing import List, Tuple, Optional

# from download_dataset import download_data
from data_loader import DataPreprocessor
from logistic_regression import LogisticRegressionClassifier


def print_header(title: str, char: str = "=") -> None:
    """Print a formatted header."""
    print(char * 60)
    print(title)
    print(char * 60)


def print_section(section_num: int, total: int, title: str) -> None:
    """Print a formatted section header."""
    print(f"\n[{section_num}/{total}] {title}...")
    print("-" * 60)


def validate_data_paths(ham_dir: str, spam_dir: str) -> bool:
    """
    Validate that the required data directories exist.
    
    Args:
        ham_dir: Path to ham emails directory
        spam_dir: Path to spam emails directory
        
    Returns:
        True if both directories exist, False otherwise
    """
    if not os.path.exists(ham_dir) or not os.path.exists(spam_dir):
        print(f"\nERROR: Training data not found!")
        print(f"Expected: {ham_dir}")
        print(f"Expected: {spam_dir}")
        return False
    return True


def load_and_train(
    preprocessor: DataPreprocessor,
    classifier: LogisticRegressionClassifier,
    ham_dir: str,
    spam_dir: str,
    split_ratio: float = 0.8
) -> Tuple[List, List]:
    """
    Load data and train the classifier.
    
    Args:
        preprocessor: DataPreprocessor instance
        classifier: LogisticRegressionClassifier instance
        ham_dir: Path to ham emails
        spam_dir: Path to spam emails
        split_ratio: Train/test split ratio
        
    Returns:
        Tuple of (train_data, test_data)
    """
    print_section(1, 3, "LOADING AND TRAINING MODEL")
    
    train_data, test_data = preprocessor.load_data(
        ham_dir, spam_dir, split_ratio=split_ratio
    )
    
    if not train_data:
        print("ERROR: No training data found.")
        sys.exit(1)
    
    classifier.train(train_data)
    return train_data, test_data


def evaluate_model(classifier: LogisticRegressionClassifier, test_data: List) -> None:
    """
    Evaluate the classifier on test data.
    
    Args:
        classifier: Trained classifier instance
        test_data: Test dataset
    """
    print_section(2, 3, "EVALUATING MODEL")
    classifier.evaluate(test_data)


def predict_test_emails(
    classifier: LogisticRegressionClassifier,
    preprocessor: DataPreprocessor,
    test_folder: str
) -> None:
    """
    Predict labels for emails in the test folder and save to CSV.
    
    Args:
        classifier: Trained classifier instance
        preprocessor: DataPreprocessor instance
        test_folder: Path to folder containing test emails
    """
    print_section(3, 3, "PREDICTING TEST EMAILS")
    
    if not os.path.exists(test_folder):
        print(f"\nWARNING: Test folder not found: {test_folder}")
        print("Please create a 'test' folder and add email*.txt files.")
        return
    
    pattern = os.path.join(test_folder, 'email*.txt')
    files = glob.glob(pattern)
    files.sort()
    
    if not files:
        print(f"\nNo email*.txt files found in {test_folder}/")
        return
    
    print(f"\nFound {len(files)} email(s) to classify\n")
    print_header("PREDICTIONS")
    
    results = []
    
    for filepath in files:
        filename = os.path.basename(filepath)
        words = preprocessor.preprocess(filepath)
        
        if not words:
            print(f"{filename}: ERROR - Could not process file")
            results.append([filename, "ERROR", "ERROR"])
            continue
        
        prediction = classifier.predict(words)
        label = "Spam" if prediction == 1 else "Non-Spam"
        print(f"{filename}: {prediction} ({label})")
        
        results.append([filename, prediction, label])
    
    csv_filename = 'predictions_LR.csv'
    try:
        with open(csv_filename, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Filename', 'Prediction', 'Label'])
            writer.writerows(results)
        print(f"\n✓ Results saved to: {csv_filename}")
    except Exception as e:
        print(f"\n✗ Error saving CSV: {e}")


def main() -> None:
    """Main execution function."""
    # Download dataset if needed
    # download_data()
    
    print_header("SPAM CLASSIFIER")
    
    preprocessor = DataPreprocessor()
    classifier = LogisticRegressionClassifier()
    
    data_dir = 'data'
    ham_dir = os.path.join(data_dir, 'easy_ham', 'easy_ham')
    spam_dir = os.path.join(data_dir, 'spam_2', 'spam_2')
    test_folder = os.path.join(os.path.dirname(__file__), 'test')
    
    if not validate_data_paths(ham_dir, spam_dir):
        sys.exit(1)
    
    train_data, test_data = load_and_train(
        preprocessor, classifier, ham_dir, spam_dir
    )
    
    evaluate_model(classifier, test_data)
    
    predict_test_emails(classifier, preprocessor, test_folder)


if __name__ == "__main__":
    main()