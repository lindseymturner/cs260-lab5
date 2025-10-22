"""
CS260 Lab 5: TODO description
Author: Lindsey Turner
Date: 10/21/25
Description: Implements Naive Bayes for discrete features to predict a label (e.g. sex)
"""

import argparse
import csv
from collections import OrderedDict
from NaiveBayes import NaiveBayes

################################################################################
# CLASSES
################################################################################

class Example:

    def __init__(self, features:dict, label:int):
        """Helper class (like a struct) that stores info about each example."""
        # dictionary. key=feature name: value=feature value for this example (e.g., 'workclass': 'Private')
        self.features = features
        # integer label (e.g., 0 for Male, 1 for Female)
        self.label = label 

class Partition:

    def __init__(self, data, F: dict, K: int):
        """Store information about a dataset"""
        self.data = data # list of Example objects
        self.n = len(self.data) # number of examples in this dataset

        # dictionary. key=feature name: value=list of possible values
        self.F = F

        # number of possible classes
        self.K = K


################################################################################
# MAIN
################################################################################

def main():
    """
    TODO: read in the data, run Naive Bayes, make predictions about the test
    data, then print the accuracy and a confusion matrix
    """
    args = parse_args()

    # Pick the right reader for EACH file
    train_partition = load_partition(args.train_filename)
    test_partition  = load_partition(args.test_filename)


    # check
    print("num train =", train_partition.n, ", num classes =", train_partition.K)
    print("num test  =", test_partition.n, ", num classes =", test_partition.K)


    train_male, train_female = count_labels(train_partition)
    train_total = train_partition.n
    frac_male   = train_male   / train_total
    frac_female = train_female / train_total

    print("\n--- Training set composition ---")
    print(f"Males:   {train_male} ({frac_male:.3f})")
    print(f"Females: {train_female} ({frac_female:.3f})")

    test_male, test_female = count_labels(test_partition)
    print(f"\nTest set composition:")
    print(f"Males:   {test_male}")
    print(f"Females: {test_female}")
    print(f"Total:   {test_male + test_female}")


    # TODO: later, create and evaluate model:

    nb = NaiveBayes(train_partition)
    y_true = [ex.label for ex in test_partition.data]
    y_pred = [nb.classify(ex.features) for ex in test_partition.data]

    M, acc, correct = confusion_and_accuracy(y_true, y_pred, train_partition.K)
    print(f"\nNaive Bayes Accuracy: {acc:.6f} ({correct}/{len(y_true)} correct)")
    print_confusion(M, "Naive Bayes confusion matrix")

    ber = balanced_error_rate(M)
    print(f"Balanced Error Rate (BER): {ber:.6f}")


################################################################################
# HELPER FUNCTIONS
################################################################################

def parse_args():
    """
    TODO: Parse command line arguments (train and test files).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-r', '--train_filename', type=str, required=True,
        help='path to train CSV or arff file')
    parser.add_argument('-e', '--test_filename',  type=str, required=True,
        help='path to test CSV or arff file')

    # TODO return arguments
    return parser.parse_args()

def read_csv(filename):
    """
    TODO: read the CSV file (from the str filename) into the Partition format.
      - label is 'sex' (0=Male, 1=Female)
      - all other columns are discrete features
    """
    data = []
    F = OrderedDict() # feature name -> list of all possible values seen (keeps order)

    with open(filename, newline='') as f:
        rdr = csv.reader(f)
        header = [h.strip() for h in next(rdr)] # get column names, trim whitespace
        # Verify expected label column exists
        if 'sex' not in header:
            raise ValueError("Expected 'sex' column as label")
        # Initialize empty value lists for each feature (excluding the label)
        for h in header:
            if h != 'sex':
                F[h] = []               # keep order

        seen = {h: set() for h in F} # track which values have been seen already

        # Iterate through all rows of the CSV
        for row in rdr:
            row = [c.strip() for c in row] # clean whitespace from each cell
            rowd = dict(zip(header, row)) # map header -> value

            x = OrderedDict() # store features for this example
            for feat in F:
                v = rowd[feat]
                x[feat] = v
                # record new unique feature value
                if v not in seen[feat]:
                    F[feat].append(v)
                    seen[feat].add(v)

            # convert label to integer
            sex_value = rowd['sex']
            if sex_value.lower() == 'male':
                y = 0
            elif sex_value.lower() == 'female':
                y = 1
            else:
                raise ValueError(f"Unexpected sex value: {sex_value}")
            data.append(Example(x, y))              # store as Example object
    return Partition(data, F, 2) # binary classification (K=2)


    # TODO return a Partition instance

def read_arff(filename):
    """
    Read arff file into Partition format.
    Assumes each @attribute is of the form: @attribute <name> {v1, v2, ...} 
    and there is a final '@data' section with rows: <feat_1>,...,<feat_J>,<class>.
    """
    with open(filename, 'r') as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith('%')]

    F = OrderedDict()
    data = []
    class_vals = None
    class_name = None

    i = 0
    # Parse header
    while i < len(lines) and not lines[i].lower().startswith('@data'):
        line = lines[i]
        if line.lower().startswith('@attribute'):
            # Example: @attribute 'class' {0,1,2,3,4,5,6}
            parts = line.split('{')
            attr_part = parts[0].strip().split()
            name = attr_part[1].strip("'\"")   # remove quotes
            values = [v.strip(' ,}') for v in parts[1].split(',') if v.strip(' ,}')]

            if name.lower() == 'class':
                class_name = name
                class_vals = values
            else:
                F[name] = values
        i += 1

    # Validate
    if class_vals is None:
        raise ValueError("No '@attribute class {...}' found in ARFF file.")

    K = len(class_vals)
    class_index = {v: idx for idx, v in enumerate(class_vals)}

    # Skip "@data" line
    while i < len(lines) and not lines[i].lower().startswith('@data'):
        i += 1
    i += 1

    # Parse examples
    for line in lines[i:]:
        tokens = [t.strip() for t in line.split(',')]
        X_dict = {}
        for j, feature_name in enumerate(F):
            X_dict[feature_name] = tokens[j]
        label_str = tokens[-1]
        if label_str not in class_index:
            raise ValueError(f"Label '{label_str}' not in class set {class_vals}")
        label = class_index[label_str]
        data.append(Example(X_dict, label))

    return Partition(data, F, K) 


def count_labels(partition):
    """Return (#male, #female) for a dataset where 0=Male, 1=Female."""
    male = sum(1 for ex in partition.data if ex.label == 0)
    female = partition.n - male
    return male, female

def load_partition(path: str):
    """Dispatch to read_csv/read_arff based on file extension."""
    p = path.lower()
    if p.endswith(".arff"):
        return read_arff(path)
    elif p.endswith(".csv"):
        return read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")
    

# Confusion + accuracy
def confusion_and_accuracy(y_true, y_pred, K):
    """Return (confusion_matrix, accuracy, correct_count) for K classes."""
    M = [[0]*K for _ in range(K)]
    correct = 0
    for t,p in zip(y_true, y_pred):
        M[t][p] += 1
        correct += int(t == p)
    acc = correct / len(y_true) if y_true else 0.0
    return M, acc, correct

def print_confusion(M, title="Confusion matrix"):
    """print a confusion matrix with class indices as headers."""
    K = len(M)
    print(f"\n{title}\n      prediction")
    print("    " + " ".join(f"{j:>3}" for j in range(K)))
    print("   " + "-"*(4*K-1))
    for i in range(K):
        row = " ".join(f"{M[i][j]:>3}" for j in range(K))
        print(f"{i:>2}| {row}")
    
def balanced_error_rate(M):
    """BER = average over classes of (1 - recall_k); lower is better."""
    K = len(M)
    # Handle general multiclass: BER = average over classes of (1 - recall_k)
    errs = []
    for k in range(K):
        denom = sum(M[k])  # total actual of class k
        if denom == 0:
            continue  # skip empty classes
        recall_k = M[k][k] / denom
        errs.append(1 - recall_k)
    return sum(errs) / len(errs) if errs else 0.0


if __name__ == "__main__":
    main()
