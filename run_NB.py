"""
CS260 Lab 4: TODO description
Author:
Date:
"""

import argparse

################################################################################
# CLASSES
################################################################################

class Example:

    def __init__(self, features, label):
        """Helper class (like a struct) that stores info about each example."""
        # dictionary. key=feature name: value=feature value for this example
        self.features = features
        self.label = label # in {0, 1}

class Partition:

    def __init__(self, data, F, K):
        """Store information about a dataset"""
        # list of Examples
        self.data = data
        self.n = len(self.data)

        # dictionary. key=feature name: value=list of possible values
        self.F = F

        # number of classes
        self.K = K

################################################################################
# MAIN
################################################################################

def main():
    """
    TODO: read in the data, run Naive Bayes, make predictions about the test
    data, then print the accuracy and a confusion matrix
    """
    pass

################################################################################
# HELPER FUNCTIONS
################################################################################

def parse_args():
    """Parse command line arguments (train and test csv files)."""
    parser = argparse.ArgumentParser(description='run Naive Bayes method')

    parser.add_argument('train_filename', help='path to train csv file')
    parser.add_argument('test_filename', help='path to test csv file')

    args = parser.parse_args()

    return args

def read_csv(filename):
    """
    TODO: read the CSV file (from the str filename) into the Partition format.
    """
    pass
    # TODO return a Partition instance

if __name__ == "__main__":
    main()
