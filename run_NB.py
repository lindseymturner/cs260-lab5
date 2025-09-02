"""
CS260 Lab 5: TODO description
Author:
Date:
"""

################################################################################
# CLASSES
################################################################################

class Example:

    def __init__(self, features, label):
        """Helper class (like a struct) that stores info about each example."""
        # dictionary. key=feature name: value=feature value for this example
        self.features = features
        self.label = label # in {0, 1, 2, ..., K-1}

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
    """
    TODO: Parse command line arguments (train and test files).
    """
    pass
    # TODO return arguments

def read_csv(filename):
    """
    TODO: read the CSV file (from the str filename) into the Partition format.
    """
    pass
    # TODO return a Partition instance

def read_arff(filename):
    """
    TODO: read the arff file (from the str filename) into the Partition format.
    """
    pass
    # TODO return a Partition instance

if __name__ == "__main__":
    main()
