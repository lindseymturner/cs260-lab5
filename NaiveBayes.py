"""
CS260 Lab 5 — Naive Bayes (discrete features)
Author: Lindsey Turner
Date: 2025-10-21

Implements a multiclass Naive Bayes classifier for discrete/categorical features.
Training happens entirely in the constructor:
  - log priors:       self.log_prior[k]               = log P(y = k)
  - log likelihoods:  self.log_lik[k][feat][val]      = log P(x_j = val | y = k)
Both use Laplace(1) smoothing for the likelihoods (priors use MLE unless specified).
"""

from collections import defaultdict
import math

class NaiveBayes:
    '''
    partition : any
            The training Partition object (must expose .data, .F, .K, .n).
    log_prior : List[float]
        log P(y = k) for k in [0..K-1].
    log_lik : List[Dict[str, Dict[str, float]]]
        Nested dicts: class -> feature -> value -> log P(x=value | y=class).
    '''
    def __init__(self, partition):
        """
        TODO: inside the constructor, set up all probabilities that will be
        necessary for classifying an example later on

        Train the Naive Bayes model by computing log priors and
        Laplace-smoothed log likelihoods from the training partition.

        partition : Partition
            Training data container with fields:
              - data : List[Example] (each Example has .features dict and .label int)
              - F    : Dict[str, List[str]] mapping feature -> allowed values
              - K    : int number of classes
              - n    : int number of training examples
        
        """
        self.partition = partition
        K = partition.K
        F = partition.F  # dict: feature -> list[str] of possible values

        # Class counts and log priors
        class_counts = [0] * K
        for ex in partition.data:
            class_counts[ex.label] += 1
        N = partition.n
        self.log_prior = [math.log(class_counts[k] / N) for k in range(K)]

        # Conditional counts: count(x_j=v, y=k)
        # counts[k][feat][val] = integer count
        counts = [defaultdict(lambda: defaultdict(int)) for _ in range(K)]
        for ex in partition.data:
            y = ex.label
            for feat, val in ex.features.items():
                counts[y][feat][val] += 1

        # Convert to Laplace-smoothed log-likelihoods
        # self.log_lik[k][feat][val] = log p(x_j=val | y=k)
        self.log_lik = [defaultdict(dict) for _ in range(K)]
        for k in range(K):
            Nk = class_counts[k]
            for feat, values in F.items():
                Vj = len(values)  # number of possible values feature j can take
                for v in values:
                    c = counts[k][feat].get(v, 0)
                    # Laplace(1): avoid zeros
                    p = (c + 1.0) / (Nk + Vj)
                    self.log_lik[k][feat][v] = math.log(p)


    def classify(self, x_test) -> int:
        """
        TODO: based on the dictionary of features x_test, return the most
        likely class (integer)

        Return the most likely class index for the provided feature dictionary.

        Computes:
            argmax_k [ log P(y=k) + sum_j log P(x_j | y=k) ].

        If a test value was unseen for a given feature/class, we back off to the smallest log-likelihood
        available in that feature's table for the class.

        x_test : Dict[str, str]
            Feature dictionary for a single example, mapping feature name -> value.

        Returns:
        int
            Predicted class label in [0..K-1].
        """
        K = self.partition.K
        scores = [0.0] * K
        for k in range(K):
            s = self.log_prior[k]
            for feat, val in x_test.items():
                if feat not in self.log_lik[k]:
                    continue
                table = self.log_lik[k][feat]
                s += table.get(val, min(table.values()))
            scores[k] = s
        return max(range(K), key=lambda i: scores[i])
        # return the class with the highest log-score
        
