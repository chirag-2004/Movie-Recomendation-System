import numpy as np
from operator import itemgetter

class KNearestNeighbours:
    """
    Custom implementation of K-Nearest Neighbours classifier.
    """

    def __init__(self, data, target, test_point, k):
        self.data = data
        self.target = target
        self.test_point = test_point
        self.k = k

    @staticmethod
    def dist(p1, p2):
        """Returns the Euclidean distance between two points."""
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def fit(self):
        """Performs KNN classification and returns the assigned category."""
        distances = [(self.dist(self.test_point, point), i) for i, point in enumerate(self.data)]
        sorted_li = sorted(distances, key=itemgetter(0))
        indices = [index for (val, index) in sorted_li[:self.k]]
        categories = [self.target[i] for i in indices]
        counts = [(cat, categories.count(cat)) for cat in set(categories)]
        category_assigned = sorted(counts, key=itemgetter(1), reverse=True)[0][0]
        return category_assigned