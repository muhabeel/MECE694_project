"""Classifier registry: every classifier the project uses, selectable by name.

    from utils.classifiers import make_classifier, param_grid, CLASSIFIERS
    clf = make_classifier("svm", C=10)          # defaults merged with overrides
    clf.fit(X_train, y_train).predict(X_test)
    param_grid("svm")                           # [{'C': 0.1, 'gamma': 0.01}, ...]

Registered (MECE694 project plan, section 5.4):
  lda  shrinkage LDA (Ledoit-Wolf), the fast baseline used inside NSGA-II so far
  mlp  one-hidden-layer perceptron: sigmoid units, softmax output, cross-entropy
       loss with L2 penalty, mini-batch SGD with momentum (sklearn MLPClassifier)
  svm  soft-margin kernel SVM with a Gaussian (RBF) kernel (sklearn SVC, libsvm
       solves the dual QP)
  rbf  RBF network: k-means centres, shared width sigma = d_max / sqrt(2m),
       linear output weights by least squares (pseudo-inverse); RBFNetwork below

Each entry has
  defaults     the parameters used when no others are given (e.g. inside NSGA-II,
               where tuning per feature mask would be far too costly)
  grid         the documented manual grid searched in the classifier benchmark
               (experiments/benchmark_classifiers.py), nested in the outer CV
  nsga_budget  default (population, generations) for NSGA-II with this classifier
               in the fitness, scaled to its cost (see experiments/run_nsga2.py)

Every estimator is deterministic (fixed random_state): NSGA-II caches the first
score it gets for a feature mask, so a noisy fitness would corrupt the search.
Workers only ever receive (name, params), which pickle under 'spawn'.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


# --------------------------------------------------------------------------- #
# RBF network (not in scikit-learn)
# --------------------------------------------------------------------------- #
class RBFNetwork(ClassifierMixin, BaseEstimator):
    """Radial-basis-function network classifier.

    Hidden layer: m Gaussian units  phi_j(x) = exp(-|x - c_j|^2 / (2 sigma^2)),
    centres c_j from k-means on the training inputs, one shared width
    sigma = d_max / sqrt(2m) (d_max = largest distance between two centres).
    Output layer: y_hat(x) = theta_0 + sum_j theta_j phi_j(x), one output per class
    (one-hot targets), weights solved in closed form theta = pinv(Phi) Y, i.e.
    (Phi^T Phi)^-1 Phi^T Y when Phi has full column rank. Predicts the class with the
    largest output.

    m            : number of hidden units (k-means centres)
    random_state : seed of the k-means initialisation
    """

    def __init__(self, m=10, random_state=0):
        self.m = m
        self.random_state = random_state

    def _design(self, X):
        sq = ((X[:, None, :] - self.centres_[None, :, :]) ** 2).sum(axis=2)
        phi = np.exp(-sq / (2.0 * self.sigma_ ** 2))
        return np.hstack([np.ones((len(X), 1)), phi])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        m = min(self.m, len(np.unique(X, axis=0)))      # cannot have more centres than points
        km = KMeans(n_clusters=m, n_init=10, random_state=self.random_state).fit(X)
        self.centres_ = km.cluster_centers_
        if m > 1:
            diff = self.centres_[:, None, :] - self.centres_[None, :, :]
            d_max = np.sqrt((diff ** 2).sum(axis=2)).max()
        else:
            d_max = 0.0
        self.sigma_ = d_max / np.sqrt(2 * m) if d_max > 0 else 1.0
        targets = np.eye(len(self.classes_))[y_idx]
        self.weights_ = np.linalg.pinv(self._design(X)) @ targets
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X):
        return self._design(np.asarray(X, dtype=float)) @ self.weights_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


# --------------------------------------------------------------------------- #
# Factories (module level so they pickle)
# --------------------------------------------------------------------------- #
def _lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def _mlp(h=10, alpha=1e-3, learning_rate_init=0.05, momentum=0.9, max_iter=300):
    return MLPClassifier(hidden_layer_sizes=(h,), activation="logistic", solver="sgd",
                         momentum=momentum, nesterovs_momentum=False, alpha=alpha,
                         learning_rate_init=learning_rate_init, batch_size=64,
                         max_iter=max_iter, n_iter_no_change=10, tol=1e-4, random_state=0)


def _svm(C=1.0, gamma="scale"):
    return SVC(kernel="rbf", C=C, gamma=gamma)


def _rbf(m=10):
    return RBFNetwork(m=m, random_state=0)


@dataclass(frozen=True)
class ClassifierSpec:
    name: str
    label: str                      # display name for tables and figures
    build: callable                 # build(**params) -> unfitted estimator
    defaults: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)    # {param: [values]}; empty -> nothing to tune
    nsga_budget: tuple = (100, 100)             # (population, generations)


CLASSIFIERS = {
    "lda": ClassifierSpec("lda", "LDA", _lda, {}, {}, (100, 200)),
    "mlp": ClassifierSpec("mlp", "MLP", _mlp, {"h": 10}, {"h": [5, 10, 20]}, (40, 50)),
    "svm": ClassifierSpec("svm", "SVM", _svm, {"C": 1.0, "gamma": "scale"},
                          {"C": [0.1, 1.0, 10.0], "gamma": [0.01, 0.1, 1.0]}, (100, 100)),
    "rbf": ClassifierSpec("rbf", "RBF network", _rbf, {"m": 10}, {"m": [3, 5, 10]}, (100, 100)),
}


def get_spec(name):
    if name not in CLASSIFIERS:
        raise ValueError(f"unknown classifier {name!r}; choose from {sorted(CLASSIFIERS)}")
    return CLASSIFIERS[name]


def make_classifier(name, **params):
    """Unfitted estimator `name` with its defaults overridden by params."""
    spec = get_spec(name)
    return spec.build(**(spec.defaults | params))


def param_grid(name):
    """The documented tuning grid of `name` as a list of parameter dicts
    ([{}] when the classifier has nothing to tune)."""
    grid = get_spec(name).grid
    return list(ParameterGrid(grid)) if grid else [{}]


def fit_predict(name, params, X_train, y_train, X_test):
    """Fit classifier `name` (defaults + params) and predict X_test. MLP
    convergence warnings are silenced: max_iter is a fixed, documented budget."""
    clf = make_classifier(name, **(params or {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X_train, y_train)
    return clf.predict(X_test)
