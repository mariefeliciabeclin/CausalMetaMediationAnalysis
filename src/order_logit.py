print("ORDER_LOGIT MODULE LOADED")
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
import numpy as np

class OrdinalLogit(BaseEstimator, ClassifierMixin):
    def __init__(self):
        self.models = []

    def fit(self, X, y):
        self.models = []
        self.classes_ = np.sort(np.unique(y))

        for k in self.classes_[:-1]:
            y_bin = (y > k).astype(int)
            model = LogisticRegression(max_iter=1000)
            model.fit(X, y_bin)
            self.models.append(model)

        return self

    def predict(self, X):
        probs = np.column_stack([
        m.predict_proba(X)[:, 1] for m in self.models
        ])

    # bornes : P(Y > -∞)=1 et P(Y > +∞)=0
        probs = np.hstack([
        np.ones((probs.shape[0], 1)),
        probs,
        np.zeros((probs.shape[0], 1))
        ])

    # probabilités des classes
        class_probs = probs[:, :-1] - probs[:, 1:]

    # E[Y|X] = Σ_j j P(Y=j|X)
        return class_probs @ self.classes_

  