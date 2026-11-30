
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

class  SplineLogisticClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_knots=5, degree=3, C=1.0, interaction_degree=2):
        self.n_knots = n_knots
        self.degree = degree
        self.C = C
        self.interaction_degree = interaction_degree

    def fit(self, X, y):
        self.model_ = Pipeline([
            ("spline", SplineTransformer(
                n_knots=self.n_knots,
                degree=self.degree,
                include_bias=False
            )),
            ("interactions", PolynomialFeatures(
                degree=self.interaction_degree,
                interaction_only=True,
                include_bias=False
            )),
            ("logistic", LogisticRegression(
                C=self.C,
                max_iter=1000
            ))
        ])
       
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)








class SplineRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_knots=5, degree=3, alpha=1.0, interaction_degree=2):
        self.n_knots = n_knots
        self.degree = degree
        self.alpha = alpha
        self.interaction_degree = interaction_degree

    def fit(self, X, y):
        self.model_ = Pipeline([
            ("spline", SplineTransformer(
                n_knots=self.n_knots,
                degree=self.degree,
                include_bias=False
            )),
            ("interactions", PolynomialFeatures(
                degree=self.interaction_degree,
                interaction_only=True,
                include_bias=False
            )),
            ("ridge", Ridge(alpha=self.alpha))
        ])
       
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)