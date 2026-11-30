# =========================================================
# CONFIG GLOBAL
# =========================================================

# Covariates (without M)

FEATURES = ["C", "L"]

#FEATURES =["bln_cci",	"bln_imm",	"bln_otd",	"bln_med", "sex", "age"]

#FEATURES =[ "sex", "age"]

#FEATURES =[ 'cwage', 'sex', 
#       'urban', 'married','age_30-39', 'age_40-49',
#       'age_50-59', 'age_60-69', 'age_70-79', 'age_80+', 'rel_2', 'rel_3',
#       'rel_4']

FEATURES =["bln_cci",	"bln_imm",	"bln_otd",	"bln_med", "sex", "age"]

FEATURES = ["C", "L"]


FEATURES =[ 'cwage', 'sex', 
       'urban', 'married','age_30-39', 'age_40-49',
       'age_50-59', 'age_60-69', 'age_70-79', 'age_80+', 'rel_2', 'rel_3',
       'rel_4']


# Features + Mediator
FEATURES_XM = FEATURES + ["M"]

EPSILON = 1e-3

#KSURVIVAL =[]

#KBINARY = [0,1,2,3,4,5,6,7, 8,9, 10, 11,12,13,14,15,16]


KBINARY = [1,2,3,4,5]

KBINARY = [0,1,2,3,4,5, 6,7,8,9]



#
#KBINARY = []
KSURVIVAL =[]
#TSIZE = {k: 179 for k in KSURVIVAL}
#

#KSURVIVAL =[1,2,3,4,5]
#KBINARY = [3, 4, 5]

TSIZE = dict({1:2,2: 2, 3:2,4: 2, 5:2})
#KSURVIVAL =[0,1,2,3,4,5,6,7, 8,9, 10,11, 12]
#TSIZE = {k: 5 for k in KSURVIVAL}


# =========================================================
# DEFAULT MODEL
# =========================================================

DEFAULT_MODELS = {
    "outcome": "logistic_reg",
    "b": "logistic_reg",
    "propensity": None,
    "rho": "logistic_reg",
    "population": "logistic_reg",
    "tau": "logistic_reg",
    "missing": "logistic_reg"
}

# =========================================================
# PARAMETERS RF
# =========================================================

RF_PARAMS = {
    "n_estimators": 500,
    "max_depth": 10,
    "min_samples_leaf": 20,
    "min_samples_split": 10,
    "max_features": "sqrt",
    "random_state": 42
}

TREE_PARAMS = {
    "max_depth": 5,
    "min_samples_split": 10
}

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from econml.grf import RegressionForest

from src.spline_regression import SplineLogisticClassifier, SplineRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from src.order_logit import OrdinalLogit
MODEL_REGISTRY = {

    #"logistic_reg": lambda: LogisticRegression(penalty=None),
    "logistic_reg": lambda: LogisticRegression(),
    #"logistic_reg_elastic": lambda: LogisticRegression(penalty='l2'),
    "linear_reg": lambda: LinearRegression(),
    "logistic_reg_order": lambda: OrdinalLogit(),
  

    "rf_classifier": lambda: RandomForestClassifier(**RF_PARAMS),
    "rf_regressor": lambda: RandomForestRegressor(**RF_PARAMS),

    "tree_classifier": lambda: DecisionTreeClassifier(**TREE_PARAMS),
    "tree_regressor": lambda: DecisionTreeRegressor(**TREE_PARAMS),

    "spline_classifier": lambda: SplineLogisticClassifier(),
    "spline_regressor": lambda: SplineRegressor(),

    "honest_rf_regressor": lambda: RegressionForest(
         n_estimators=500,
         max_depth=10,
         min_samples_leaf=20,
         random_state=42),
     "honest_rf_classifier": lambda: RandomForestClassifier(**RF_PARAMS),


    #"honest_rf_regressor": lambda: RegressionForest(
    #     n_estimators=500,
    #     max_depth=10,
    #     min_samples_leaf=20,
    #     random_state=42
    # ),
    # "honest_rf_classifier": lambda: RandomForestClassifier(**RF_PARAMS),

}


