from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .data import FEATURES
def build_preprocessor():
    return ColumnTransformer([("numeric",Pipeline([
      ("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())
    ]),FEATURES)],remainder="drop")
