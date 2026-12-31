"""Lasso regressor. L1 regularization; produces sparse solutions, good for feature selection."""
from sklearn.linear_model import Lasso

framework = "sklearn"
model_type = "linear"
main_method = "MyModel"
batch_size = 512
output_classes = 1
category = "tabular_regression"
num_feature_points = 17


def MyModel():
    # Features and target arrive z-scored, so a feature's pull on the fit is at most 1:
    # sklearn's default alpha=1.0 drops every feature.
    return Lasso(alpha=0.05, random_state=42)
