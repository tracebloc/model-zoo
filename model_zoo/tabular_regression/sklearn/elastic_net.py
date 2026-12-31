"""ElasticNet regressor. L1 + L2 regularization; pick when you want sparsity with stability."""
from sklearn.linear_model import ElasticNet

framework = "sklearn"
model_type = "linear"
main_method = "MyModel"
batch_size = 512
output_classes = 1
category = "tabular_regression"
num_feature_points = 17


def MyModel():
    # Features and target arrive z-scored, so a feature's pull on the fit is at most 1:
    # sklearn's default alpha=1.0 drops every feature correlated below 0.5.
    return ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=42)
