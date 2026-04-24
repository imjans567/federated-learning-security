import numpy as np
from sklearn.linear_model import LogisticRegression

def federated_average(models):
    # Extract weights
    coefs = [m.coef_ for m in models]
    intercepts = [m.intercept_ for m in models]

    # Average them
    avg_coef = np.mean(coefs, axis=0)
    avg_intercept = np.mean(intercepts, axis=0)

    # Create global model
    global_model = LogisticRegression()

    # Assign averaged weights
    global_model.coef_ = avg_coef
    global_model.intercept_ = avg_intercept
    global_model.classes_ = np.array([0, 1])

    print("Global coef sample:", global_model.coef_[0][:5])

    return global_model