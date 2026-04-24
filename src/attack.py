def model_poisoning(models, malicious_indices):
    for i in malicious_indices:
        models[i].coef_ *= -2
        models[i].intercept_ *= -2
    return models