def train_model(X_train, y_train, global_model=None):
    from sklearn.linear_model import LogisticRegression
    
    model = LogisticRegression(class_weight='balanced', max_iter=200, solver='lbfgs')
    
    if global_model is not None:
        model.coef_ = global_model.coef_
        model.intercept_ = global_model.intercept_
        model.classes_ = global_model.classes_
    
    model.fit(X_train, y_train)
    
    return model

