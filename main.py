import copy
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.data import load_and_preprocess, split_clients

# ---------------- CONFIG ----------------
attack_enabled = True
defense_enabled = True
num_attackers = 1
NUM_ROUNDS = 10
num_clients = 5

performance_history = []

# ---------------- DATA ----------------
X_train_global, X_test_global, y_train_global, y_test_global = load_and_preprocess(
    "data/german_credit_data.csv"
)

clients = split_clients(X_train_global, y_train_global, num_clients)

# ---------------- MODEL ----------------
global_model = LogisticRegression(random_state=42, max_iter=200)

# ---------------- FUNCTIONS ----------------
def evaluate(model, X, y):
    y_pred = model.predict(X)
    return np.mean(y_pred == y), None

def train_model(X_train, y_train, model):
    local_model = copy.deepcopy(model)
    local_model.fit(X_train, y_train)
    return local_model

def model_poisoning(local_models, malicious_indices):
    for i in malicious_indices:
        local_models[i].coef_ *= -2
        local_models[i].intercept_ *= -2
    return local_models

def federated_average(local_models):
    averaged_model = copy.deepcopy(local_models[0])

    averaged_model.coef_ = np.mean(
        [m.coef_ for m in local_models], axis=0
    )
    averaged_model.intercept_ = np.mean(
        [m.intercept_ for m in local_models], axis=0
    )

    return averaged_model

def full_defense_pipeline(local_models, k):
    avg_model = federated_average(local_models)

    distances = []
    for model in local_models:
        dist = np.linalg.norm(model.coef_ - avg_model.coef_)
        dist += np.linalg.norm(model.intercept_ - avg_model.intercept_)
        distances.append(dist)

    distances = np.array(distances)
    sorted_indices = distances.argsort()

    trusted_indices = sorted_indices[:k]
    trusted_models = [local_models[i] for i in trusted_indices]

    defended_model = federated_average(trusted_models)

    return defended_model, distances

def smooth_update(prev_model, new_model, alpha=0.7):
    if prev_model is None:
        return new_model

    new_model.coef_ = (
        alpha * prev_model.coef_ + (1 - alpha) * new_model.coef_
    )
    new_model.intercept_ = (
        alpha * prev_model.intercept_ + (1 - alpha) * new_model.intercept_
    )

    return new_model

# ---------------- TRAINING LOOP ----------------
for round_num in range(NUM_ROUNDS):
    print(f"\n--- Round {round_num+1} ---")

    local_models = []

    # Train clients
    for X_train, y_train in clients:
        model = train_model(X_train, y_train, global_model)
        local_models.append(model)

    # Attack
    if attack_enabled and round_num >= 2:
        local_models = model_poisoning(local_models, [0])
        print("🔥 Attack applied")

    # Aggregation
    if defense_enabled:
        new_model, distances = full_defense_pipeline(
            local_models,
            k=len(local_models) - num_attackers
        )
    else:
        new_model = federated_average(local_models)
        distances = []

    # 🔥 APPLY SMOOTHING (ALWAYS)
    global_model = smooth_update(global_model, new_model)

    # Evaluate AFTER update
    acc, _ = evaluate(global_model, X_test_global, y_test_global)
    performance_history.append(acc)

    print(f"Accuracy: {acc}")

