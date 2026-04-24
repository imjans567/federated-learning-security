import numpy as np
from sklearn.linear_model import LogisticRegression

# -----------------------------
# 1. Adaptive Clipping
# -----------------------------
def adaptive_clip_model(model, threshold=7.0):
    model.coef_ = np.clip(model.coef_, -threshold, threshold)
    model.intercept_ = np.clip(model.intercept_, -threshold, threshold)
    return model


def apply_clipping(models, threshold=7.0):
    return [adaptive_clip_model(m, threshold) for m in models]


# -----------------------------
# 2. Anomaly Detection (Top-K)
# -----------------------------
def anomaly_detection(models, k=None):
    coefs = np.array([m.coef_ for m in models])

    median = np.median(coefs, axis=0)

    distances = np.array([
        np.linalg.norm(c - median) for c in coefs
    ])

    sorted_indices = distances.argsort()

    # 🔥 Always remove ONLY top suspicious clients
    num_remove = max(1, len(models) // 3)

    trusted_indices = sorted_indices[:-1]

    trusted = [models[i] for i in trusted_indices]

    print("Distances:", distances)
    print("Removed clients:", sorted_indices[-1])

    return trusted, distances, trusted_indices

# -----------------------------
# 3. Aggregation
# -----------------------------
def weighted_aggregation(models, weights=None):
    if len(models) == 0:
        raise ValueError("No models to aggregate")

    if weights is None:
        weights = np.ones(len(models))

    weights = weights / np.sum(weights)

    coefs = np.array([m.coef_ for m in models])
    intercepts = np.array([m.intercept_ for m in models])

    avg_coef = np.sum(coefs * weights[:, None, None], axis=0)
    avg_intercept = np.sum(intercepts * weights[:, None], axis=0)

    model = LogisticRegression()
    model.coef_ = avg_coef
    model.intercept_ = avg_intercept
    model.classes_ = np.array([0, 1])

    return model


# -----------------------------
# 4. FULL DEFENSE PIPELINE
# -----------------------------
def full_defense_pipeline(models, clip_threshold=10.0, k=None):

    # Step 1: Clipping
    clipped_models = apply_clipping(models, clip_threshold)

    # Step 2: Anomaly Detection
    trusted_models, distances, trusted_indices = anomaly_detection(clipped_models, k)

    # ✅ SAFETY FIX
    if len(trusted_models) == 0:
        print("⚠️ No trusted models — falling back to ALL models")
        trusted_models = clipped_models
        trusted_indices = np.arange(len(models))

    trusted_distances = distances[trusted_indices]

    # Step 3: Weighted Aggregation

    trusted_weights = 1 / (trusted_distances + 1e-6)

    defended_model = weighted_aggregation(trusted_models, trusted_weights)

    return defended_model, distances