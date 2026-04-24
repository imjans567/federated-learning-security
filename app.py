import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from src.data import load_and_preprocess, split_clients, prepare_client_data
from src.model import train_model
from src.attack import model_poisoning
from src.defense import full_defense_pipeline
from src.federated import federated_average
from src.utils import evaluate

import numpy as np
import random

np.random.seed(42)
random.seed(42)

# ---------------- UI ----------------
st.set_page_config(layout="wide")

st.title("🔐 Federated Learning Security Dashboard")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Simulation Controls")

num_rounds = st.sidebar.slider("Number of Rounds", 3, 15, 5)

attack_enabled = st.sidebar.checkbox("Enable Attack", value=True)
defense_enabled = st.sidebar.checkbox("Enable Defense", value=True)

num_attackers = st.sidebar.slider("Malicious Clients", 1, 3, 1)

clip_threshold = st.sidebar.slider("Clipping Threshold", 1.0, 10.0, 5.0)

num_clients = st.sidebar.slider("Number of Clients", 2, 10, 5)

k = st.sidebar.slider(
    "Trusted Clients (k)",
    1,
    num_clients,
    max(1, num_clients - num_attackers)
)

# ---------------- LOAD DATA ----------------
X_train_global, X_test_global, y_train_global, y_test_global = load_and_preprocess("data/german_credit_data.csv")

client_splits = split_clients(X_train_global, y_train_global, num_clients)
clients = prepare_client_data(client_splits)

def run_simulation(clients, num_rounds, attack, defense, num_attackers, clip_threshold, k):
    global_model = None
    history = []

    for round_num in range(num_rounds):
        local_models = []

        # Train
        for X_train, y_train in clients:
            model = train_model(X_train, y_train, global_model)
            local_models.append(model)

        # Attack
        if attack and round_num >= 2:
            local_models = model_poisoning(
                local_models,
                malicious_indices=list(range(min(num_attackers, len(local_models))))
            )

        # Defense / Normal
        if defense:
            global_model, _ = full_defense_pipeline(
                local_models,
                clip_threshold=clip_threshold,
                k=min(k, len(local_models))
            )
        else:
            global_model = federated_average(local_models)

        # Evaluate
        acc, _ = evaluate(global_model, X_test_global, y_test_global)
        history.append(acc)

    return history

# ---------------- SIMULATION ----------------
global_model = None
performance_history = []
all_distances = []

progress_bar = st.progress(0)

for round_num in range(num_rounds):

    local_models = []

    # Train clients
    for X_train, y_train in clients:
        model = train_model(X_train, y_train, global_model)
        local_models.append(model)

    # Attack
    if attack_enabled and round_num >= 2:
        local_models = model_poisoning(
            local_models,
            malicious_indices=list(range(min(num_attackers, len(local_models))))
        )

    # Defense or normal FL
    if defense_enabled:
        global_model, distances = full_defense_pipeline(
            local_models,
            clip_threshold=clip_threshold,
            k=min(k, len(local_models))
        )
        all_distances = distances
    else:
        global_model = federated_average(local_models)
        distances = []

    # Evaluate
    acc, _ = evaluate(global_model, X_test_global, y_test_global)
    performance_history.append(acc)

    progress_bar.progress((round_num + 1) / num_rounds)

# ---------------- LAYOUT ----------------
col1, col2 = st.columns([2, 1])

# ---------------- ACCURACY CHART ----------------
with col1:
    st.subheader("📈 Accuracy Over Rounds")

    fig, ax = plt.subplots()
    ax.plot(range(1, len(performance_history)+1), performance_history, marker='o')
    ax.set_xlabel("Round")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Performance")
    ax.grid(True)

    st.pyplot(fig)

# ---------------- METRICS ----------------
with col2:
    st.subheader("📊 Summary")

    if performance_history:
        st.metric("Final Accuracy", f"{performance_history[-1]:.2f}")
        st.metric("Best Accuracy", f"{max(performance_history):.2f}")
        st.metric("Lowest Accuracy", f"{min(performance_history):.2f}")

# ---------------- SCENARIO ----------------
st.subheader("🔍 Scenario")

if not attack_enabled and not defense_enabled:
    st.info("Normal Federated Learning (No Attack, No Defense)")
elif attack_enabled and not defense_enabled:
    st.warning("⚠️ Attack Active (No Defense)")
elif attack_enabled and defense_enabled:
    st.success("🛡️ Attack + Defense Active")
else:
    st.info("Defense Active (No Attack)")

# ---------------- DISTANCE VISUAL ----------------
st.subheader("📊 Client Distances (Anomaly Detection)")

if defense_enabled and len(all_distances) > 0:

    df = pd.DataFrame({
        "Client": list(range(len(all_distances))),
        "Distance": all_distances
    })

    st.bar_chart(df.set_index("Client"))

    suspicious = int(np.argmax(all_distances))

    st.error(f"🚨 Most suspicious client: {suspicious}")

else:
    st.info("No anomaly detection data available")

# ---------------- ROUND TABLE ----------------
st.subheader("📋 Round-wise Accuracy")

if performance_history:
    df_perf = pd.DataFrame({
        "Round": list(range(1, len(performance_history)+1)),
        "Accuracy": performance_history
    })
    st.dataframe(df_perf, use_container_width=True)

# ---------------- SCENARIO COMPARISON ----------------
st.subheader("🧪 Scenario Comparison")

with st.spinner("Running comparison simulations..."):

    normal_hist = run_simulation(
        clients, num_rounds,
        attack=False, defense=False,
        num_attackers=num_attackers,
        clip_threshold=clip_threshold,
        k=k
    )

    attack_hist = run_simulation(
        clients, num_rounds,
        attack=True, defense=False,
        num_attackers=num_attackers,
        clip_threshold=clip_threshold,
        k=k
    )

    defense_hist = run_simulation(
        clients, num_rounds,
        attack=True, defense=True,
        num_attackers=num_attackers,
        clip_threshold=clip_threshold,
        k=k
    )

# ---------------- COMPARISON CHART ----------------
fig2, ax2 = plt.subplots()

ax2.plot(normal_hist, label="Normal", marker='o')
ax2.plot(attack_hist, label="Attack", marker='o')
ax2.plot(defense_hist, label="Attack + Defense", marker='o')

ax2.set_title("Scenario Comparison")
ax2.set_xlabel("Round")
ax2.set_ylabel("Accuracy")
ax2.legend()
ax2.grid(True)

st.pyplot(fig2)

# ---------------- FINAL METRICS ----------------
col1, col2, col3 = st.columns(3)

col1.metric("Normal", f"{normal_hist[-1]:.2f}")
col2.metric("Attack", f"{attack_hist[-1]:.2f}")
col3.metric("Attack + Defense", f"{defense_hist[-1]:.2f}")

# ---------------- INSIGHT ----------------
if defense_hist[-1] > attack_hist[-1]:
    st.success("✅ Defense improved model performance under attack")
else:
    st.warning("⚠️ Defense needs tuning")