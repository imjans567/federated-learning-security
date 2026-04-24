from posixpath import split

from matplotlib.pylab import test
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(path):
    df = pd.read_csv(path)
    df = df.drop('Unnamed: 0', axis=1)

    df.fillna("unknown", inplace=True)
    df['Risk'] = df['Risk'].map({'good': 1, 'bad': 0})

    df = pd.get_dummies(df, drop_first=True)

    # Scale
    scaler = StandardScaler()
    df[['Age', 'Credit amount', 'Duration']] = scaler.fit_transform(
        df[['Age', 'Credit amount', 'Duration']]
    )

    # Split features and labels
    X = df.drop('Risk', axis=1)
    y = df['Risk']

    # GLOBAL split (VERY IMPORTANT)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test

def split_clients(X_train, y_train, num_clients=5):
    X_splits = np.array_split(X_train, num_clients)
    y_splits = np.array_split(y_train, num_clients)

    return list(zip(X_splits, y_splits))

def prepare_client_data(client_splits):
    clients = []

    for X, y in client_splits:
        clients.append((X, y))  # no test split here

    return clients