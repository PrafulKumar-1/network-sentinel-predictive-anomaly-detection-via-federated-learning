import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
import tensorflow as tf
import flwr as fl

# Generate synthetic network traffic data
def generate_synthetic_data(n_samples=1000):
    normal_traffic = np.random.normal(loc=100, scale=20, size=(int(0.9 * n_samples), 4))
    anomalous_traffic = np.random.uniform(low=0, high=300, size=(int(0.1 * n_samples), 4))
    data = np.vstack((normal_traffic, anomalous_traffic))
    labels = np.concatenate((np.zeros(int(0.9 * n_samples)), np.ones(int(0.1 * n_samples))))
    df = pd.DataFrame(data, columns=['feature1', 'feature2', 'feature3', 'feature4'])
    df['label'] = labels
    return df

# Preprocess the data
def preprocess_data(df):
    X = df.drop('label', axis=1)
    y = df['label']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

# Define the Isolation Forest model
def create_model():
    model = IsolationForest(n_estimators=100, contamination='auto', random_state=42)
    return model

# Federated Learning Client
class NetworkSentinelClient(fl.client.NumPyClient):
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.model = create_model()

    def get_parameters(self, config):
        # Return model parameters as a list of NumPy arrays
        return [self.model.estimators_[t].tree_.threshold.astype(np.float32) for t in range(len(self.model.estimators_))]

    def set_parameters(self, parameters):
        # Set model parameters from a list of NumPy arrays
        for t in range(len(self.model.estimators_)):
            self.model.estimators_[t].tree_.threshold = parameters[t]

    def fit(self, parameters, config):
        # Train the model on the local dataset
        self.set_parameters(parameters)
        self.model.fit(self.X_train)
        return self.get_parameters(config={}), len(self.X_train), {}

    def evaluate(self, parameters, config):
        # Evaluate the model on the local dataset
        self.set_parameters(parameters)
        y_pred = self.model.predict(self.X_test)
        report = classification_report(self.y_test, y_pred, output_dict=True, zero_division=0)
        loss = 1 - report['accuracy']  # Use 1 - accuracy as a proxy for loss
        return loss, len(self.X_test), {'accuracy': report['accuracy']}

def client_fn(cid: str):
    # Generate data for each client (simulating different network segments)
    df = generate_synthetic_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    return NetworkSentinelClient(X_train, X_test, y_train, y_test)

# Federated Learning Strategy (Simple FedAvg)
strategy = fl.server.strategy.FedAvg(
    fraction_fit=0.5,  # Sample 50% of available clients for training
    fraction_evaluate=0.5,  # Sample 50% of available clients for evaluation
    min_fit_clients=2,  # Minimum number of clients to be sampled for training
    min_evaluate_clients=2,  # Minimum number of clients to be sampled for evaluation
    min_available_clients=2,  # Minimum number of clients that need to be connected to the server
    evaluate_metrics_aggregation_fn=lambda metrics: {
        "accuracy": sum([m["accuracy"] * n for m, n in metrics]) / sum([n for _, n in metrics])
    }
)

# Start the Federated Learning server
if __name__ == "__main__":
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=3,
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
        client_resources={"cpu": 1}
    )