import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Sigmoid function ---
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# --- Logistic Regression using Gradient Descent ---
def gradient_descent(X, y, learning_rate=0.1, epochs=1000):
    m, n = X.shape
    W = np.zeros(n + 1)  # initialize weights (including bias)
    X_b = np.c_[np.ones((m, 1)), X]  # add bias term (x0 = 1)

    for epoch in range(epochs):
        z = X_b.dot(W)
        y_pred = sigmoid(z)
        error = y_pred - y
        gradient = (1/m) * X_b.T.dot(error)
        W -= learning_rate * gradient

        # print loss every 100 epochs
        if epoch % 100 == 0:
            loss = -(1/m) * np.sum(y * np.log(y_pred + 1e-8) + (1 - y) * np.log(1 - y_pred + 1e-8))
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    return W

# --- Prediction function ---
def predict(X, W):
    X_b = np.c_[np.ones((X.shape[0], 1)), X]
    y_prob = sigmoid(X_b.dot(W))
    return (y_prob >= 0.5).astype(int)

# --- Main ---
if __name__ == "__main__":
    # Load Iris dataset
    iris = datasets.load_iris()
    X = iris.data[:100, :2]   # use only first two features and first two classes (Setosa, Versicolor)
    y = iris.target[:100]     # 0 = Setosa, 1 = Versicolor

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train model
    W = gradient_descent(X_train, y_train, learning_rate=0.1, epochs=1000)

    # Evaluate
    y_pred = predict(X_test, W)
    accuracy = np.mean(y_pred == y_test)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    # --- Plot results ---
    plt.figure(figsize=(8, 6))
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='coolwarm', edgecolor='k', s=70, label='True Labels')

    # Decision boundary
    x_values = np.linspace(X_test[:, 0].min(), X_test[:, 0].max(), 100)
    y_values = -(W[0] + W[1]*x_values) / W[2]
    plt.plot(x_values, y_values, color='black', linewidth=2, label='Decision Boundary')

    plt.xlabel('Sepal length (standardized)')
    plt.ylabel('Sepal width (standardized)')
    plt.title('Logistic Regression (Setosa vs Versicolor)')
    plt.legend()
    plt.show()
