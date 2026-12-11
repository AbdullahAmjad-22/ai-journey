import numpy as np

# 1. Create 20 synthetic data points: true relationship y = 3x + 2 + noise
np.random.seed(42)
X = np.linspace(0, 5, 20)
y = 3 * X + 2 + np.random.randn(20) * 0.5

# 2. Initialize weight (slope) and bias (intercept) randomly
w = 0
b = 0
learning_rate = 0.05
epochs = 200

# 3. Gradient descent training loop
for epoch in range(epochs):
    #forward pass: predict y
    y_pred = w * X + b

    # Compute Mean Squared Error (MSE) loss
    error = y_pred - y
    loss = np.mean(error ** 2)

    # Compute gradients by hand (derivatives of MSE with respect to w and b)
    dw = (2/len(X)) * np.dot(error, X)
    db = (2/len(X)) * np.sum(error)

    # Update parameters in the opposite direction of the gradient
    w -= learning_rate * dw
    b -= learning_rate * db

    if epoch % 40 == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | w: {w:.3f} (target 3.0) | b: {b:.3f} (target 2.0)")
