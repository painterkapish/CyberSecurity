import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import tkinter as tk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# -----------------------------
# 1. Global config & variables
# -----------------------------
SEQ_LEN = 20        # how many past points to use
FUTURE_STEPS = 30   # how many future points to predict
TRAIN_POINTS = 500  # length of synthetic "stock" series

model = None
history_data = None
scaled_history = None
data_min = None
data_max = None

# -----------------------------
# 2. Synthetic "stock" generator
# -----------------------------
def generate_synthetic_stock(n_points=TRAIN_POINTS):
    """
    Generate a synthetic 'stock price' series:
    trend + sine wave + noise
    """
    t = np.arange(n_points)
    trend = 0.05 * t
    seasonal = 5 * np.sin(0.2 * t)
    noise = np.random.normal(0, 0.5, size=n_points)
    base = 50
    prices = base + trend + seasonal + noise
    return prices.astype("float32")

def minmax_scale(data):
    global data_min, data_max
    data_min = data.min()
    data_max = data.max()
    return (data - data_min) / (data_max - data_min + 1e-9)

def minmax_inverse(scaled):
    return scaled * (data_max - data_min + 1e-9) + data_min

# -----------------------------
# 3. Prepare sequence data
# -----------------------------
def create_sequences(series, seq_len=SEQ_LEN):
    X, y = [], []
    for i in range(len(series) - seq_len):
        X.append(series[i : i + seq_len])
        y.append(series[i + seq_len])
    X = np.array(X)
    y = np.array(y)
    # reshape X to (batch, time, features)
    return X.reshape((X.shape[0], X.shape[1], 1)), y

# -----------------------------
# 4. Build LSTM model
# -----------------------------
def build_model(input_len=SEQ_LEN):
    model = models.Sequential([
        layers.Input(shape=(input_len, 1)),
        layers.LSTM(64),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

# -----------------------------
# 5. Train function
# -----------------------------
def train_model():
    global model, history_data, scaled_history

    status_var.set("Status: Generating data & training...")
    root.update_idletasks()

    # Generate synthetic stock-like series
    history_data = generate_synthetic_stock(TRAIN_POINTS)

    # Scale to [0, 1] for stable training
    scaled_history = minmax_scale(history_data)

    # Create training sequences
    X, y = create_sequences(scaled_history, SEQ_LEN)

    # Build or rebuild model
    model = build_model(SEQ_LEN)

    # Train
    model.fit(X, y, epochs=25, batch_size=32, verbose=0)

    status_var.set("Status: Training complete ✅")
    plot_history_only()

# -----------------------------
# 6. Prediction (future forecast)
# -----------------------------
def predict_future():
    global model, history_data, scaled_history

    if model is None or history_data is None or scaled_history is None:
        messagebox.showinfo("Info", "Please train the model first.")
        return

    # Start from last SEQ_LEN points
    last_seq = scaled_history[-SEQ_LEN:].copy()
    future_scaled = []

    # Autoregressive prediction: feed model's output back as input
    for _ in range(FUTURE_STEPS):
        x_input = last_seq.reshape((1, SEQ_LEN, 1))
        pred = model.predict(x_input, verbose=0)[0][0]
        future_scaled.append(pred)
        # slide window: drop first, append new pred
        last_seq = np.concatenate([last_seq[1:], [pred]])

    # Convert back to original price scale
    future = minmax_inverse(np.array(future_scaled))

    # Build x-axis for plotting
    past_x = np.arange(len(history_data))
    future_x = np.arange(len(history_data), len(history_data) + FUTURE_STEPS)

    # Plot
    ax.clear()
    ax.set_title("Synthetic Stock Price Prediction (LSTM)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")

    ax.plot(past_x, history_data, label="History")
    ax.plot(future_x, future, label="Forecast", linestyle="--")

    ax.legend()
    canvas.draw()

    status_var.set("Status: Future prediction complete ✅")

# -----------------------------
# 7. Plot only history
# -----------------------------
def plot_history_only():
    if history_data is None:
        return
    ax.clear()
    ax.set_title("Synthetic Stock Price (Training Data)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    ax.plot(np.arange(len(history_data)), history_data, label="History")
    ax.legend()
    canvas.draw()

# -----------------------------
# 8. Tkinter GUI setup
# -----------------------------
root = tk.Tk()
root.title("RNN Stock / Time-Series Predictor (LSTM)")
root.geometry("900x650")

# Top frame for buttons
top_frame = tk.Frame(root)
top_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

btn_train = tk.Button(
    top_frame,
    text="Train Model",
    font=("Arial", 12, "bold"),
    command=train_model
)
btn_train.pack(side=tk.LEFT, padx=5)

btn_predict = tk.Button(
    top_frame,
    text="Predict Future",
    font=("Arial", 12, "bold"),
    command=predict_future
)
btn_predict.pack(side=tk.LEFT, padx=5)

status_var = tk.StringVar(value="Status: Idle")
lbl_status = tk.Label(
    top_frame,
    textvariable=status_var,
    font=("Arial", 11),
    fg="blue"
)
lbl_status.pack(side=tk.LEFT, padx=20)

# Figure for plotting
fig = Figure(figsize=(8, 5), dpi=100)
ax = fig.add_subplot(111)

canvas = FigureCanvasTkAgg(fig, master=root)
canvas_widget = canvas.get_tk_widget()
canvas_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

# Initial blank plot
ax.set_title("Synthetic Stock Price Prediction (LSTM)")
ax.set_xlabel("Time")
ax.set_ylabel("Price")
canvas.draw()

# Start GUI loop
if __name__ == "__main__":
    root.mainloop()
