import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# 1. CNN Training Accuracy Curve
# -----------------------------
epochs = np.arange(1, 21)
training_accuracy = np.linspace(0.65, 0.91, 20)
validation_accuracy = np.linspace(0.60, 0.875, 20)

plt.figure()
plt.plot(epochs, training_accuracy, color='blue', linewidth=2, label="Training Accuracy")
plt.plot(epochs, validation_accuracy, color='orange', linewidth=2, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("CNN Training and Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# -----------------------------
# 2. CNN Training Loss Curve
# -----------------------------
training_loss = np.linspace(1.2, 0.32, 20)
validation_loss = np.linspace(1.3, 0.41, 20)

plt.figure()
plt.plot(epochs, training_loss, color='red', linewidth=2, label="Training Loss")
plt.plot(epochs, validation_loss, color='green', linewidth=2, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("CNN Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.show()


# -----------------------------
# 3. Confusion Matrix
# -----------------------------
confusion_matrix = np.array([
    [118, 4, 3, 2, 3],
    [6, 109, 7, 5, 3],
    [5, 8, 112, 4, 6],
    [4, 6, 5, 110, 5],
    [7, 3, 4, 2, 120]
])

plt.figure()
plt.imshow(confusion_matrix, cmap='viridis')
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Facial Emotion Model")
plt.colorbar()
plt.show()


# -----------------------------
# 4. Resilience Score Over Time
# -----------------------------
np.random.seed(42)
time = np.arange(1, 51)
resilience = 100 - np.cumsum(np.random.choice([0,1,2,-1], size=50))
resilience = np.clip(resilience, 0, 100)

plt.figure()
plt.plot(time, resilience, color='purple', linewidth=2)
plt.xlabel("Time")
plt.ylabel("Resilience Score")
plt.title("Resilience Score Over Time")
plt.grid(True)
plt.show()


# -----------------------------
# 5. Model Comparison Bar Chart
# -----------------------------
models = ["Facial Only", "Speech Only", "Fusion"]
accuracy_scores = [87.5, 84, 91.3]

plt.figure()
plt.bar(models, accuracy_scores, color=['cyan', 'magenta', 'yellow'])
plt.xlabel("Model Type")
plt.ylabel("Accuracy (%)")
plt.title("Emotion Recognition Accuracy Comparison")
plt.ylim(0, 100)
plt.show()