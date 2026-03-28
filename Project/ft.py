import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# Load trained model
model = load_model("best-model.h5")

# Emotion labels (must match training order)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Test dataset path
test_dir = "test/"

y_true = []
y_pred = []

for emotion in emotion_labels:
    folder_path = os.path.join(test_dir, emotion)

    for file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (48, 48))
        img = img / 255.0
        img = np.reshape(img, (1, 48, 48, 1))

        prediction = model.predict(img)
        predicted_label = emotion_labels[np.argmax(prediction)]

        y_true.append(emotion)
        y_pred.append(predicted_label)

# Accuracy
accuracy = accuracy_score(y_true, y_pred)
print("Face Model Accuracy:", accuracy)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', xticklabels=emotion_labels, yticklabels=emotion_labels)
plt.title("Face Emotion Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()