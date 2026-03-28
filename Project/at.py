import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# Load model
model = load_model("speech_emotion_model.h5")

emotion_labels = ['Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised', 'Neutral']

test_dir = "ravdess"

y_true = []
y_pred = []

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    return mfcc_scaled

for emotion in emotion_labels:
    folder_path = os.path.join(test_dir, emotion)

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)

        features = extract_features(file_path)
        features = np.reshape(features, (1, 40, 1))

        prediction = model.predict(features)
        predicted_label = emotion_labels[np.argmax(prediction)]

        y_true.append(emotion)
        y_pred.append(predicted_label)

accuracy = accuracy_score(y_true, y_pred)
print("Audio Model Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', xticklabels=emotion_labels, yticklabels=emotion_labels)
plt.title("Audio Emotion Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()