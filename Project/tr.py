import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ------------------------------
# SETTINGS
# ------------------------------
model_path = "best-model.h5"
test_dir = "test/"
output_dir = "testing_results"

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# ------------------------------
# CREATE OUTPUT FOLDER
# ------------------------------
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ------------------------------
# LOAD MODEL
# ------------------------------
model = load_model(model_path)

y_true = []
y_pred = []

# ------------------------------
# LOAD AND PREDICT
# ------------------------------
for emotion in emotion_labels:
    folder_path = os.path.join(test_dir, emotion)

    if not os.path.exists(folder_path):
        continue

    for file in os.listdir(folder_path):
        if file.endswith((".jpg", ".png", ".jpeg")):

            img_path = os.path.join(folder_path, file)

            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, (48, 48))
            img = img / 255.0
            img = np.reshape(img, (1, 48, 48, 1))

            prediction = model.predict(img, verbose=0)
            predicted_label = emotion_labels[np.argmax(prediction)]

            y_true.append(emotion)
            y_pred.append(predicted_label)

# ------------------------------
# ACCURACY
# ------------------------------
accuracy = accuracy_score(y_true, y_pred)
print("\nOverall Accuracy: {:.2f}%".format(accuracy * 100))

# ------------------------------
# CLASSIFICATION REPORT
# ------------------------------
report = classification_report(y_true, y_pred, output_dict=True)
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# ------------------------------
# CONFUSION MATRIX
# ------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(range(len(emotion_labels)), emotion_labels, rotation=45)
plt.yticks(range(len(emotion_labels)), emotion_labels)

for i in range(len(emotion_labels)):
    for j in range(len(emotion_labels)):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.close()

# ------------------------------
# PER-CLASS ACCURACY
# ------------------------------
per_class_accuracy = []
for label in emotion_labels:
    correct = sum((np.array(y_true) == label) & (np.array(y_pred) == label))
    total = sum(np.array(y_true) == label)
    acc = (correct / total) * 100 if total > 0 else 0
    per_class_accuracy.append(acc)

plt.figure()
plt.bar(emotion_labels, per_class_accuracy)
plt.xticks(rotation=45)
plt.ylabel("Accuracy (%)")
plt.title("Per-Class Accuracy")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "per_class_accuracy.png"))
plt.close()

# ------------------------------
# PRECISION GRAPH
# ------------------------------
precision_values = [report[label]['precision'] * 100 for label in emotion_labels]

plt.figure()
plt.bar(emotion_labels, precision_values)
plt.xticks(rotation=45)
plt.ylabel("Precision (%)")
plt.title("Precision per Class")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "precision.png"))
plt.close()

# ------------------------------
# RECALL GRAPH
# ------------------------------
recall_values = [report[label]['recall'] * 100 for label in emotion_labels]

plt.figure()
plt.bar(emotion_labels, recall_values)
plt.xticks(rotation=45)
plt.ylabel("Recall (%)")
plt.title("Recall per Class")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "recall.png"))
plt.close()

# ------------------------------
# DONE
# ------------------------------
print("\nAll testing result images saved in 'testing_results' folder.")