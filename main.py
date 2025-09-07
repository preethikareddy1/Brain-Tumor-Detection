import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import VotingClassifier
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import VGG16, InceptionV3
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam

# Set dataset path
dataset_path = "brain_tumor_dataset"
IMG_SIZE = 100

# Load and preprocess images
def load_data():
    data = []
    labels = []
    for category in ['yes', 'no']:
        folder = os.path.join(dataset_path, category)
        label = 1 if category == 'yes' else 0
        for img in os.listdir(folder):
            img_path = os.path.join(folder, img)
            try:
                image = cv2.imread(img_path)
                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                data.append(image)
                labels.append(label)
            except Exception as e:
                continue
    return np.array(data), np.array(labels)

print("[INFO] Loading images...")
X, y = load_data()
X = X / 255.0  # Normalize
y_cat = to_categorical(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)

# ---------------- Vanilla CNN ----------------
def build_vanilla_cnn():
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ---------------- VGG16 ----------------
def build_vgg():
    base = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    for layer in base.layers:
        layer.trainable = False
    x = Flatten()(base.output)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(2, activation='softmax')(x)
    model = Model(base.input, x)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ---------------- GoogleNet (InceptionV3) ----------------
def build_googlenet():
    base = InceptionV3(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    for layer in base.layers:
        layer.trainable = False
    x = Flatten()(base.output)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(2, activation='softmax')(x)
    model = Model(base.input, x)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Build models
print("[INFO] Building models...")
model1 = build_vanilla_cnn()
model2 = build_vgg()
model3 = build_googlenet()

# Train models
print("[INFO] Training Vanilla CNN...")
model1.fit(X_train, y_train, epochs=3, validation_data=(X_test, y_test), verbose=1)

print("[INFO] Training VGG16...")
model2.fit(X_train, y_train, epochs=3, validation_data=(X_test, y_test), verbose=1)

print("[INFO] Training GoogleNet...")
model3.fit(X_train, y_train, epochs=3, validation_data=(X_test, y_test), verbose=1)

# Get predictions from all 3 models
print("[INFO] Getting predictions...")
pred1 = model1.predict(X_test)
pred2 = model2.predict(X_test)
pred3 = model3.predict(X_test)

# Ensemble - Soft Voting (average the predicted probabilities)
avg_pred = (pred1 + pred2 + pred3) / 3
final_pred = np.argmax(avg_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# Evaluation
print("\n[RESULT] Classification Report:\n")
print(classification_report(y_true, final_pred, target_names=["No Tumor", "Tumor"]))
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Convert categorical y_test back to class labels
y_true = np.argmax(y_test, axis=1)

# Get class predictions for each model
pred1_labels = np.argmax(pred1, axis=1)
pred2_labels = np.argmax(pred2, axis=1)
pred3_labels = np.argmax(pred3, axis=1)
ensemble_labels = np.argmax(avg_pred, axis=1)

# Function to evaluate and plot confusion matrix
def evaluate_and_plot(y_true, y_pred, model_name):
    print(f"\n[RESULT] Classification Report for {model_name}:\n")
    print(classification_report(y_true, y_pred, target_names=["No Tumor", "Tumor"]))
    
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Tumor", "Tumor"])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f"{model_name} Confusion Matrix")
    plt.grid(False)
    plt.show()

# Call for each model
evaluate_and_plot(y_true, pred1_labels, "Vanilla CNN")
evaluate_and_plot(y_true, pred2_labels, "VGG16")
evaluate_and_plot(y_true, pred3_labels, "GoogleNet (InceptionV3)")
evaluate_and_plot(y_true, ensemble_labels, "Ensemble (Soft Voting)")
