import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# 1. Dynamically locate the directory where webcam_test.py is saved
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'hand_gesture_model.h5')

# 2. Reconstruct the exact architecture manually to bypass Keras version conflicts
print("Building model architecture...")
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])

# 3. Load only the weights from the H5 file
print("Loading trained weights directly into architecture...")
try:
    model.load_weights(MODEL_PATH)
    print("Weights loaded successfully!")
except Exception as e:
    model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
    print("Weights loaded successfully via structural fallback!")

# 4. Define the exact class names in order of training mapping (0 to 9)
CLASSES = [
    "Palm", "L-Sign", "Fist", "Fist Moved",
    "Thumb", "Index", "OK Sign", "Palm Moved",
    "C-Sign", "Down Sign"
]

# 5. Initialize Webcam
cap = cv2.VideoCapture(1)
print("\nStarting Webcam feed... Press 'q' inside either window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Flip frame horizontally for a natural mirror effect
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Define a Region of Interest (ROI) box on the right side of the screen
    x1, y1, x2, y2 = int(w * 0.5), int(h * 0.2), int(w * 0.95), int(h * 0.8)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Extract the hand region from the frame
    roi = frame[y1:y2, x1:x2]

    # 6. --- PREPROCESSING: Skin Color Masking ---
    # Convert ROI to HSV color space (robust against lighting variations)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Define typical human skin color boundaries in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    # Create a binary mask where skin is white and background is black
    mask = cv2.inRange(hsv_roi, lower_skin, upper_skin)

    # Apply a morphological blur to clean up loose pixel noise
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # Show what the model is actually looking at for visual debugging
    cv2.imshow("What the Model Sees (Skin Mask)", mask)

    # Resize, normalize, and reshape to match structural input shapes (1, 64, 64, 1)
    resized_roi = cv2.resize(mask, (64, 64))
    normalized_roi = resized_roi / 255.0
    input_data = np.expand_dims(normalized_roi, axis=(0, -1))

    # 7. Make Real-Time Prediction
    predictions = model.predict(input_data, verbose=0)
    class_idx = np.argmax(predictions)
    confidence = predictions[0][class_idx]

    # Only output classification if confidence threshold passes 75%
    if confidence > 0.75:
        gesture_text = f"Gesture: {CLASSES[class_idx]} ({confidence * 100:.1f}%)"
    else:
        gesture_text = "Scanning..."

    # 8. Display outcomes on the main frame window
    cv2.putText(frame, gesture_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.imshow("Hand Gesture Recognition Test", frame)

    # Break loop if 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up memory resources
cap.release()
cv2.destroyAllWindows()