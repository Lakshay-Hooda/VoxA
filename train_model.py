import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import TensorBoard

DATA_DIR = "extracted_data"
SEQUENCE_LENGTH = 30  
NUM_CLASSES = 100     

def load_data():
    X = []
    y = []
    
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npy')]
    print(f"Found {len(files)} extracted videos. Processing...")
    
    for file in files:
        label = int(file.split('_')[0].replace('label', ''))
        res = np.load(os.path.join(DATA_DIR, file))
        
        if len(res) >= SEQUENCE_LENGTH:
            res = res[:SEQUENCE_LENGTH]
        else:
            padding = np.zeros((SEQUENCE_LENGTH - len(res), res.shape[1]))
            res = np.vstack((res, padding))
            
        X.append(res)
        y.append(label)
        
    return np.array(X), np.array(y)

# 1. Load Data
X, y = load_data()
y = to_categorical(y, num_classes=NUM_CLASSES)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

print(f"Training on {X_train.shape[0]} videos, testing on {X_test.shape[0]} videos.")

# 2. Build the LSTM Architecture
model = Sequential()
# First layer takes our input shape: 30 frames x 258 coordinates
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 258)))
model.add(Dropout(0.2)) # Helps prevent overfitting
model.add(LSTM(128, return_sequences=False, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(64, activation='relu'))
# Output layer uses 'softmax' to return probability distributions across all 100 classes
model.add(Dense(NUM_CLASSES, activation='softmax'))

# 3. Compile the Model
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

print("\n🧠 Neural Network Architecture Compiled Successfully!")
model.summary()

# 4. Train the Model
print("\n🚀 Starting Training...")
# We will train for 100 epochs (passes through the dataset)
# batch_size=32 means it processes 32 videos before updating the internal weights
history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test))

# 5. Save the trained weights
model.save('action.h5')
print("\n🎉 Training complete! Model architecture and weights saved to 'action.h5'")