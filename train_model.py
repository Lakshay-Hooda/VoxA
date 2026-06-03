import os
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

DATA_DIR = "extracted_data"
SEQUENCE_LENGTH = 30  
NUM_CLASSES = 100     

# 🚀 THE BOUNCER: Our VIP target classes (Hello, Nice, Eat, No, Happy)
TARGET_CLASSES = [0, 1, 3, 4, 5] 

def load_data():
    X = []
    y = []
    
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npy')]
    
    for file in files:
        label = int(file.split('_')[0].replace('label', ''))
        
        # If the word isn't on the VIP list, skip it entirely!
        if label not in TARGET_CLASSES:
            continue
            
        res = np.load(os.path.join(DATA_DIR, file))
        
        if len(res) >= SEQUENCE_LENGTH:
            res = res[:SEQUENCE_LENGTH]
        else:
            padding = np.zeros((SEQUENCE_LENGTH - len(res), res.shape[1]))
            res = np.vstack((res, padding))
            
        X.append(res)
        y.append(label)
        
    print(f"🧹 Filtered down to {len(X)} perfect videos for our 5 target words.")
    return np.array(X), np.array(y)

# 1. Load Data
X, y = load_data()
y = tf.keras.utils.to_categorical(y, num_classes=NUM_CLASSES)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

print(f"Training on {X_train.shape[0]} videos, testing on {X_test.shape[0]} videos.")

# 2. Build the LSTM Architecture
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 258)))
model.add(tf.keras.layers.Dropout(0.2)) 
model.add(tf.keras.layers.LSTM(128, return_sequences=False, activation='relu'))
model.add(tf.keras.layers.Dropout(0.2))
model.add(tf.keras.layers.Dense(64, activation='relu'))
model.add(tf.keras.layers.Dense(NUM_CLASSES, activation='softmax'))

# 3. Compile the Model
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# 4. Train the Model
print("\n🚀 Starting Training...")
history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test))

# 5. Save the trained weights
model.save('action.h5')
print("\n🎉 Training complete! Model architecture and weights saved to 'action.h5'")