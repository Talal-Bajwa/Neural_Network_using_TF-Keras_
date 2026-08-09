import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = Sequential([
    Input(shape=(4,)),
    Dense(16, activation='relu'), 
    Dense(8, activation='relu'),                    
    Dense(3, activation='softmax')                  
])

model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

model.summary()

history = model.fit(X_train_scaled, y_train, epochs=50, batch_size=8, validation_split=0.2, verbose=1)

test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

sample = np.array([[5.1, 3.5, 1.4, 0.2]]) 
sample_scaled = scaler.transform(sample)
predictions = model.predict(sample_scaled)
predicted_class = np.argmax(predictions)

print(f"Probabilities: {predictions}")
print(f"Predicted Class Index: {predicted_class} ({iris.target_names[predicted_class]})")

model_task1 = Sequential([
    Dense(32, activation='relu', input_shape=(4,)),
    Dense(16, activation='relu'),
    Dense(3, activation='softmax')
])
model_task1.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_task1.fit(X_train_scaled, y_train, epochs=50, batch_size=8, verbose=0)

for e in [10, 50, 100]:
    m = tf.keras.models.clone_model(model)
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(X_train_scaled, y_train, epochs=e, batch_size=8, verbose=0)
    _, acc = m.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Epochs {e} - Accuracy: {acc*100:.2f}%")

for act in ['relu', 'sigmoid', 'tanh']:
    m = Sequential([
        Dense(16, activation=act, input_shape=(4,)),
        Dense(8, activation=act),
        Dense(3, activation='softmax')
    ])
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(X_train_scaled, y_train, epochs=50, batch_size=8, verbose=0)
    _, acc = m.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Activation {act} - Accuracy: {acc*100:.2f}%")

for opt in ['adam', 'sgd', 'rmsprop']:
    m = tf.keras.models.clone_model(model)
    m.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(X_train_scaled, y_train, epochs=50, batch_size=8, verbose=0)
    _, acc = m.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Optimizer {opt} - Accuracy: {acc*100:.2f}%")
    
model_task5 = Sequential([
    Dense(16, activation='relu', input_shape=(4,)),
    Dense(8, activation='relu'),
    Dense(4, activation='relu'), 
    Dense(3, activation='softmax')
])
model_task5.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_task5.fit(X_train_scaled, y_train, epochs=50, batch_size=8, verbose=0)