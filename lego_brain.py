import tensorflow as tf
from tensorflow.keras import layers, models

# Define the size of the Lego images we will generate
IMAGE_SIZE = (128, 128)
CHANNELS = 3

model = models.Sequential([
    # First convolutional layer
    layers.Conv2D(64, (3, 3), activation='relu', input_shape=(IMAGE_SIZE + (CHANNELS,))),
    layers.MaxPooling2D((2, 2)),
    
])

# the number of different types of lego bricks
NUM_CLASSES = 50

# Final Layer
model.add(layers.Flatten())
model.add(layers.Dense(128, activation='relu')) # a large hidden layer
model.add(layers.Dense(NUM_CLASSES, activation='softmax')) # output layer

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()