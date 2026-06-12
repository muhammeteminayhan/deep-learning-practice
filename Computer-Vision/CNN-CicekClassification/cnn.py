# import libraries
from tensorflow_datasets import load # for loading the dataset
from tensorflow.data import AUTOTUNE # for optimizing the data loading
from tensorflow.keras.models import Sequential # for building the model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout # for building the layers of the model
from tensorflow.keras.optimizers import Adam # for optimizing the model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint  # for early stopping during training
import tensorflow as tf # for using TensorFlow functionalities
import matplotlib.pyplot as plt # for plotting the training history

# load the dataset
(ds_train, ds_val), ds_info = load(
    "tf_flowers", # the name of the dataset to load
    split = ["train[:80%]",
            "train[80%:]"], # split the dataset into training, validation, and test sets
    as_supervised=True, # load the dataset in a supervised format (features and labels
    with_info=True # load the dataset with additional information (like the number of classes)
)

print(ds_info) # print the dataset information
print("Number of classes:", ds_info.features["label"].num_classes) # print the number of classes in the dataset

# visualize the dataset
fig = plt.figure(figsize=(10, 5)) # create a figure for plotting
for i, (image,label) in enumerate(ds_train.take(3)): # take the first 3 samples from the training dataset
    ax = fig.add_subplot(1, 3, i+1) # add a subplot for each sample
    ax.imshow(image.numpy().astype("uint8")) # display the image
    ax.set_title(f"Label: {label.numpy()}") # set the title of the subplot to the label of the image
    ax.axis("off") # turn off the axis

plt.tight_layout() # adjust the layout of the subplots
plt.show() # display the plot

IMG_SIZE = (180,180) # define the image size for resizing

# data augmentation and preprocessing
"""
resize, random flip, brightness, contrast, crop, normalize
"""
def preprocess_train(image, label):
    image = tf.image.resize(image, IMG_SIZE) # resize the image to 224x224
    image = tf.image.random_flip_left_right(image) # randomly flip the image horizontally
    image = tf.image.random_brightness(image, max_delta=0.1) # randomly adjust the brightness of the image
    image = tf.image.random_contrast(image, lower=0.9, upper=1.2) # randomly adjust the contrast of the image
    image = tf.image.random_crop(image, size=[150, 150, 3]) # randomly crop the image to 150x150
    image = tf.image.resize(image, IMG_SIZE) # resize the image back to 224x224
    image = tf.cast(image, tf.float32) / 255.0 # normalize the pixel values to the range [0, 1]
    return image, label # return the preprocessed image and its label

def preprocess_val(image, label):
    image = tf.image.resize(image, IMG_SIZE) # resize the image to 224x224
    image = tf.cast(image, tf.float32) / 255.0 # normalize the pixel values to the range [0, 1]
    return image, label # return the preprocessed image and its label

ds_train = (
    ds_train
    .map(preprocess_train, num_parallel_calls=AUTOTUNE) # apply the preprocessing function to the training dataset
    .shuffle(1000) # shuffle the training dataset with a buffer size of 1000
    .batch(32) # batch the training dataset with a batch size of 32
    .prefetch(AUTOTUNE) # prefetch the training dataset for better performance
)

ds_val = (
    ds_val
    .map(preprocess_val, num_parallel_calls=AUTOTUNE) # apply the preprocessing function to the validation dataset
    .batch(32) # batch the validation dataset with a batch size of 32
    .prefetch(AUTOTUNE) # prefetch the validation dataset for better performance
)

# build the model
model = Sequential([

    #Feature extraction layers
    Conv2D(32, (3, 3), activation="relu", input_shape=(*IMG_SIZE, 3)), # first convolutional layer with 32 filters and a kernel size of 3x3
    MaxPooling2D((2, 2)), # first max pooling layer with a pool size of 2x2

    Conv2D(64, (3, 3), activation="relu"), # second convolutional layer with 64 filters and a kernel size of 3x3
    MaxPooling2D((2, 2)), # second max pooling layer with a pool size of 2x2

    Conv2D(128, (3, 3), activation="relu"), # third convolutional layer with 128 filters and a kernel size of 3x3
    MaxPooling2D((2, 2)), # third max pooling layer with a pool size of 2x2

    #Classification layers
    Flatten(), # flatten the output of the convolutional layers to a 1D vector
    Dense(128, activation="relu"), # fully connected layer with 128 units and ReLU activation
    Dropout(0.5), # dropout layer with a dropout rate of 0.5 to prevent overfitting
    Dense(ds_info.features["label"].num_classes, activation="softmax") # output layer with a number of units equal to the number of classes and softmax activation for multi-class classification       

])

# callbacks
callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True), # stop training if the validation loss does not improve for 3 consecutive epochs and restore the best weights
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1, min_lr=1e-9), # reduce the learning rate by a factor of 0.5 if the validation loss does not improve for 2 consecutive epochs   
    ModelCheckpoint("best_model.h5",save_best_only=True) # save the best model based on the validation loss
]

# compile the model
model.compile(
    optimizer=Adam(learning_rate=0.001), # use the Adam optimizer with a learning rate of 0.001
    loss="sparse_categorical_crossentropy", # use sparse categorical crossentropy as the loss function for multi-class classification
    metrics=["accuracy"] # track accuracy as a metric during training
)

print(model.summary()) # print the summary of the model architecture

# train the model
history = model.fit(
    ds_train, # training dataset
    validation_data=ds_val, # validation dataset
    epochs=10, # number of epochs to train the model
    callbacks=callbacks, # callbacks for early stopping and learning rate reduction
    verbose=1 # print the training progress
)

# model evaluation
plt.figure(figsize=(12, 5)) # create a figure for plotting the training history

# plot training and validation accuracy
plt.subplot(1, 2, 1) # create a subplot for accuracy
plt.plot(history.history["accuracy"], label="Train Accuracy") # plot training accuracy
plt.plot(history.history["val_accuracy"], label="Validation Accuracy") # plot validation accuracy
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

# plot training and validation loss
plt.subplot(1, 2, 2) # create a subplot for loss
plt.plot(history.history["loss"], label="Train Loss") # plot training loss
plt.plot(history.history["val_loss"], label="Validation Loss") # plot validation loss
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()