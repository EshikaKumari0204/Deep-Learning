import numpy as np #fast maths on arrays
import pandas as pd #work on dataset as tables
import seaborn as sns  #graphs
import matplotlib.pyplot as plt #graphs and images
import warnings
warnings.filterwarnings('ignore') #hide warnings messages
from sklearn.preprocessing import LabelEncoder, StandardScaler #text->numbers and rescales data to mean 0 and sd 1
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.models import Sequential #stack layers in order

from tensorflow.keras.layers import Dense, Conv2D, Flatten
from tensorflow.keras.layers import MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical


df = pd.read_csv("mnist_train.csv")
df_test = pd.read_csv("mnist_test.csv")
df.head() #each row is one image 1 label and 784  pixel value(28x28)


X_train = df.drop("label", axis=1).values #axis=1 means col .values =convert to arr
y_train = df["label"].values
X_test = df_test.drop("label", axis=1).values
y_test = df_test["label"].values
#normalisation
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

X_train_img = X_train.reshape(-1, 28, 28)
X_test_img = X_test.reshape(-1, 28, 28)

#one hot encoding . 
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# PERCEPTRON
perceptron = Sequential([
    Flatten(input_shape=(28, 28)),#28x28 ->784numbers
    Dense(10, activation="softmax") #10o/p
])
perceptron.compile(optimizer="sgd", loss="categorical_crossentropy",
                   metrics=["accuracy"])
history_percp = perceptron.fit(X_train_img, y_train_cat, epochs=5, batch_size=32,
                               validation_data=(X_test_img, y_test_cat), verbose=1)
acc_percp = perceptron.evaluate(X_test_img, y_test_cat, verbose=0)[1]
print(acc_percp)

# ANN 
ann = Sequential([
    Flatten(input_shape=(28, 28)),  #28x28 ->784numbers
    Dense(128, activation="relu"), #hidden layer 128 neuron
    Dense(64, activation="relu"), #2nd hidden layer
    Dense(10, activation="softmax") #10 o/p
])
ann.compile(optimizer="adam", loss="categorical_crossentropy",
            metrics=["accuracy"])
history_ann = ann.fit(X_train_img, y_train_cat, epochs=5, batch_size=32,
                      validation_data=(X_test_img, y_test_cat), verbose=1)
acc_ann = ann.evaluate(X_test_img, y_test_cat, verbose=0)[1]
print(acc_ann)

# CNN
X_train_cnn = X_train.reshape(-1, 28, 28, 1)
X_test_cnn = X_test.reshape(-1, 28, 28, 1)

cnn = Sequential([
    Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)), #32 filters each a 3x3 window sliding over the image ->26x26x32
    MaxPooling2D(pool_size=(2, 2)), #small window of weight 13x13x32
    Conv2D(64, kernel_size=(3, 3), activation="relu"), #64 filters for more complex shapes -11x11x64
    MaxPooling2D(pool_size=(2, 2)),  #keep largest val in each 2x2 block size 5x5x64
    Flatten(), #5x5x64 =1600 members 
    Dense(128, activation="relu"),
    Dropout(0.5), #switch off 50% to reduce overfitting
    Dense(10, activation="softmax") #final probabilities
])
cnn.compile(optimizer="adam", loss="categorical_crossentropy",
            metrics=["accuracy"])
history_cnn = cnn.fit(X_train_cnn, y_train_cat, epochs=5, batch_size=32,
                      validation_data=(X_test_cnn, y_test_cat), verbose=1)
acc_cnn = cnn.evaluate(X_test_cnn, y_test_cat, verbose=0)[1]
print(acc_cnn)
#COMPARISON
plt.figure(figsize=(10, 6))
plt.plot(history_percp.history['val_accuracy'], label="Perceptron")
plt.plot(history_ann.history['val_accuracy'], label="ANN")
plt.plot(history_cnn.history['val_accuracy'], label="CNN")
plt.title("Validation Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Val Accuracy")
plt.legend()
plt.show()

def show_side_by_side(models, model_names, X, X_cnn, y_true, n=5):
    idxs = np.random.choice(len(X), n, replace=False)
    plt.figure(figsize=(15, 6))
    for i, idx in enumerate(idxs):
        plt.subplot(2, n, i+1)
        plt.imshow(X[idx].reshape(28, 28), cmap="gray")
        plt.axis("off")
        plt.title(f"True: {y_true[idx]}")
        preds = [np.argmax(model.predict(
                     X_cnn[idx].reshape(1, 28, 28, 1) if name == "CNN"
                     else X[idx].reshape(1, 28, 28)))
                 for model, name in zip(models, model_names)]
        plt.subplot(2, n, n+i+1)
        plt.axis("off")
        plt.title("\n".join(f"{n}: {p}" for n, p in zip(model_names, preds)))
    plt.tight_layout()
    plt.show()

show_side_by_side([perceptron, ann, cnn], ["Perceptron", "ANN", "CNN"],
                  X_test_img, X_test_cnn, y_test, 5)


####IMPORTANT ##
#Dense -every neuron connects to all outputs of prev layer
#convo2d-find pattern in images like edges and curves convolution layer
#flatten-turns into 1d list
#dropout-randomly switched off neuron during training
#to_categorical-one hot encoding

# MNIST-70000 images of handwritten digits (28x28px)
#reshape convert one long row of 784 pixel to grid of 28x28
#normalisation 0-255 --> 0-1 
#one hot encoding converts a label into list of os and 1s 
