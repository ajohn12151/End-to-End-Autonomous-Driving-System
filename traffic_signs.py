import os
import random
import pickle
import requests

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Dense, Flatten, Dropout, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def load_pickles(base_dir="german-traffic-signs"):
    train_path = os.path.join(base_dir, "train.p")
    valid_path = os.path.join(base_dir, "valid.p")
    test_path  = os.path.join(base_dir, "test.p")

    with open(train_path, "rb") as f:
        train_data = pickle.load(f)
    with open(valid_path, "rb") as f:
        val_data = pickle.load(f)
    with open(test_path, "rb") as f:
        test_data = pickle.load(f)

    X_train, y_train = train_data["features"], train_data["labels"]
    X_val, y_val = val_data["features"], val_data["labels"]
    X_test, y_test = test_data["features"], test_data["labels"]

    return X_train, y_train, X_val, y_val, X_test, y_test


def visualize_distribution(X_train, y_train, base_dir="german-traffic-signs"):
    csv_path = os.path.join(base_dir, "signnames.csv")
    data = pd.read_csv(csv_path)

    num_classes = 43
    cols = 5
    num_of_samples = []

    fig, axs = plt.subplots(nrows=num_classes, ncols=cols, figsize=(10, 60))
    fig.tight_layout()

    for i in range(cols):
        for j, row in data.iterrows():
            x_selected = X_train[y_train == j]
            idx = random.randint(0, len(x_selected) - 1)
            axs[j][i].imshow(x_selected[idx])
            axs[j][i].axis("off")

            if i == 2:
                axs[j][i].set_title(f"{j} - {row['SignName']}")
                num_of_samples.append(len(x_selected))

    plt.show()

    print(num_of_samples)
    plt.figure(figsize=(12, 4))
    plt.bar(range(0, num_classes), num_of_samples)
    plt.title("Distribution of the train dataset")
    plt.xlabel("Class number")
    plt.ylabel("Number of images")
    plt.show()


def grayscale(img):
    # Matches the course (they use BGR2GRAY). Works fine here too.
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def equalize(img):
    return cv2.equalizeHist(img)


def preprocess(img):
    img = grayscale(img)
    img = equalize(img)
    img = img / 255.0
    return img


def preprocess_sets(X_train, X_val, X_test):
    X_train_p = np.array(list(map(preprocess, X_train)))
    X_val_p   = np.array(list(map(preprocess, X_val)))
    X_test_p  = np.array(list(map(preprocess, X_test)))

    # add channel dimension: (N, 32, 32, 1)
    X_train_p = X_train_p.reshape(X_train_p.shape[0], 32, 32, 1)
    X_val_p   = X_val_p.reshape(X_val_p.shape[0], 32, 32, 1)
    X_test_p  = X_test_p.reshape(X_test_p.shape[0], 32, 32, 1)

    return X_train_p, X_val_p, X_test_p


def build_datagen(X_train):
    datagen = ImageDataGenerator(
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        shear_range=0.1,
        rotation_range=10.0,
    )
    datagen.fit(X_train)
    return datagen


def modified_model(num_classes=43):
    model = Sequential()
    model.add(Conv2D(60, (5, 5), input_shape=(32, 32, 1), activation="relu"))
    model.add(Conv2D(60, (5, 5), activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(30, (3, 3), activation="relu"))
    model.add(Conv2D(30, (3, 3), activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())
    model.add(Dense(500, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=0.001),   # FIX: was Adam(lr=...)
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    plt.figure()
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.title("Loss")
    plt.xlabel("epoch")
    plt.legend(["training", "validation"])
    plt.show()

    train_acc = history.history.get("accuracy", history.history.get("acc"))
    val_acc = history.history.get("val_accuracy", history.history.get("val_acc"))

    plt.figure()
    plt.plot(train_acc)
    plt.plot(val_acc)
    plt.title("Accuracy")
    plt.xlabel("epoch")
    plt.legend(["training", "validation"])
    plt.show()


def predict_from_url(model, url):
    r = requests.get(url, stream=True)
    img = Image.open(r.raw).convert("RGB")
    img = np.asarray(img)

    img = cv2.resize(img, (32, 32))
    img = preprocess(img)
    img = img.reshape(1, 32, 32, 1)

    pred = np.argmax(model.predict(img), axis=1)[0]  # FIX: replaces predict_classes
    print("predicted sign:", pred)


def main():
    np.random.seed(0)
    random.seed(0)

    # ---------- Load ----------
    X_train, y_train, X_val, y_val, X_test, y_test = load_pickles("german-traffic-signs")

    print("Raw shapes:")
    print("X_train:", X_train.shape)
    print("X_val:  ", X_val.shape)
    print("X_test: ", X_test.shape)

    # ---------- Assertions (your original tests) ----------
    assert X_train.shape[0] == y_train.shape[0], "The number of images is not equal to the number of labels."
    assert X_train.shape[1:] == (32, 32, 3), "The dimensions of the images are not 32 x 32 x 3."
    assert X_val.shape[0] == y_val.shape[0], "The number of images is not equal to the number of labels."
    assert X_val.shape[1:] == (32, 32, 3), "The dimensions of the images are not 32 x 32 x 3."
    assert X_test.shape[0] == y_test.shape[0], "The number of images is not equal to the number of labels."
    assert X_test.shape[1:] == (32, 32, 3), "The dimensions of the images are not 32 x 32 x 3."

    # ---------- Optional: visualize distribution ----------
    visualize_distribution(X_train, y_train, "german-traffic-signs")

    # ---------- Show one sample ----------
    plt.figure()
    plt.imshow(X_train[1000])
    plt.axis("off")
    print("Sample shape:", X_train[1000].shape)
    print("Sample label:", y_train[1000])
    plt.show()

    # ---------- Preprocess all images ----------
    X_train_p, X_val_p, X_test_p = preprocess_sets(X_train, X_val, X_test)
    print("Preprocessed shapes:")
    print("X_train:", X_train_p.shape)
    print("X_val:  ", X_val_p.shape)
    print("X_test: ", X_test_p.shape)

    # ---------- Data augmentation ----------
    datagen = build_datagen(X_train_p)

    # quick preview augmented batch
    batches = datagen.flow(X_train_p, y_train, batch_size=15)
    X_batch, y_batch = next(batches)
    fig, axs = plt.subplots(1, 15, figsize=(20, 5))
    fig.tight_layout()
    for i in range(15):
        axs[i].imshow(X_batch[i].reshape(32, 32), cmap=plt.get_cmap("gray"))
        axs[i].axis("off")
    plt.show()

    # ---------- One-hot labels ----------
    num_classes = 43
    y_train_cat = to_categorical(y_train, num_classes)
    y_val_cat   = to_categorical(y_val, num_classes)
    y_test_cat  = to_categorical(y_test, num_classes)

    # ---------- Model ----------
    model = modified_model(num_classes)
    model.summary()

    # ---------- Train (FIX: fit_generator -> fit) ----------
    history = model.fit(
        datagen.flow(X_train_p, y_train_cat, batch_size=50),
        steps_per_epoch=2000,
        epochs=10,
        validation_data=(X_val_p, y_val_cat),
        shuffle=True,
    )

    # ---------- Plots ----------
    plot_history(history)

    # ---------- Evaluate ----------
    score = model.evaluate(X_test_p, y_test_cat, verbose=0)
    print("Test score:", score[0])
    print("Test accuracy:", score[1])

    # ---------- Predict from a web image ----------
    url = "https://c8.alamy.com/comp/A0RX23/cars-and-automobiles-must-turn-left-ahead-sign-A0RX23.jpg"
    predict_from_url(model, url)


if __name__ == "__main__":
    main()
plt.show()
input("Done. Press Enter to exit...")
