import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
CLASS_NAMES = ["Airplane", "Automobile", "Bird", "Cat", "Deer",
               "Dog", "Frog", "Horse", "Ship", "Truck"]

def build_model():
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax")
    ])
    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def main():
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Normalize pixel values from 0-255 to 0-1 and one-hot encode labels.
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)

    print("Training images:", len(x_train), "| Testing images:", len(x_test))
    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(OUT, "best_cnn_model.keras"),
            monitor="val_accuracy", save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True)
    ]

    history = model.fit(
        x_train, y_train_cat,
        epochs=15,
        batch_size=64,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate the best available model on the independent 10,000-image test set.
    best_path = os.path.join(OUT, "best_cnn_model.keras")
    if os.path.exists(best_path):
        model = tf.keras.models.load_model(best_path)
    test_loss, test_accuracy = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"\nTest accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")

    model.save(os.path.join(OUT, "cnn_image_classifier.keras"))
    predictions = np.argmax(model.predict(x_test, batch_size=128, verbose=1), axis=1)
    actual = y_test.flatten()

    report = classification_report(actual, predictions, target_names=CLASS_NAMES, digits=4)
    with open(os.path.join(OUT, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
        f.write(f"\nTest accuracy: {test_accuracy * 100:.2f}%\nTest loss: {test_loss:.4f}\n")

    cm = confusion_matrix(actual, predictions)
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("CIFAR-10 CNN Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=160)
    plt.close(fig)

    for metric, title, filename in [
        ("accuracy", "Training and Validation Accuracy", "accuracy_graph.png"),
        ("loss", "Training and Validation Loss", "loss_graph.png")
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history.history[metric], label=f"Training {metric}")
        ax.plot(history.history[f"val_{metric}"], label=f"Validation {metric}")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, filename), dpi=160)
        plt.close(fig)

    with open(os.path.join(OUT, "evaluation_summary.txt"), "w", encoding="utf-8") as f:
        f.write("CNN Feature Extractor and Image Classifier - CIFAR-10\n")
        f.write(f"Test images: {len(x_test)}\nEpochs configured: 15\n")
        f.write(f"Test accuracy: {test_accuracy * 100:.2f}%\n")
        f.write(f"Test loss: {test_loss:.4f}\n")
        f.write("Optimizer: Adam\nLoss: Categorical Cross-Entropy\n")
    print("\nCompleted. Check the outputs folder for the model, graphs and evaluation files.")

if __name__ == "__main__":
    main()
