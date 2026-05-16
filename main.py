from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42
EXPECTED_CLASSES = {"rock", "paper", "scissors"}

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PLOT_PATH = BASE_DIR / "history_plot.png"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"


def resolve_dataset_dir(base_dir: Path) -> Path:
    candidate_names = [
        "rockpaperscissors",
        "rock-paper-scissors",
        "rock_paper_scissors",
        "rps-cv-images",
    ]

    for candidate_name in candidate_names:
        candidate_dir = base_dir / candidate_name
        if candidate_dir.exists() and candidate_dir.is_dir():
            return candidate_dir

    for candidate_dir in base_dir.iterdir():
        if not candidate_dir.is_dir():
            continue

        child_names = {
            child.name.lower()
            for child in candidate_dir.iterdir()
            if child.is_dir()
        }
        if EXPECTED_CLASSES.issubset(child_names):
            return candidate_dir

    available_items = sorted(item.name for item in base_dir.iterdir())
    available_text = ", ".join(available_items) if available_items else "(folder kosong)"
    raise FileNotFoundError(
        "Folder dataset tidak ditemukan di Pertemuan8. "
        "Pastikan hasil ekstrak dataset berisi subfolder rock, paper, dan scissors. "
        f"Isi folder saat ini: {available_text}"
    )


def build_generators(dataset_dir: Path):
    datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)

    train_generator = datagen.flow_from_directory(
        dataset_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        seed=SEED,
    )

    validation_generator = datagen.flow_from_directory(
        dataset_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=SEED,
    )

    return train_generator, validation_generator


def build_model():
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=(*IMAGE_SIZE, 3)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(512, activation="relu"),
            Dense(3, activation="softmax"),
        ]
    )

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["accuracy"], label="Training Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Training Loss")
    axes[1].plot(history.history["val_loss"], label="Validation Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(HISTORY_PLOT_PATH, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names):
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, matrix[row, col], ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)


def evaluate_model(model, validation_generator):
    validation_generator.reset()
    loss, accuracy = model.evaluate(validation_generator, verbose=0)
    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy:.4f}")

    validation_generator.reset()
    probabilities = model.predict(validation_generator, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = validation_generator.classes

    class_names = list(validation_generator.class_indices.keys())
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    plot_confusion_matrix(y_true, y_pred, class_names)


def main():
    dataset_dir = resolve_dataset_dir(BASE_DIR)
    print(f"Menggunakan dataset dari: {dataset_dir}")

    train_generator, validation_generator = build_generators(dataset_dir)
    model = build_model()

    model.summary()

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=EPOCHS,
    )

    plot_history(history)
    evaluate_model(model, validation_generator)

    print("\nModel dan grafik sudah disimpan.")
    print(f"- {HISTORY_PLOT_PATH}")
    print(f"- {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
