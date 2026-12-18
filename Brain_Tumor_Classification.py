"""
Brain Tumor MRI Classification with EfficientNetB0 (transfer learning).

Classes: glioma, meningioma, notumor, pituitary

Usage:
    # train + evaluate (saves the model and result plots)
    python Brain_Tumor_Classification.py train

    # predict the class of a single MRI image
    python Brain_Tumor_Classification.py predict path/to/image.jpg
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model


# Configuration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "Training")
TEST_DIR = os.path.join(BASE_DIR, "data", "Testing")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(BASE_DIR, "brain_tumor_efficientnetb0_finetuned.keras")
LEGACY_MODEL_PATH = os.path.join(BASE_DIR, "brain_tumor_efficientnetb0_finetuned.h5")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_SPLIT = 0.2          # 20% of the training images are held out for validation
SEED = 42
FINE_TUNE_LAYERS = 20    # number of EfficientNetB0 layers unfrozen in stage 2

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]



# Data

def load_datasets(augment=False):
    """Train / validation split from the Training folder; Testing folder is used only for final evaluation."""
    common = dict(image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="categorical")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=VAL_SPLIT, subset="training", seed=SEED, **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=VAL_SPLIT, subset="validation", seed=SEED, **common)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, shuffle=False, **common)

    assert train_ds.class_names == CLASS_NAMES, f"Unexpected class folders: {train_ds.class_names}"

    if augment:
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ])
        train_ds = train_ds.map(lambda x, y: (augmentation(x, training=True), y),
                                num_parallel_calls=tf.data.AUTOTUNE)

    autotune = tf.data.AUTOTUNE
    return (train_ds.prefetch(autotune), val_ds.prefetch(autotune), test_ds.prefetch(autotune))


def plot_class_distribution():
    counts = {c: len(os.listdir(os.path.join(TRAIN_DIR, c))) for c in CLASS_NAMES}
    print("Training images per class:", counts)
    plt.figure(figsize=(6, 4))
    plt.bar(counts.keys(), counts.values(), color="steelblue")
    plt.title("Training Set: Class Distribution")
    plt.ylabel("Number of Images")
    save_plot("class_distribution.png")



# Model

def build_model():
    # EfficientNetB0 includes its own input rescaling, so images are passed in as 0-255 pixels
    base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=IMG_SIZE + (3,))
    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    output = Dense(len(CLASS_NAMES), activation="softmax")(x)
    return Model(inputs=base_model.input, outputs=output), base_model


def unfreeze_top_layers(base_model, n_layers):
    """Unfreeze the last n layers for fine-tuning. BatchNormalization layers stay frozen
    so their statistics are not destroyed by small batches (recommended by Keras)."""
    base_model.trainable = True
    for layer in base_model.layers[:-n_layers]:
        layer.trainable = False
    for layer in base_model.layers[-n_layers:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def callbacks():
    return [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
    ]



# Evaluation & plots

def save_plot(filename):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_history(history, history_fine):
    acc = history.history["accuracy"] + history_fine.history["accuracy"]
    val_acc = history.history["val_accuracy"] + history_fine.history["val_accuracy"]
    loss = history.history["loss"] + history_fine.history["loss"]
    val_loss = history.history["val_loss"] + history_fine.history["val_loss"]
    fine_start = len(history.history["accuracy"])

    plt.figure(figsize=(12, 5))
    for i, (train, val, title) in enumerate([(acc, val_acc, "Accuracy"), (loss, val_loss, "Loss")]):
        plt.subplot(1, 2, i + 1)
        plt.plot(train, label=f"Training {title}")
        plt.plot(val, label=f"Validation {title}")
        plt.axvline(x=fine_start - 0.5, color="gray", linestyle="--", label="Fine-tuning starts")
        plt.xlabel("Epoch")
        plt.legend()
        plt.title(f"{title} over Epochs")
    save_plot("training_history.png")


def evaluate(model, test_ds):
    y_true = np.argmax(np.concatenate([y for _, y in test_ds], axis=0), axis=1)
    y_pred = np.argmax(model.predict(test_ds), axis=1)

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    save_plot("confusion_matrix.png")

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred)
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    plt.figure(figsize=(8, 5))
    plt.bar(x - width, precision, width, label="Precision")
    plt.bar(x, recall, width, label="Recall")
    plt.bar(x + width, f1, width, label="F1-score")
    plt.xticks(x, CLASS_NAMES)
    plt.ylim(0, 1.1)
    plt.legend()
    plt.title("Per-Class Performance")
    save_plot("per_class_performance.png")


def plot_sample_predictions(model, test_ds):
    images, labels = next(iter(test_ds.unbatch().shuffle(1600, seed=SEED).batch(9)))
    preds = model.predict(images, verbose=0)
    plt.figure(figsize=(12, 12))
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        true_label = CLASS_NAMES[np.argmax(labels[i])]
        pred_label = CLASS_NAMES[np.argmax(preds[i])]
        color = "green" if true_label == pred_label else "red"
        plt.title(f"True: {true_label}\nPred: {pred_label} ({np.max(preds[i]) * 100:.1f}%)", color=color)
        plt.axis("off")
    save_plot("sample_predictions.png")



# Commands

def train(epochs_head, epochs_fine, augment):
    plot_class_distribution()
    train_ds, val_ds, test_ds = load_datasets(augment=augment)
    model, base_model = build_model()
    model.summary()

    # Stage 1: train only the new classification head
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, callbacks=callbacks())

    # Stage 2: fine-tune the top layers of EfficientNetB0 with a small learning rate
    unfreeze_top_layers(base_model, FINE_TUNE_LAYERS)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    history_fine = model.fit(train_ds, validation_data=val_ds, epochs=epochs_fine, callbacks=callbacks())

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    plot_history(history, history_fine)
    # The test set is used only here, once, after all training decisions are made
    evaluate(model, test_ds)
    plot_sample_predictions(model, test_ds)


def load_trained_model():
    for path in (MODEL_PATH, LEGACY_MODEL_PATH):
        if os.path.exists(path):
            print(f"Loading model from {path}")
            return tf.keras.models.load_model(path)
    raise FileNotFoundError("No trained model found. Run: python Brain_Tumor_Classification.py train")


def predict(img_path):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")
    model = load_trained_model()

    img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
    img_array = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)
    probs = model.predict(img_array, verbose=0)[0]

    predicted_class = CLASS_NAMES[np.argmax(probs)]
    confidence = np.max(probs) * 100
    print(f"\nPrediction: {predicted_class} ({confidence:.2f}% confidence)")
    for cls, p in zip(CLASS_NAMES, probs):
        print(f"   {cls:<11} {p * 100:6.2f}%")

    plt.imshow(img)
    plt.title(f"Prediction: {predicted_class} ({confidence:.2f}% confidence)")
    plt.axis("off")
    save_plot("prediction.png")
    return predicted_class, confidence


def main():
    parser = argparse.ArgumentParser(description="Brain tumor MRI classification (EfficientNetB0)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train and evaluate the model")
    p_train.add_argument("--epochs-head", type=int, default=10, help="epochs for stage 1 (frozen base)")
    p_train.add_argument("--epochs-fine", type=int, default=10, help="epochs for stage 2 (fine-tuning)")
    p_train.add_argument("--augment", action="store_true", help="apply data augmentation to training images")

    p_pred = sub.add_parser("predict", help="predict the class of one MRI image")
    p_pred.add_argument("image", help="path to an MRI image")

    args = parser.parse_args()
    if args.command == "train":
        train(args.epochs_head, args.epochs_fine, args.augment)
    else:
        predict(args.image)


if __name__ == "__main__":
    main()
