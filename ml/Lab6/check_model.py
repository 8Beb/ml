import os
import numpy as np
import tensorflow as tf
from PIL import Image
import tkinter as tk
from tkinter import filedialog

MODEL_PATH = "cnn_model.keras"
CLASSES_PATH = "classes.txt"
DATASET_DIR = "dataset"
IMG_SIZE = (96, 96)

if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
    print("Ошибка: модель или classes.txt не найдены! train.py.")
    exit()

with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = [line.strip() for line in f if line.strip()]

print("Загрузка модели...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"Модель загружена! Классы: {CLASS_NAMES}\n")


def evaluate_on_folder():
    if not os.path.exists(DATASET_DIR):
        print(f"Папка '{DATASET_DIR}' не найдена.")
        return

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=32,
        label_mode="int",
        shuffle=False
    )
    loss, accuracy = model.evaluate(val_ds, verbose=1)
    print(f"\n>>> Точность классификатора на проверочной выборке: {accuracy * 100:.2f}% <<<\n")


def predict_single_image():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        title="Выберите изображение для классификации",
        filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    root.destroy()

    if not file_path:
        print("Файл не выбран.\n")
        return

    img = Image.open(file_path).convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img, dtype="float32")
    img_array = np.expand_dims(img_array, axis=0)

    probs = model.predict(img_array, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    print("\n" + "=" * 45)
    print(f"Файл: {os.path.basename(file_path)}")
    print(f"Предсказанный класс: {CLASS_NAMES[pred_idx]}")
    print(f"Уверенность: {probs[pred_idx] * 100:.2f}%")
    print("Вероятности по всем классам:")
    for name, p in zip(CLASS_NAMES, probs):
        print(f"  - {name}: {p * 100:.2f}%")
    print("=" * 45 + "\n")


while True:
    print("1 - Проверить точность модели на проверочной выборке")
    print("2 - Выбрать свою картинку с компьютера и распознать её")
    print("0 - Выход")

    choice = input("Ваш выбор: ").strip()
    if choice == "1":
        evaluate_on_folder()
    elif choice == "2":
        predict_single_image()
    elif choice == "0":
        break
    else:
        print("Неверный выбор.\n")