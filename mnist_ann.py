"""
MNIST el yazısı rakam sınıflandırması — Yapay Sinir Ağı (ANN)

Kurulum:
    pip install -r requirements.txt

Çalıştırma:
    python mnist_ann.py
"""

import warnings

import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings("ignore")

# 1. Veri setini yükle
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# İlk altı eğitim görüntüsünü görselleştir
plt.figure(figsize=(10, 5))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"index: {i}, label: {y_train[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()

# 2. Görüntüleri düzleştir ve normalize et (28x28 -> 784, 0-255 -> 0-1)
x_train = x_train.reshape((x_train.shape[0], 28 * 28)).astype("float32") / 255.0
x_test = x_test.reshape((x_test.shape[0], 28 * 28)).astype("float32") / 255.0

# 3. Etiketleri One-Hot Encoding formatına dönüştür
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 4. ANN modelini oluştur
model = Sequential([
    Dense(512, activation="relu", input_shape=(28 * 28,)),
    Dense(256, activation="tanh"),
    Dense(10, activation="softmax"),
])

model.summary()

# 5. Modeli derle
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# 6. Callback'leri tanımla
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

checkpoint = ModelCheckpoint(
    "ann_best_model.keras",
    monitor="val_loss",
    save_best_only=True,
)

# 7. Modeli eğit
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=60,
    validation_split=0.2,
    callbacks=[early_stopping, checkpoint],
)

# 8. En iyi kaydedilmiş modeli yükle ve test et
best_model = load_model("ann_best_model.keras")
test_loss, test_acc = best_model.evaluate(x_test, y_test)

print(f"Test Loss: {test_loss:.6f}")
print(f"Test Accuracy: {test_acc:.6f}")

# 9. Accuracy grafiği
plt.figure()
plt.plot(history.history["accuracy"], marker="o", label="train accuracy")
plt.plot(history.history["val_accuracy"], marker="o", label="validation accuracy")
plt.title("ANN Accuracy and MNIST Dataset")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 10. Loss grafiği
plt.figure()
plt.plot(history.history["loss"], marker="o", label="train loss")
plt.plot(history.history["val_loss"], marker="o", label="validation loss")
plt.title("ANN Loss and MNIST Dataset")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
