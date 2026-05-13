import glob
import json
import os
from collections import Counter

from bootstrap_env import usar_venv_del_proyecto
from runtime_utils import configurar_salida_limpia

usar_venv_del_proyecto()
configurar_salida_limpia()

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from landmark_utils import (
    FEATURE_SIZE,
    MODEL_FEATURE_SIZE,
    SEQUENCE_LENGTH,
    TOTAL_FEATURE_SIZE,
    add_motion_features,
    add_motion_features_total,
    add_total_features,
    compute_extra_features,
    motion_energy,
    static_to_sequence,
    to_fixed_sequence,
)


ARCHIVO_ESTATICO = "datos_manos.csv"
CARPETA_DINAMICA = "datos_dinamicos"
MODELO_KERAS = "modelo_landmarks.keras"
ETIQUETAS = "etiquetas2.npy"
METADATA = "modelo_landmarks_meta.json"
RANDOM_SEED = 42


def limpiar_etiqueta(label):
    return str(label).strip().upper()


def cargar_estaticos():
    if not os.path.exists(ARCHIVO_ESTATICO):
        print(f"No existe {ARCHIVO_ESTATICO}; se omiten datos estaticos.")
        return [], []

    data = pd.read_csv(ARCHIVO_ESTATICO)
    if "label" not in data.columns:
        raise ValueError(f"{ARCHIVO_ESTATICO} debe tener una columna 'label'")

    features = data.drop("label", axis=1).apply(pd.to_numeric, errors="coerce")
    labels = data["label"].map(limpiar_etiqueta)
    validos = labels.ne("") & features.notna().all(axis=1)

    descartados = len(data) - int(validos.sum())
    if descartados:
        print(f"Se descartaron {descartados} filas estaticas incompletas.")

    x = []
    y = []
    for valores, label in zip(features[validos].values, labels[validos].values):
        if len(valores) != FEATURE_SIZE:
            raise ValueError(f"Cada fila estatica debe tener {FEATURE_SIZE} valores")
        x.append(static_to_sequence(valores))
        y.append(label)
    return x, y


def cargar_dinamicos():
    archivos = sorted(glob.glob(os.path.join(CARPETA_DINAMICA, "*.npy")))
    x = []
    y = []
    for ruta in archivos:
        try:
            seq = np.load(ruta)
            x.append(to_fixed_sequence(seq, SEQUENCE_LENGTH))
        except Exception as exc:
            print(f"Se omite {ruta}: {exc}")
            continue

        label = os.path.basename(ruta).split("_")[0]
        y.append(limpiar_etiqueta(label))
    return x, y


def aumentar_secuencia(seq, rng, ruido=0.018, max_rot=18):
    seq = np.asarray(seq, dtype=np.float32)
    aumentada = seq.copy()

    # Rotation augmentation (wrist is at origin, rotate around it)
    angle = rng.uniform(-max_rot, max_rot)
    if abs(angle) > 1.5:
        theta = np.radians(angle)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts = aumentada.reshape(-1, 21, 2)
        pts[:] = pts @ rot.T

    aumentada += rng.normal(0, ruido, size=aumentada.shape).astype(np.float32)

    if len(aumentada) > 2:
        shift = int(rng.integers(-1, 2))
        if shift:
            aumentada = np.roll(aumentada, shift, axis=0)
            if shift > 0:
                aumentada[:shift] = aumentada[shift]
            else:
                aumentada[shift:] = aumentada[shift - 1]
    return aumentada


def aumentar_dataset(x, y):
    rng = np.random.default_rng(RANDOM_SEED)
    x_aug = []
    y_aug = []

    for seq, label in zip(x, y):
        x_aug.append(seq)
        y_aug.append(label)

        energia = motion_energy(seq)
        repeticiones = 3 if energia > 0.015 else 2
        for _ in range(repeticiones):
            x_aug.append(aumentar_secuencia(seq, rng))
            y_aug.append(label)

    return x_aug, y_aug


def balancear_con_aumento(x, y):
    conteo = Counter(y)
    objetivo = max(60, max(conteo.values()))
    rng = np.random.default_rng(RANDOM_SEED)

    x_aug = list(x)
    y_aug = list(y)
    por_clase = {}
    for seq, label in zip(x, y):
        por_clase.setdefault(label, []).append(seq)

    for label, secuencias in por_clase.items():
        faltan = objetivo - len(secuencias)
        for i in range(faltan):
            base = secuencias[i % len(secuencias)]
            x_aug.append(aumentar_secuencia(base, rng))
            y_aug.append(label)
    return np.asarray(x_aug, dtype=np.float32), np.asarray(y_aug)


def crear_modelo(num_clases):
    return keras.Sequential([
        keras.layers.Input(shape=(SEQUENCE_LENGTH, MODEL_FEATURE_SIZE)),
        keras.layers.LayerNormalization(),
        keras.layers.Conv1D(48, kernel_size=3, padding="same", activation="relu"),
        keras.layers.Dropout(0.30),
        keras.layers.Bidirectional(keras.layers.LSTM(48, return_sequences=True)),
        keras.layers.Dropout(0.35),
        keras.layers.Bidirectional(keras.layers.LSTM(32)),
        keras.layers.Dense(48, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(1e-3)),
        keras.layers.Dropout(0.35),
        keras.layers.Dense(num_clases, activation="softmax"),
    ])


def main():
    x_static, y_static = cargar_estaticos()
    x_dynamic, y_dynamic = cargar_dinamicos()

    x = x_static + x_dynamic
    y = y_static + y_dynamic
    if not x:
        raise RuntimeError("No hay datos para entrenar.")

    conteo_original = Counter(y)
    print("Muestras originales por clase:", dict(sorted(conteo_original.items())))
    if len(conteo_original) < 2:
        raise RuntimeError("Necesitas al menos 2 clases distintas para entrenar un clasificador.")
    for label, count in sorted(conteo_original.items()):
        if count < 20:
            print(f"Aviso: la clase {label} tiene solo {count} muestras reales; conviene grabar mas.")

    x, y = aumentar_dataset(x, y)
    x, y = balancear_con_aumento(x, y)
    x = np.asarray([add_motion_features_total(add_total_features(seq)) for seq in x], dtype=np.float32)
    y = np.asarray(y)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    conteo_balanceado = Counter(y)
    print("Muestras usadas por clase:", dict(sorted(conteo_balanceado.items())))
    print("Etiquetas:", list(encoder.classes_))

    stratify = y_encoded if min(Counter(y_encoded).values()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y_encoded,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=stratify,
    )

    model = crear_modelo(len(encoder.classes_))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weight = {int(cls): float(weight) for cls, weight in zip(np.unique(y_train), class_weights)}

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=5e-4,
            patience=12,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-5,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        epochs=250,
        batch_size=16,
        validation_data=(x_test, y_test),
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Validacion final - loss: {loss:.4f}, accuracy: {acc:.4f}")
    print(f"Epocas entrenadas: {len(history.history['loss'])}")

    model.save(MODELO_KERAS)
    np.save(ETIQUETAS, encoder.classes_)
    with open(METADATA, "w", encoding="utf-8") as f:
        json.dump(
            {
                "sequence_length": SEQUENCE_LENGTH,
                "feature_size": MODEL_FEATURE_SIZE,
                "labels": encoder.classes_.tolist(),
                "original_counts": dict(sorted(conteo_original.items())),
                "training_counts": dict(sorted(conteo_balanceado.items())),
                "validation_accuracy": float(acc),
                "validation_loss": float(loss),
            },
            f,
            indent=2,
        )
    print("Modelo de landmarks listo.")


if __name__ == "__main__":
    main()
