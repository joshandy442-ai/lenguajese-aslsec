import csv
import glob
import os

from bootstrap_env import usar_venv_del_proyecto
from runtime_utils import configurar_salida_limpia, silenciar_stderr

usar_venv_del_proyecto()
configurar_salida_limpia()

import cv2
import mediapipe as mp
import numpy as np

from landmark_utils import SEQUENCE_LENGTH, landmarks_to_features


ARCHIVO_ESTATICO = "datos_manos.csv"
CARPETA_DINAMICA = "datos_dinamicos"


def pedir_letra():
    while True:
        letra = input("Letra a grabar: ").strip().upper()
        if len(letra) == 1 and letra.isalpha():
            return letra
        print("Ingresa una sola letra del alfabeto.")


def asegurar_csv():
    if os.path.exists(ARCHIVO_ESTATICO):
        return

    encabezado = [coord for i in range(21) for coord in (f"x{i}", f"y{i}")]
    with open(ARCHIVO_ESTATICO, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(encabezado + ["label"])


def siguiente_indice(letra):
    existentes = glob.glob(os.path.join(CARPETA_DINAMICA, f"{letra}_*.npy"))
    indices = []
    for ruta in existentes:
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        partes = nombre.split("_")
        if len(partes) >= 2 and partes[-1].isdigit():
            indices.append(int(partes[-1]))
    return max(indices, default=-1) + 1


def main():
    letra = pedir_letra()
    asegurar_csv()
    os.makedirs(CARPETA_DINAMICA, exist_ok=True)

    contador = siguiente_indice(letra)
    grabando = False
    secuencia = []
    ultimos_datos = None

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    with silenciar_stderr():
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        raise RuntimeError("No se pudo abrir la camara")

    print("Presiona 's' para guardar estatico, 'r' para dinamico, ESC para salir")

    while True:
        ret, frame = cam.read()
        if not ret:
            print("No se pudo capturar imagen")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with silenciar_stderr():
            result = hands.process(rgb)

        hay_mano = bool(result.multi_hand_landmarks)
        if hay_mano:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            ultimos_datos = landmarks_to_features(hand)

            if grabando:
                secuencia.append(ultimos_datos)
                if len(secuencia) >= SEQUENCE_LENGTH:
                    ruta = os.path.join(CARPETA_DINAMICA, f"{letra}_{contador}.npy")
                    np.save(ruta, np.asarray(secuencia, dtype=np.float32))
                    print(f"Secuencia {contador} guardada para {letra}")
                    contador += 1
                    grabando = False
                    secuencia = []

            status = f"Grabando dinamico {len(secuencia)}/{SEQUENCE_LENGTH}" if grabando else "Listo"
            color = (0, 255, 0) if not grabando else (0, 200, 255)
            cv2.putText(frame, f"{letra} - {status}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        else:
            cv2.putText(frame, "Manten la mano visible", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Captura", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break
        if key == ord("s"):
            if ultimos_datos is None or not hay_mano:
                print("No hay mano visible para guardar estatico")
                continue
            with open(ARCHIVO_ESTATICO, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(ultimos_datos.tolist() + [letra])
            print("Guardado estatico")
        elif key == ord("r"):
            if not hay_mano:
                print("No hay mano visible para iniciar dinamico")
                continue
            if not grabando:
                grabando = True
                secuencia = []
                print("Iniciando grabacion dinamica...")

    cam.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
