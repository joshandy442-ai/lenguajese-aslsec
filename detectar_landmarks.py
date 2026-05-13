import os
import json
import subprocess
import tempfile
import threading
import time
from collections import Counter, deque

from bootstrap_env import usar_venv_del_proyecto
from runtime_utils import configurar_salida_limpia, silenciar_stderr

usar_venv_del_proyecto()
configurar_salida_limpia()

import cv2
import mediapipe as mp
import numpy as np

from landmark_utils import MODEL_FEATURE_SIZE, SEQUENCE_LENGTH, add_motion_features_total, landmarks_to_features_full


MODELO = "modelo_landmarks.keras"
ETIQUETAS = "etiquetas2.npy"
METADATA = "modelo_landmarks_meta.json"
UMBRAL_CONFIANZA = 0.82
UMBRAL_MARGEN = 0.20
FRAMES_ESTABLES = 5
COOLDOWN_LETRA = 0.75
TIEMPO_PALABRA = 6.0
TIEMPO_ESPACIO = 1.5
HISTORIAL_PREDICCIONES = 10
FRAMES_ESTABLES_CONFUSOS = 8
CONFUSABLES = {("U", "R"), ("T", "S"), ("C", "O"), ("K", "P"), ("E", "O"),("P", "Z"),("U", "V")}
AUDIO_LOCK = threading.Lock()


def reproducir_audio(texto):
    archivo_wav = None
    try:
        import pygame

        texto = str(texto).strip()
        if not texto:
            return

        # Offline TTS using Windows SAPI (System.Speech) -> WAV file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            archivo_wav = tmp.name

        safe_text = texto.replace("'", "''")
        safe_wav = archivo_wav.replace("'", "''")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$voz = $s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo } | "
            "Where-Object { $_.Culture.Name -like 'es*' } | Select-Object -First 1; "
            "if ($voz) { $s.SelectVoice($voz.Name) }; "
            f"$s.SetOutputToWaveFile('{safe_wav}'); "
            f"$s.Speak('{safe_text}'); "
            "$s.Dispose()"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Playback with pygame
        with AUDIO_LOCK:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1)
            sonido = pygame.mixer.Sound(archivo_wav)
            canal = sonido.play()
            while canal is not None and canal.get_busy():
                time.sleep(0.03)
    except Exception as exc:
        print(f"No se pudo reproducir audio: {exc}")
    finally:
        if archivo_wav and os.path.exists(archivo_wav):
            try:
                os.remove(archivo_wav)
            except OSError:
                pass


def hablar(texto):
    hilo = threading.Thread(target=reproducir_audio, args=(texto,), daemon=True)
    hilo.start()


def cargar_modelo():
    if not os.path.exists(MODELO):
        raise FileNotFoundError(f"No existe {MODELO}. Ejecuta entrenar_landmarks.py primero.")
    if not os.path.exists(ETIQUETAS):
        raise FileNotFoundError(f"No existe {ETIQUETAS}. Ejecuta entrenar_landmarks.py primero.")

    try:
        with silenciar_stderr():
            from tensorflow.keras.models import load_model

            modelo = load_model(MODELO, compile=False)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"No se pudo abrir {MODELO}. Probablemente fue guardado con otra version "
            "de TensorFlow/Keras. Ejecuta .\\.venv\\Scripts\\python.exe entrenar_landmarks.py "
            "para regenerarlo con este entorno."
        ) from exc

    etiquetas = np.load(ETIQUETAS, allow_pickle=True)
    if os.path.exists(METADATA):
        with open(METADATA, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        if metadata.get("feature_size") != MODEL_FEATURE_SIZE:
            raise ValueError("Los metadatos del modelo no coinciden. Reentrena el modelo.")

    input_shape = modelo.input_shape
    if input_shape[-2:] != (SEQUENCE_LENGTH, MODEL_FEATURE_SIZE):
        raise ValueError(
            f"El modelo espera {input_shape}, pero el detector usa "
            f"({SEQUENCE_LENGTH}, {MODEL_FEATURE_SIZE}). Reentrena el modelo."
        )
    return modelo, etiquetas


def prediccion_suavizada(historial):
    validas = [item for item in historial if item[0] is not None]
    if not validas:
        return None, 0.0
    labels = [label for label, _, _ in validas]
    label, votos = Counter(labels).most_common(1)[0]
    confianzas = [conf for pred_label, conf, _ in validas if pred_label == label]
    soporte = votos / len(historial)
    return label, float(np.mean(confianzas) * soporte)


def main():
    modelo, etiquetas = cargar_modelo()
    print("Etiquetas disponibles:", etiquetas)
    if len(etiquetas) < 3:
        print("Aviso: este modelo tiene muy pocas clases. Graba mas letras/gestos y reentrena.")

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

    buffer_frames = deque(maxlen=SEQUENCE_LENGTH)
    historial = deque(maxlen=HISTORIAL_PREDICCIONES)
    letra_actual = ""
    letra_confirmada = ""
    contador_estabilidad = 0
    ultimo_agregado = 0.0
    oracion = ""
    palabra = ""
    ultima_letra_tiempo = time.time()
    sin_mano_desde = 0.0

    while True:
        ret, frame = cam.read()
        if not ret:
            print("No se pudo capturar imagen")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with silenciar_stderr():
            result = hands.process(rgb)

        letra_mostrar = ""
        confianza_mostrar = 0.0

        if result.multi_hand_landmarks:
            sin_mano_desde = 0.0
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            buffer_frames.append(landmarks_to_features_full(hand))

            if len(buffer_frames) == SEQUENCE_LENGTH:
                seq_base = np.asarray(buffer_frames, dtype=np.float32)
                seq = add_motion_features_total(seq_base).reshape(1, SEQUENCE_LENGTH, MODEL_FEATURE_SIZE)
                pred = modelo.predict(seq, verbose=0)[0]
                indice = int(np.argmax(pred))
                confianza = float(pred[indice])
                orden = np.argsort(pred)
                segunda = float(pred[orden[-2]]) if len(pred) > 1 else 0.0
                margen = confianza - segunda
                letra = str(etiquetas[indice])
                segunda_letra = str(etiquetas[orden[-2]]) if len(pred) > 1 else ""

                es_confusable = bool(CONFUSABLES & {(letra, segunda_letra), (segunda_letra, letra)})

                umbral_c = UMBRAL_CONFIANZA
                umbral_m = UMBRAL_MARGEN
                establos_needed = FRAMES_ESTABLES
                if es_confusable:
                    umbral_c = UMBRAL_CONFIANZA * 1.10
                    umbral_m = UMBRAL_MARGEN * 1.50
                    establos_needed = FRAMES_ESTABLES_CONFUSOS

                if confianza >= umbral_c and margen >= umbral_m:
                    historial.append((letra, confianza, margen))
                else:
                    historial.append((None, confianza, margen))

                letra_suave, confianza_suave = prediccion_suavizada(historial)
                if letra_suave and confianza_suave >= UMBRAL_CONFIANZA * 0.75:
                    letra_mostrar = letra_suave
                    confianza_mostrar = confianza_suave

                    if letra_suave == letra_actual:
                        contador_estabilidad += 1
                    else:
                        letra_actual = letra_suave
                        contador_estabilidad = 1

                    ahora = time.time()
                    if (
                        contador_estabilidad >= establos_needed
                        and ahora - ultimo_agregado >= COOLDOWN_LETRA
                        and letra_actual != letra_confirmada
                    ):
                        palabra += letra_actual
                        letra_confirmada = letra_actual
                        ultimo_agregado = ahora
                        ultima_letra_tiempo = ahora
                        print("Palabra:", palabra)
        else:
            ahora = time.time()
            if sin_mano_desde == 0.0:
                sin_mano_desde = ahora
            else:
                tiempo_sin_mano = ahora - sin_mano_desde
                if tiempo_sin_mano >= TIEMPO_PALABRA and palabra:
                    if palabra.strip() and (not oracion.endswith(palabra.strip() + " ")):
                        oracion += palabra.strip() + " "
                    print("Oracion:", oracion)
                    hablar(oracion.strip())
                    palabra = ""
                    sin_mano_desde = 0.0
                elif tiempo_sin_mano >= TIEMPO_ESPACIO and palabra and not palabra.endswith(" "):
                    palabra += " "

            buffer_frames.clear()
            historial.clear()
            letra_actual = ""
            letra_confirmada = ""
            contador_estabilidad = 0

        if palabra and (time.time() - ultima_letra_tiempo > TIEMPO_PALABRA * 1.5):
            oracion += palabra.strip() + " "
            print("Oracion:", oracion)
            hablar(oracion.strip())
            palabra = ""

        if letra_mostrar:
            cv2.putText(frame, f"{letra_mostrar} ({confianza_mostrar:.2f})",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Palabra: {palabra}",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f"Oracion: {oracion}",
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "ESC=salir  BKSP=borrar  ENTER=palabra  C=oracion  R=limpiar",
                    (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Traductor PRO", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            if oracion.strip():
                print("Diciendo oracion completa:", oracion)
                hablar(oracion.strip())
            break
        elif key == 8 and palabra:  # Backspace
            palabra = palabra[:-1].rstrip()
            print("Palabra:", palabra if palabra else "(vacia)")
        elif key == 13:  # Enter
            if palabra:
                oracion += palabra.strip() + " "
                print("Diciendo:", palabra)
                hablar(palabra)
                palabra = ""
            elif oracion.strip():
                print("Diciendo oracion completa:", oracion)
                hablar(oracion.strip())
        elif key == ord("c") or key == ord("C"):  # Speak full sentence
            if oracion.strip():
                print("Diciendo oracion completa:", oracion)
                hablar(oracion.strip())
            elif palabra:
                hablar(palabra)
        elif key == ord("r") or key == ord("R"):  # Reset
            oracion = ""
            palabra = ""
            print("Oracion limpiada")

    cam.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
