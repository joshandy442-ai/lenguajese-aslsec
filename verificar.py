from bootstrap_env import usar_venv_del_proyecto
from runtime_utils import configurar_salida_limpia

usar_venv_del_proyecto()
configurar_salida_limpia()

import cv2


def main():
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cam.isOpened():
        print("No abre camara")
        raise SystemExit(1)

    while True:
        ret, frame = cam.read()
        if not ret:
            print("No captura imagen")
            break

        cv2.imshow("Camara", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
