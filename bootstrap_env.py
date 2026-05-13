import os
import sys


def usar_venv_del_proyecto():
    raiz = os.path.dirname(os.path.abspath(__file__))
    python_venv = os.path.join(raiz, ".venv", "Scripts", "python.exe")

    if not os.path.exists(python_venv):
        return

    actual = os.path.abspath(sys.executable).lower()
    esperado = os.path.abspath(python_venv).lower()
    if actual == esperado:
        return

    print(f"Redirigiendo al entorno del proyecto: {python_venv}")
    os.execv(python_venv, [python_venv] + sys.argv)
