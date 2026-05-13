import contextlib
import logging
import os
import warnings


def configurar_salida_limpia():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("ABSL_LOGGING_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("absl").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*deprecated.*")
    warnings.filterwarnings("ignore", message=".*SymbolDatabase.GetPrototype.*")


@contextlib.contextmanager
def silenciar_stderr():
    fd_stderr = 2
    copia = None
    try:
        copia = os.dup(fd_stderr)
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), fd_stderr)
            yield
    finally:
        if copia is not None:
            os.dup2(copia, fd_stderr)
            os.close(copia)
