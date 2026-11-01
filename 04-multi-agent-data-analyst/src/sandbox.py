"""Ejecución de código en un SANDBOX Docker aislado.

Por qué importa: dejar que un LLM genere y ejecute código arbitrario es la parte
más peligrosa de un agente analista. Aislamos con Docker:
  - SIN red (network_disabled=True): el código no puede exfiltrar datos ni llamar fuera.
  - Límites de CPU, memoria y procesos: evita que un bucle infinito tumbe la máquina.
  - Datos montados READ-ONLY: el código no puede corromper el dataset original.
  - Usuario sin privilegios y timeout duro.
  - Captura de stdout/stderr y de figuras generadas (PNG).

Esto es lo que distingue a un agente de juguete de uno desplegable.
"""
from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

from src import config


class ExecutionResult:
    def __init__(self, ok: bool, stdout: str, stderr: str, figures: list[str]):
        self.ok = ok
        self.stdout = stdout
        self.stderr = stderr
        self.figures = figures  # rutas a PNGs generados

    def summary(self) -> str:
        head = "OK" if self.ok else "ERROR"
        return f"[{head}]\nSTDOUT:\n{self.stdout[-4000:]}\nSTDERR:\n{self.stderr[-2000:]}"


def run_code(code: str, data_path: Path) -> ExecutionResult:
    """Ejecuta `code` en un contenedor efímero con `data_path` montado en /data (RO)."""
    import docker

    run_id = uuid.uuid4().hex[:8]
    host_dir = config.WORKDIR / run_id
    host_dir.mkdir(parents=True, exist_ok=True)

    # Copiamos el dataset a la carpeta del run (se monta read-only) con un nombre
    # fijo: el nombre original lo elige quien sube el fichero y acababa en la
    # especificación del bind mount ("host:destino:modo"), donde un ":" la rompe.
    suffix = data_path.suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,10}", data_path.suffix) else ""
    sandbox_name = f"dataset{suffix}"
    input_dir = host_dir / "input"
    input_dir.mkdir()
    data_dst = input_dir / sandbox_name
    shutil.copy(data_path, data_dst)

    # Envolvemos el código del agente: matplotlib sin display, guarda figuras en /out.
    wrapper = (
        "import matplotlib\nmatplotlib.use('Agg')\n"
        "import os, glob\n"
        "import matplotlib.pyplot as plt\n"
        "DATA=" + repr("/data/" + sandbox_name) + "\n"
        "OUT='/out'\n"
        "try:\n"
        + "\n".join("    " + line for line in code.splitlines())
        + "\n"
        "    for i, num in enumerate(plt.get_fignums()):\n"
        "        plt.figure(num).savefig(f'{OUT}/fig_{i}.png', bbox_inches='tight')\n"
        "except Exception as e:\n"
        "    import traceback; traceback.print_exc()\n"
        "    raise SystemExit(1)\n"
    )
    (host_dir / "script.py").write_text(wrapper, encoding="utf-8")
    out_dir = host_dir / "out"
    out_dir.mkdir(exist_ok=True)
    # El sandbox corre como uid 1000; si la app corre con otro uid (p. ej. root
    # dentro de docker-compose) no podría escribir las figuras.
    out_dir.chmod(0o777)

    def daemon_path(path: Path) -> str:
        """Ruta que el daemon Docker debe montar (ver SANDBOX_HOST_WORKDIR)."""
        if not config.SANDBOX_HOST_WORKDIR:
            return str(path)
        return str(Path(config.SANDBOX_HOST_WORKDIR) / path.relative_to(config.WORKDIR))

    client = None
    container = None
    try:
        client = docker.from_env()
        container = client.containers.run(
            image=config.SANDBOX_IMAGE,
            command=["python", "/work/script.py"],
            volumes={
                daemon_path(host_dir / "script.py"): {"bind": "/work/script.py", "mode": "ro"},
                daemon_path(data_dst): {"bind": f"/data/{sandbox_name}", "mode": "ro"},
                daemon_path(out_dir): {"bind": "/out", "mode": "rw"},
            },
            working_dir="/work",
            # Raíz de solo lectura: el código generado solo puede escribir en /out
            # (las figuras) y en un /tmp en memoria con tope. matplotlib necesita
            # un directorio de configuración escribible: se le da /tmp.
            read_only=True,
            tmpfs={"/tmp": "rw,noexec,nosuid,size=64m"},
            environment={"MPLCONFIGDIR": "/tmp", "HOME": "/tmp"},
            # Lo que el código imprime lo guarda el daemon y luego se lee entero en
            # memoria con container.logs(): un `while True: print(...)` hasta el
            # timeout eran cientos de MB en disco del host y en la RAM de la app.
            # Tope de 2 ficheros de 1 MB: con max-file=1 Docker no rota, trunca el
            # fichero al llegar al tamaño y podía quedar casi vacío justo al final;
            # con 2, container.logs() lee también el rotado y conserva siempre el
            # último MB largo, que es lo único que summary() enseña.
            log_config={"type": "json-file", "config": {"max-size": "1m", "max-file": "2"}},
            cap_drop=["ALL"],
            security_opt=["no-new-privileges:true"],
            network_disabled=True,                 # SIN red
            mem_limit=config.SANDBOX_MEM,           # límite de memoria
            nano_cpus=int(float(config.SANDBOX_CPUS) * 1e9),
            pids_limit=config.SANDBOX_PIDS,         # evita fork bombs
            user="1000:1000",                       # sin privilegios
            detach=True,
        )
        try:
            res = container.wait(timeout=config.SANDBOX_TIMEOUT)
            exit_code = res.get("StatusCode", 1)
        except Exception:  # noqa: BLE001  # cualquier fallo esperando (normalmente el timeout) mata el contenedor
            container.kill()
            exit_code = 124  # timeout
        logs = container.logs(stdout=True, stderr=False).decode("utf-8", "ignore")
        errs = container.logs(stdout=False, stderr=True).decode("utf-8", "ignore")
    except Exception as e:  # noqa: BLE001  # cualquier fallo de Docker (p. ej. imagen no construida) es una ejecución fallida
        return ExecutionResult(False, "", f"Fallo al ejecutar el sandbox: {e}", [])
    finally:
        try:
            if container is not None:
                try:
                    container.remove(force=True)
                finally:
                    if client is not None:
                        client.close()
            elif client is not None:
                client.close()
        finally:
            # Cada intento copiaba el dataset entero en runs/<id>/input y nunca se
            # borraba: el disco crecía con cada análisis. Solo se conserva out/
            # (las figuras que la UI muestra después).
            shutil.rmtree(input_dir, ignore_errors=True)
            (host_dir / "script.py").unlink(missing_ok=True)

    figures = [str(p) for p in sorted(out_dir.glob("*.png")) if p.is_file() and not p.is_symlink()]
    return ExecutionResult(exit_code == 0, logs, errs, figures)
