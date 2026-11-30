from pathlib import Path
from unittest.mock import Mock

import pytest

from src import config
from src.sandbox import run_code


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    client = Mock()
    container = client.containers.run.return_value
    container.wait.return_value = {"StatusCode": 0}
    container.logs.return_value = b""
    monkeypatch.setattr("docker.from_env", lambda: client)
    monkeypatch.setattr(config, "WORKDIR", tmp_path / "runs")
    return client, container

@pytest.mark.parametrize("name", ["script.py", "out", "quote's.csv"])
def test_filename_cannot_overwrite_wrapper_or_break_python(tmp_path, fake_docker, name):
    client, container = fake_docker
    data = tmp_path / name
    data.write_text("original dataset")
    seen = {}

    def wait(**kwargs):
        # Los ficheros montados solo existen mientras corre el contenedor.
        volumes = client.containers.run.call_args.kwargs["volumes"]
        script = next(Path(p) for p, spec in volumes.items() if spec["bind"] == "/work/script.py")
        dataset = next(Path(p) for p, spec in volumes.items() if spec["bind"].startswith("/data/"))
        seen["dataset"] = dataset.read_text()
        compile(script.read_text(), str(script), "exec")
        return {"StatusCode": 0}

    container.wait.side_effect = wait
    result = run_code("pass", data)
    assert result.ok
    assert seen["dataset"] == "original dataset"
    container.remove.assert_called_once_with(force=True)
    client.close.assert_called_once()

def test_logs_failure_still_removes_container(tmp_path, fake_docker):
    client, container = fake_docker
    container.logs.side_effect = RuntimeError("log failed")
    data = tmp_path / "data.csv"
    data.write_text("x")
    assert not run_code("pass", data).ok
    container.remove.assert_called_once_with(force=True)
    client.close.assert_called_once()

def test_symlinks_are_not_exposed_as_figures(tmp_path, fake_docker):
    client, container = fake_docker
    outside = tmp_path / "private.txt"
    outside.write_text("not an output")
    def wait(**kwargs):
        volumes = client.containers.run.call_args.kwargs["volumes"]
        out = next(Path(p) for p, spec in volumes.items() if spec["bind"] == "/out")
        (out / "unsafe.png").symlink_to(outside)
        return {"StatusCode": 0}
    container.wait.side_effect = wait
    data = tmp_path / "data.csv"
    data.write_text("x")
    assert run_code("pass", data).figures == []

def test_sandbox_limits_and_host_path_translation(tmp_path, fake_docker, monkeypatch):
    client, _container = fake_docker
    monkeypatch.setattr(config, "SANDBOX_HOST_WORKDIR", "/srv/project/runs")
    data = tmp_path / "data.csv"
    data.write_text("x")
    assert run_code("pass", data).ok
    kwargs = client.containers.run.call_args.kwargs
    assert kwargs["pids_limit"] == config.SANDBOX_PIDS
    assert kwargs["network_disabled"] is True
    assert kwargs["read_only"] is True
    assert "/tmp" in kwargs["tmpfs"]
    assert kwargs["log_config"]["config"]["max-size"]
    assert kwargs["log_config"]["config"]["max-file"] == "2"
    for host_path in kwargs["volumes"]:
        assert host_path.startswith("/srv/project/runs/")


@pytest.mark.parametrize("name", ["a:b.csv", "x.csv:rw", "datos raros.CSV"])
def test_bind_mounts_use_a_fixed_dataset_name(tmp_path, fake_docker, name):
    client, _container = fake_docker
    data = tmp_path / name
    data.write_text("x")
    assert run_code("pass", data).ok
    volumes = client.containers.run.call_args.kwargs["volumes"]
    for host, spec in volumes.items():
        assert ":" not in host and ":" not in spec["bind"]
    binds = {spec["bind"] for spec in volumes.values()}
    assert any(b in {"/data/dataset.csv", "/data/dataset.CSV", "/data/dataset"} for b in binds)


def test_run_inputs_are_removed_but_figures_kept(tmp_path, fake_docker):
    client, container = fake_docker

    def wait(**kwargs):
        volumes = client.containers.run.call_args.kwargs["volumes"]
        out = next(Path(p) for p, spec in volumes.items() if spec["bind"] == "/out")
        (out / "fig_0.png").write_bytes(b"png")
        return {"StatusCode": 0}

    container.wait.side_effect = wait
    data = tmp_path / "data.csv"
    data.write_text("x" * 1000)
    result = run_code("pass", data)
    assert result.ok and len(result.figures) == 1
    run_dir = Path(result.figures[0]).parent.parent
    assert sorted(p.name for p in run_dir.iterdir()) == ["out"]
    assert data.exists(), "el dataset original no se toca"


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("print(1)", "print(1)"),
        ("```python\nprint(1)\n```", "print(1)"),
        ("```py\nprint(1)\n```", "print(1)"),
        ("```Python\nprint(1)\n```", "print(1)"),
        ("```python3\nprint(1)\n```", "print(1)"),
        ("```\nprint(1)\n```", "print(1)"),
        ("Aquí tienes:\n```python\nprint(1)\n```\nEspero que sirva.", "print(1)"),
        ("python es ideal para esto:\n```python\nprint(1)\n```", "print(1)"),
        ("```bash\npip install x\n```\n```python\nprint(1)\n```", "print(1)"),
        ("```python\nprint(1)\nprint(2)", "print(1)\nprint(2)"),  # respuesta cortada
        ("```print(1)```", "print(1)"),  # valla y código en la misma línea
        ("```python print(1)```", "print(1)"),
        # Las vallas se emparejan en orden: la de cierre no abre un bloque nuevo, así
        # que la prosa que viene detrás no es código.
        ("```print(1)```\nEste código muestra el resultado.", "print(1)"),
        ("```python print(1)```\nEste código muestra el resultado.", "print(1)"),
        ("Usa esto: ```print(1)``` y listo.", "print(1)"),
        ("```python\nprint(1)\n```\nEste código muestra el resultado.", "print(1)"),
        ("```python\nprint(1)\n```\n```python\nprint(2)\n```", "print(1)"),  # dos bloques
        (
            "```python\nprint(1)\n```\nY para guardarlo:\n```python\nprint(2)\n```\nFin.",
            "print(1)",
        ),
        # Un bloque sin etiqueta (datos, salida) no gana al que dice ser Python.
        ("```\ncol1,col2\n```\nEl código:\n```python\nprint(1)\n```", "print(1)"),
        ("Antes ```ruido``` y después:\n```python\nprint(1)\n```", "print(1)"),
        ("Explicación.\n```python\nprint(1)", "print(1)"),  # valla sin cerrar
        # Un ``` suelto que no abre línea (o sin salto detrás) no es una valla cortada:
        # código sin vallas con un ``` dentro de una cadena sale tal cual, como en main.
        ('a = """```"""', 'a = """```"""'),
        ('print("```")\nprint(2)', 'print("```")\nprint(2)'),
        ("```python\nprint(1)\n```\nOjo con ``` en el texto.", "print(1)"),
        ("```print(1)", "```print(1)"),
        # Cortada, con la valla abierta a media línea: la etiqueta de Python la delata.
        ("Aquí tienes: ```python\nprint(1)", "print(1)"),
        ("Aquí tienes: ```python print(1)", "print(1)"),
        # El código empieza en la línea de la valla y sigue debajo: esa línea no es
        # la etiqueta (en main se conservaba; con la regex se perdía).
        ("```python print(1)\n```", "print(1)"),
        ("```python x = 1\nprint(x)\n```", "x = 1\nprint(x)"),
        ("```x = 1\nprint(x)\n```", "x = 1\nprint(x)"),
        ("```python x = 1\nprint(x)\n```\nSalida:\n```\n1\n```", "x = 1\nprint(x)"),
        # Tras la etiqueta de Python todo es código, también una asignación sin
        # espacios: tomarla por un atributo clave=valor de la valla la descartaba y
        # la línea siguiente daba NameError en el sandbox.
        (
            '```python df=pd.read_csv("/data/data.csv")\nprint(df.describe())\n```',
            'df=pd.read_csv("/data/data.csv")\nprint(df.describe())',
        ),
        ("```python n=10\nprint(n)\n```", "n=10\nprint(n)"),
        ("```n=10\nprint(n)\n```", "n=10\nprint(n)"),
        ("```python x+=1\nprint(x)\n```", "x+=1\nprint(x)"),
        ("```x:int=1\nprint(x)\n```", "x:int=1\nprint(x)"),
        ("```python df.head()\n```", "df.head()"),
        ("```df.head()\nprint(1)\n```", "df.head()\nprint(1)"),
        ("```import x\nprint(x)\n```", "import x\nprint(x)"),
        ("```python\timport x\nprint(x)\n```", "import x\nprint(x)"),
        # Una palabra sola en la línea de la valla sí es la etiqueta, sea cual sea.
        ("```{python}\nprint(1)\n```", "print(1)"),
        ("```bash\npip install x\n```\n```\nprint(1)\n```", "print(1)"),
        ("````python\nprint(1)\n````", "print(1)"),  # valla de cuatro acentos
        # Un bloque vacío no es el código: la respuesta va tal cual, falla en el
        # sandbox y el agente la repara (vacío se "ejecutaba" bien y sin salida).
        ("```python\n```", "```python\n```"),
        ("```\n```\nAhora sí:\n```\nprint(1)\n```", "print(1)"),
    ],
)
def test_extract_code_strips_any_python_fence(raw, code):
    """Con ```py o ```Python la etiqueta quedaba como primera línea del código."""
    from src.graph import _extract_code

    assert _extract_code(raw) == code


def test_generate_code_node_sends_the_code_not_the_explanation(monkeypatch):
    """Con ```print(1)``` y una explicación detrás, al sandbox llegaba la explicación."""
    from src import graph

    class FakeLLM:
        def generate(self, prompt):
            return "```print(1)```\nEste código muestra el resultado."

    monkeypatch.setattr(graph, "get_llm", lambda: FakeLLM())
    state = {"question": "¿cuánto es?", "plan": "", "schema_preview": "a,b"}
    assert graph.node_generate_code(state) == {"code": "print(1)"}
