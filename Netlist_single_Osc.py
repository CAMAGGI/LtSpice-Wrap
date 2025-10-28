# -*- coding: utf-8 -*-
from pathlib import Path
from subprocess import run as shrun, CalledProcessError
import os
import numpy as np

# Usa tu helper existente
from aux_Py2LTSpice import read_ltspice_raw

# ─────────────────────────────────────────────────────────────────────────────
# Genera netlist ASCII con UniversalOpAmp1 (subckt "level1")
# ─────────────────────────────────────────────────────────────────────────────
def generate_sim_roessler(
    spice_files_path: Path,
    std_dio_lib_path: str,
    uoa1_lib_path: str,
    t_stop: float = 1.0,
    t_start_save: float = 0.01,
    t_max: float = 1e-5,
    ic_x: float = 0.1,
    ic_y: float = 0.1,
    ic_z: float = 0.1,
    R4_value: str = "33k"
) -> Path:
    spice_files_path = Path(spice_files_path)
    spice_files_path.mkdir(parents=True, exist_ok=True)
    sim_path = spice_files_path / "sim.sp"

    net = []
    net.append("* Roessler-like circuit (ASCII only)")
    net.append("V1 V+ 0 9")
    net.append("V2 0 V- 9")
    net.append("R1 N001 y 200k")
    net.append("R2 N001 z 100k")
    net.append("R3 x N001 2000k")
    net.append(f"R4 N003 P001 {R4_value}")
    net.append("R5 N003 x 10k")
    net.append("R6 N004 N003 10k")
    net.append("R7 N002 N004 100k")
    net.append("R8 x N008 10k")
    net.append("R9 N008 0 68k")
    net.append("R10 N007 N006 150k")
    net.append("R11 N005 N007 100k")
    net.append("R12 z N005 100k")
    net.append("C1 x N001 0.001u")
    net.append("C2 y N002 0.001u")
    net.append("C3 z N005 0.001u")
    net.append("D1 N008 N006 D")

    # OJO: estos XU* llaman al subcircuito "level1" (UniversalOpAmp1.lib)
    net.append("XU5 0 N001 V+ V- x level1 Avol=1Meg GBW=10Meg Vos=0 En=0 Enk=0 In=0 Ink=0 Rin=500Meg")
    net.append("XU1 0 N003 V+ V- N004 level1 Avol=1Meg GBW=10Meg Vos=0 En=0 Enk=0 In=0 Ink=0 Rin=500Meg")
    net.append("XU2 0 N002 V+ V- y level1 Avol=1Meg GBW=10Meg Vos=0 En=0 Enk=0 In=0 Ink=0 Rin=500Meg")
    net.append("XU3 0 N006 V+ V- N007 level1 Avol=1Meg GBW=10Meg Vos=0 En=0 Enk=0 In=0 Ink=0 Rin=500Meg")
    net.append("XU4 0 N005 V+ V- z level1 Avol=1Meg GBW=10Meg Vos=0 En=0 Enk=0 In=0 Ink=0 Rin=500Meg")

    net.append("R13 y N002 5000k")
    net.append("R14 y P001 10k")
    net.append(".model D D")

    # Incluye librerías por ruta absoluta
    if std_dio_lib_path:
        net.append(f'.include "{std_dio_lib_path}"')
    if uoa1_lib_path:
        net.append(f'.include "{uoa1_lib_path}"')

    net.append(f".tran 0 {t_stop}s {t_start_save}s {t_max}s")
    net.append(f".ic V(x)={ic_x} V(y)={ic_y} V(z)={ic_z}")
    net.append("* Ref: Heagy, Carroll, Pecora (1994)")
    net.append("* Chaos hint: R4 ~ 33k -> 48k")
    net.append("* Suggested: TL082CD, 1N4148, R4 ~ 50k pot")
    net.append(".backanno")
    net.append(".end")

    with open(sim_path, "w", newline="\n", encoding="ascii") as f:
        f.write("\n".join(net) + "\n")

    print(f"Netlist generado en: {sim_path}")
    return sim_path

# ─────────────────────────────────────────────────────────────────────────────
# Ejecuta LTspice en la carpeta de trabajo y lee sim.raw
# ─────────────────────────────────────────────────────────────────────────────
def run_spice(spice_exe_path: str, spice_files_path: Path):
    spice_files_path = Path(spice_files_path)
    sim_path = spice_files_path / "sim.sp"
    sim_raw_path = spice_files_path / "sim.raw"

    if not sim_path.exists():
        raise FileNotFoundError(f"No existe el archivo: {sim_path}")
    if not os.path.isfile(spice_exe_path):
        raise FileNotFoundError(f"No se encontró LTspice en: {spice_exe_path}")

    print("Ejecutando LTspice...")
    try:
        # Ejecuta DENTRO de la carpeta de trabajo; así el .raw aparece ahí.
        shrun([spice_exe_path, "-b", "-Run", "sim.sp"],
              cwd=str(spice_files_path),
              check=True)
    except CalledProcessError as e:
        raise RuntimeError(f"LTspice devolvió código {e.returncode}. "
                           f"Revisa el .log en {spice_files_path} y verifica librerías/paths.") from e
    print("Simulación finalizada.")

    data = read_ltspice_raw(str(sim_raw_path))

    # Limpieza opcional
    try:
        os.remove(str(sim_raw_path))
        print("Archivo RAW eliminado (limpieza).")
    except Exception:
        pass

    return data

# ─────────────────────────────────────────────────────────────────────────────
# Extrae time, V(x), V(y), V(z)
# ─────────────────────────────────────────────────────────────────────────────
def analyze_result(data):
    dat = {}
    for idx, (name, _) in enumerate(data["variables"]):
        if name == "time":
            dat["time"] = np.array(data["values"][:, idx])
        elif name == "V(x)":
            dat["x"] = np.array(data["values"][:, idx])
        elif name == "V(y)":
            dat["y"] = np.array(data["values"][:, idx])
        elif name == "V(z)":
            dat["z"] = np.array(data["values"][:, idx])
    return dat

