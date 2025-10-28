# -*- coding: utf-8 -*-
from pathlib import Path
from subprocess import run as shrun, CalledProcessError
from typing import List, Tuple, Sequence, Optional, Union, Dict, Any
import os
import re
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Lector RAW (usa tu helper). Si tu módulo se llama distinto, ajusta el import.
# ─────────────────────────────────────────────────────────────────────────────
from aux_Py2LTSpice import read_ltspice_raw


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades generales
# ─────────────────────────────────────────────────────────────────────────────
def _to_ascii(s: str) -> str:
    return s.encode("ascii", "ignore").decode("ascii")

def _ensure_output_dir(path_like: Union[str, Path]) -> Path:
    """
    Si me pasan por error un archivo (p. ej., LTspice.exe) como carpeta de salida,
    uso su carpeta padre. Si es carpeta, la creo si no existe.
    """
    p = Path(path_like)
    # Caso .exe o cualquier archivo existente -> usar su carpeta padre
    if p.exists() and p.is_file():
        p = p.parent
    # Caso extensión .exe aunque no exista -> asumir que es archivo y usar parent
    if p.suffix.lower() == ".exe":
        p = p.parent
    p.mkdir(parents=True, exist_ok=True)
    return p

def _validate_connections(connections: List[List[Tuple[int, int, int]]]) -> int:
    if not isinstance(connections, list) or not connections:
        raise ValueError("connections debe ser una lista N×N de tuplas (bx,by,bz).")
    N = len(connections)
    for i, row in enumerate(connections, start=1):
        if not isinstance(row, list) or len(row) != N:
            raise ValueError(f"Fila {i}: se esperaba longitud {N}.")
        for j, t in enumerate(row, start=1):
            if (not isinstance(t, (tuple, list))) or len(t) != 3:
                raise ValueError(f"Entrada [{i},{j}] inválida: se requiere tupla/lista de 3 bits.")
            if any(v not in (0, 1) for v in t):
                raise ValueError(f"Entrada [{i},{j}] contiene valores no binarios: {t}.")
    return N

def _ensure_len(lst: Optional[Sequence], N: int, default):
    """Si lst es None, devuelve [default]*N. Si tiene 1 elemento, replica. Si len!=N, error."""
    if lst is None:
        return [default] * N
    if isinstance(lst, (list, tuple)):
        if len(lst) == 1:
            return list(lst) * N
        if len(lst) != N:
            raise ValueError(f"Longitud esperada {N}, recibido {len(lst)}.")
        return list(lst)
    return [lst] * N

def _osc_node(base: str, i: int) -> str:
    return f"{base}_o{i}"

def _cpl_node(base: str, k: int, i: int) -> str:
    return f"{base}_c{k}_o{i}"


# ─────────────────────────────────────────────────────────────────────────────
# Generación del netlist multi-Rössler con acoples programables
# ─────────────────────────────────────────────────────────────────────────────
def generate_sim_roessler(
    spice_files_path: Path,
    std_dio_lib_path: str,             # p.ej.: r"C:\Users\...\standard.dio"
    uoa1_lib_path: str,                # p.ej.: "ADI.lib" (en ruta LTspice) o ruta absoluta
    connections: List[List[Tuple[int, int, int]]],  # N×N tuplas (bx,by,bz)
    t_stop: float = 1.0,
    t_start_save: float = 0.05,        # <--- CAMBIO CLAVE: ahora por defecto 50 ms
    t_max: float = 1e-5,
    ic_x: Optional[Sequence[float]] = None,    # listas de largo N
    ic_y: Optional[Sequence[float]] = None,
    ic_z: Optional[Sequence[float]] = None,
    R4_value: Optional[Sequence[str]] = None,  # listas de largo N (ej. ["43k", ...])
    R_coupling_value: str = "50000k",          # sumador→integrador y
    R_coupler: str = "5000k"                      # valor base en couplers (R1..R5)
) -> Path:
    """
    Fila i, columna j, tupla (bx,by,bz) => para cada bit=1 se crea un coupler
    que toma x/y/z del oscilador j y lo inyecta al sumador del oscilador i.

    t_start_save > 0 en .tran evita que LTspice guarde el arranque más violento
    en el .raw, reduciendo picos absurdos en las primeras muestras.
    """
    N = _validate_connections(connections)
    ic_x = _ensure_len(ic_x, N, 0.1)
    ic_y = _ensure_len(ic_y, N, 0.1)
    ic_z = _ensure_len(ic_z, N, 0.1)
    R4_value = _ensure_len(R4_value, N, "43k")

    spice_files_path = _ensure_output_dir(spice_files_path)
    sim_path = spice_files_path / "sim.sp"

    net: List[str] = []
    net.append("* Multi-Roessler with programmable couplers (UTF-8)")
    net.append("V1 V+ 0 9")
    net.append("V2 0 V- 9")

    # --- Osciladores base (1..N) ---
    for i in range(1, N + 1):
        # Nodos locales
        n001 = _osc_node("n001", i)
        n002 = _osc_node("n002", i)
        n003 = _osc_node("n003", i)   # inversora del sumador
        n004 = _osc_node("n004", i)   # salida del sumador
        n006 = _osc_node("n006", i)
        n007 = _osc_node("n007", i)
        n010 = _osc_node("n010", i)
        n013 = _osc_node("n013", i)
        n014 = _osc_node("n014", i)
        n016 = _osc_node("n016", i)

        x = f"x_osc{i}"
        y = f"y_osc{i}"
        z = f"z_osc{i}"

        # Rössler base 1:1 (parámetros por oscilador)
        net.append(f"R1_osc{i} {n001} {y} 200k")
        net.append(f"R2_osc{i} {n001} {z} 100k")
        net.append(f"R3_osc{i} {x} {n001} 2000k")
        net.append(f"R5-osc{i} {n006} {x} 10k")
        net.append(f"R6_osc{i} {n007} {n006} 10k")
        net.append(f"R7_osc{i} {n002} {n007} 100k")
        net.append(f"R8_osc{i} {x} {n016} 10k")
        net.append(f"R9_osc{i} {n016} 0 68k")
        net.append(f"R10_osc{i} {n014} {n013} 150k")
        net.append(f"R11_osc{i} {n010} {n014} 100k")
        net.append(f"R12_osc{i} {z} {n010} 100k")
        net.append(f"C1_osc{i} {x} {n001} 0.001µ")
        net.append(f"C2_osc{i} {y} {n002} 0.001µ")
        net.append(f"C3_osc{i} {z} {n010} 0.001µ")
        net.append(f"D1_osc{i} {n016} {n013} 1N4148")
        net.append(f"R13_osc{i} {y} {n002} 5000k")
        net.append(f"R4_osc{i} {y} {n006} {R4_value[i-1]}")

        # Sumador del oscilador i (inversor)
        net.append(f"R1_sum_osc{i} {n004} {n003} {R_coupler}")
        net.append(f"X§U_sum_osc{i} 0 {n003} V+ V- {n004} ADTL082")

        # Inyección de la salida del sumador al integrador y (como tu netlist original)
        net.append(f"R_coupling_osc{i} {n002} {n004} {R_coupling_value}")

        # Opamps principales
        net.append(f"X§Ux_osc{i} 0 {n001} V+ V- {x} ADTL082")
        net.append(f"X§Uy_osc{i} 0 {n002} V+ V- {y} ADTL082")
        net.append(f"X§Uz_osc{i} 0 {n010} V+ V- {z} ADTL082")
        net.append(f"X§U4_osc{i} 0 {n013} V+ V- {n014} ADTL082")
        net.append(f"X§U8_osc{i} 0 {n006} V+ V- {n007} ADTL082")

    # --- Couplers según 'connections' ---
    for i in range(1, N + 1):
        n003 = _osc_node("n003", i)
        y_i  = f"y_osc{i}"
        k = 0  # índice de coupler por oscilador i

        for j in range(1, N + 1):
            bx, by, bz = connections[i-1][j-1]
            for bit_idx, bit in enumerate((bx, by, bz)):
                if bit == 0:
                    continue
                k += 1
                src = ("x_osc{}", "y_osc{}", "z_osc{}")[bit_idx].format(j)
                n005 = _cpl_node("n005", k, i)  # entrada − del coupler (referencia a y_i)
                n008 = _cpl_node("n008", k, i)  # salida coupler
                n009 = _cpl_node("n009", k, i)  # entrada + del coupler

                # Red del coupler k del receptor i
                net.append(f"R1_coupler{k}_osc{i} {n005} {y_i} {R_coupler}")
                net.append(f"R2_coupler{k}_osc{i} {n003} {n008} {R_coupler}")
                net.append(f"R3_coupler{k}_osc{i} {n008} {n009} {R_coupler}")
                net.append(f"R4_coupler{k}_osc{i} {n009} {src} {R_coupler}")  # señal fuente (x/y/z)_oscj
                net.append(f"R5_coupler{k}_osc{i} {n009} 0 {R_coupler}")
                net.append(f"X§U_coupler{k}_osc{i} {n009} {n005} V+ V- {n008} ADTL082")

    # Modelos / librerías
    net.append(".model D D")
    if std_dio_lib_path:
        net.append(f".lib {std_dio_lib_path}")
    if uoa1_lib_path:
        net.append(f".lib {uoa1_lib_path}")

    # Transitorio
    # IMPORTANTE: usamos t_start_save > 0 (por defecto 0.05 s)
    # .tran 0 TSTOP TSTART_SAVE TMAX
    net.append(f".tran 0 {t_stop:.6g}s {t_start_save:.6g}s {t_max:.6g}s ")

    # Condiciones iniciales
    ic_terms = []
    for i in range(1, N + 1):
        ic_terms.append(f"V(x_osc{i})={ic_x[i-1]}")
        ic_terms.append(f"V(y_osc{i})={ic_y[i-1]}")
        ic_terms.append(f"V(z_osc{i})={ic_z[i-1]}")
    net.append(".ic " + " ".join(ic_terms))

    net.append("* Rössler-like network with programmable couplings (Heagy-Carroll-Pecora inspired)")
    net.append(".backanno")
    net.append(".end")

    with open(sim_path, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(net) + "\n")

    print(f"Netlist generado en: {sim_path}")
    return sim_path


# ─────────────────────────────────────────────────────────────────────────────
# Ejecución de LTspice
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
        shrun([spice_exe_path, "-b", "-Run", "sim.sp"], cwd=str(spice_files_path), check=True)
    except CalledProcessError as e:
        raise RuntimeError(
            f"LTspice devolvió código {e.returncode}. "
            f"Revisa el .log en {spice_files_path} y verifica librerías/paths."
        ) from e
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
# Análisis multi-oscilador
# ─────────────────────────────────────────────────────────────────────────────
def analyze_result_multi(data) -> Dict[str, Any]:
    """
    Devuelve:
      {
        "time": array(...),
        "x": {"x_osc1": array, "x_osc2": array, ...},
        "y": {...},
        "z": {...},
        "raw_vars": [("time", ...), ("V(x_osc1)", ...), ...]
      }
    """
    out: Dict[str, Any] = {"x": {}, "y": {}, "z": {}, "raw_vars": data.get("variables", [])}
    time_idx = None
    # Mapear índices
    for idx, (name, _) in enumerate(data["variables"]):
        if name == "time":
            time_idx = idx
            continue
        m = re.match(r"V\((x|y|z)_osc(\d+)\)", name)
        if m:
            ch = m.group(1)   # x, y o z
            node = m.group(0)[2:-1]  # "x_oscN"
            if ch not in out:
                out[ch] = {}
            out[ch][node] = np.array(data["values"][:, idx])

    if time_idx is None:
        raise ValueError("No se encontró la variable de tiempo en el RAW.")
    out["time"] = np.array(data["values"][:, time_idx])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# EJEMPLO DE USO (AJUSTA RUTAS)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Define conexiones (N=5 de ejemplo):
    # Fila i = receptor; Columna j = fuente; (bx,by,bz) bits de x,y,z.
    connections = [
        [(0,0,0), (0,1,0), (0,1,0)],
        [(0,1,0), (0,0,0), (0,1,0)],
        [(0,1,0), (0,1,0), (0,0,0)]
    ]
    N = len(connections)

    # Rutas (AJUSTA A TU PC):
    spice_exe = r"C:\Users\crist\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
    work_dir  = r"C:\Users\crist\Desktop\Osciladores con jaime\spice"  # carpeta de trabajo
    std_dio   = r"C:\Users\crist\AppData\Local\LTspice\lib\cmp\standard.dio"
    uoa_lib   = "ADI.lib"  # si ADI.lib está en ruta conocida por LTspice; si no, dale ruta absoluta

    # Genera netlist
    generate_sim_roessler(
        spice_files_path=work_dir,         # IMPORTANTE: CARPETA, NO el .exe
        std_dio_lib_path=std_dio,
        uoa1_lib_path=uoa_lib,
        connections=connections,
        t_stop=1.0,
        t_start_save=0.05,    # <--- AHORA LLAMAMOS CON 0.05s EN EL EJEMPLO TAMBIÉN
        t_max=1e-5,
        ic_x=[0.1]*N,
        ic_y=[0.1]*N,
        ic_z=[0.1]*N,
        R4_value=["43k"]*N,
        R_coupling_value="500k",    # más útil que 50Meg para ver efecto
        R_coupler="1k"
    )

    # Corre LTspice
    raw = run_spice(spice_exe_path=spice_exe, spice_files_path=work_dir)

    # Analiza
    res = analyze_result_multi(raw)
    print("Variables disponibles:", list(res["x"].keys())[:3], "...")
    print("Muestras:", res["time"].shape[0])
    # Ejemplo de acceso:
    # t = res["time"]
    # x1 = res["x"]["x_osc1"]
    # y2 = res["y"]["y_osc2"]
