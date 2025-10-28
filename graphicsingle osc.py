# -*- coding: utf-8 -*-
import os
import re
from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (necesario para proyección 3D)

# Debe exponer: generate_sim_roessler, run_spice, analyze_result (single osc)
from Netlist_single_Osc import generate_sim_roessler, run_spice, analyze_result


# ─────────────────────────────────────────────────────────────────────────────
# Helpers: parseo de nombres de señal y extracción de series (single osc)
# ─────────────────────────────────────────────────────────────────────────────
def _parse_signal_name_single(sig: str) -> str:
    """
    Devuelve la clave ('x' | 'y' | 'z') dentro de 'out' (analyze_result).
    Acepta:
      - 'x', 'y', 'z'
      - 'V(x)', 'V(y)', 'V(z)'
      - 'x_osc1', 'y_osc1', 'z_osc1'
      - 'osc1_x', 'osc1_y', 'osc1_z'
    """
    s = sig.strip().lower()

    # V(x)
    m = re.match(r"v\(([xyz])\)", s)
    if m:
        return m.group(1)

    # 'x', 'y', 'z'
    if s in ("x", "y", "z"):
        return s

    # 'x_osc1'
    m = re.match(r"([xyz])_osc\d+$", s)
    if m:
        return m.group(1)

    # 'osc1_x'
    m = re.match(r"osc\d+_([xyz])$", s)
    if m:
        return m.group(1)

    raise ValueError(
        f"Nombre de señal no reconocido: '{sig}'. "
        f"Usa 'x','y','z' o 'V(x)' o 'x_osc1'/'osc1_x'."
    )


def _get_series_single(out: dict, sig: str):
    """
    Devuelve (t, y, label, canal) a partir del dict 'out' de analyze_result (single osc).
    """
    if "time" not in out:
        raise ValueError("El dict 'out' no contiene 'time'.")
    ch = _parse_signal_name_single(sig)
    if ch not in out:
        disp = ", ".join(sorted([k for k in out.keys() if k != "time"]))
        raise KeyError(f"No existe la señal '{ch}' en 'out'. Disponibles: {disp}")
    t = np.asarray(out["time"])
    y = np.asarray(out[ch])
    label = f"V({ch})"  # etiqueta legible
    return t, y, label, ch


# ─────────────────────────────────────────────────────────────────────────────
# Plots para señales (single osc)
# ─────────────────────────────────────────────────────────────────────────────
def plot_signals_vs_time(
    out: dict,
    signals: list[str],
    title: str = "Señales vs tiempo",
    save_path: Path | None = None,
    stride: int = 1,
    linewidth: float = 1.4,
):
    """
    Grafica todas las señales indicadas en 'signals' vs tiempo en el mismo eje.
    Colores por canal: x=rojo, y=verde, z=azul.
    """
    if not signals:
        raise ValueError("Debes entregar al menos una señal.")
    ch_color = {"x": "red", "y": "green", "z": "blue"}

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for sig in signals:
        t, y, label, ch = _get_series_single(out, sig)
        ax.plot(t[::stride], y[::stride], label=label, linewidth=linewidth, color=ch_color[ch])

    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Tensión [V]")
    ax.set_title(title)
    ax.grid(True, linewidth=0.4)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        print(f"Gráfico guardado en: {save_path}")

    plt.show()


def plot_signal_pairs_xy_grid(
    out: dict,
    pairs: list[tuple[str, str]],
    title_prefix: str = "Y vs X (paramétrico por pares)",
    save_dir: Path | None = None,
    stride: int = 1,
    linewidth: float = 1.4,
    equal_aspect: bool = False,
):
    """
    Grafica un conjunto de pares como Y vs X (paramétrico).
    Cada tupla es (sigY, sigX) y se dibuja un subplot por tupla.
    - 6 subplots por figura (2 filas × 3 columnas). Si hay más, crea más figuras.
    - Color por canal del EJE Y (x=rojo, y=verde, z=azul).
    - 'stride' permite representar menos puntos si la curva es muy densa.

    Ejemplo:
      pairs = [("osc1_x","osc2_x"), ("osc1_y","osc2_x"), ("z","x"), ...]
      => primer elemento (Y), segundo (X).
    """
    if not pairs:
        raise ValueError("La lista 'pairs' está vacía.")

    ch_color = {"x": "red", "y": "green", "z": "blue"}

    ncols, nrows, per_fig = 3, 2, 6
    total = len(pairs)
    nfigs = (total + per_fig - 1) // per_fig

    for fig_idx in range(nfigs):
        start = fig_idx * per_fig
        end = min((fig_idx + 1) * per_fig, total)
        chunk = pairs[start:end]

        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 7), sharex=False, sharey=False)
        axes = np.atleast_2d(axes)
        ax_list = axes.flatten()

        for k, (sigY, sigX) in enumerate(chunk):
            ax = ax_list[k]

            # Serie Y
            tY, yY, labelY, chY = _get_series_single(out, sigY)
            # Serie X
            tX, yX, labelX, chX = _get_series_single(out, sigX)

            # Usamos mismos índices (single osc → mismas muestras); aplicamos stride a ambos
            x_vals = yX[::stride]
            y_vals = yY[::stride]

            ax.plot(x_vals, y_vals, linewidth=linewidth, color=ch_color[chY])
            ax.grid(True, linewidth=0.4)
            ax.set_xlabel(f"{labelX}")  # eje X según segunda señal
            ax.set_ylabel(f"{labelY}")  # eje Y según primera señal
            ax.set_title(f"Par {start + k + 1}: {labelY} vs {labelX}", fontsize=10)

            if equal_aspect:
                # Escala igual para evitar distorsión (opcional)
                xr = x_vals.max() - x_vals.min()
                yr = y_vals.max() - y_vals.min()
                m = max(xr, yr) / 2.0
                xm = 0.5 * (x_vals.max() + x_vals.min())
                ym = 0.5 * (y_vals.max() + y_vals.min())
                ax.set_xlim(xm - m, xm + m)
                ax.set_ylim(ym - m, ym + m)

        # Eliminar subplots vacíos si chunk < 6
        for k in range(len(chunk), per_fig):
            fig.delaxes(ax_list[k])

        fig.suptitle(f"{title_prefix} — Fig {fig_idx + 1}/{nfigs}", fontsize=12, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            out_path = save_dir / f"pairs_xy_fig_{fig_idx+1:02d}.png"
            fig.savefig(out_path, dpi=300)
            print(f"Gráfico guardado en: {out_path}")

        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3D clásico del Rössler (single osc)
# ─────────────────────────────────────────────────────────────────────────────
def plot_xyz_3d(out: dict, title: str = "Rössler: trayectoria 3D",
                save_path: Path | None = None, stride: int = 1, linewidth: float = 0.8):
    """
    Grafica V(x), V(y), V(z) en 3D como trayectoria paramétrica.
    - out: dict con claves 'x', 'y', 'z' (y opcionalmente 'time') producido por analyze_result().
    """
    for key in ("x", "y", "z"):
        if key not in out:
            raise ValueError(f"Falta la señal '{key}' en 'out'.")

    x = np.asarray(out["x"])[::stride]
    y = np.asarray(out["y"])[::stride]
    z = np.asarray(out["z"])[::stride]

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x, y, z, linewidth=linewidth)

    ax.set_xlabel("V(x) [V]")
    ax.set_ylabel("V(y) [V]")
    ax.set_zlabel("V(z) [V]")
    ax.set_title(title)
    ax.grid(True)

    # Escala igual en los tres ejes
    x_range = x.max() - x.min()
    y_range = y.max() - y.min()
    z_range = z.max() - z.min()
    max_range = max(x_range, y_range, z_range) / 2.0
    x_mid = (x.max() + x.min()) * 0.5
    y_mid = (y.max() + y.min()) * 0.5
    z_mid = (z.max() + z.min()) * 0.5
    ax.set_xlim(x_mid - max_range, x_mid + max_range)
    ax.set_ylim(y_mid - max_range, y_mid + max_range)
    ax.set_zlim(z_mid - max_range, z_mid + max_range)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        print(f"Gráfico guardado en: {save_path}")

    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN (solo 2 paths) – ejemplo mínimo
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    current_path = Path(__file__).resolve().parent
    spice_files_path = current_path / "spice"   # MISMA CONVENCIÓN QUE TU CÓDIGO

    # TUS RUTAS (solo estas dos):
    spice_path_ex  = r"C:\Users\crist\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
    spice_path_lib = r"C:\Users\crist\AppData\Local\LTspice\lib\cmp\standard.dio"

    # Validación temprana (solo dos paths)
    for pth, label in [(spice_path_ex, "LTspice.exe"),
                       (spice_path_lib, "standard.dio")]:
        if not os.path.isfile(pth):
            raise FileNotFoundError(f"Ruta inexistente para {label}: {pth}")

    # Genera netlist (single osc)
    t0 = time.perf_counter()
    generate_sim_roessler(
        spice_files_path=spice_files_path,
        std_dio_lib_path=spice_path_lib,
        uoa1_lib_path="UniversalOpAmp1.lib",   # nombre, no ruta
        t_stop=1.0,
        t_start_save=0.01,
        t_max=1e-5,
        ic_x=0.1, ic_y=0.1, ic_z=0.1,
        R4_value="33k"  # valor típico para caos 33k–45k
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución simulación: {elapsed:.6f} s")
    t0 = time.perf_counter()

    # Corre simulación y analiza
    raw = run_spice(spice_path_ex, spice_files_path)
    out = analyze_result(raw)

    # 3D
    plot_xyz_3d(out, title="Rössler: trayectoria 3D",
                save_path=spice_files_path / "rossler_trayectoria_3D.png",
                stride=1, linewidth=0.8)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución plot 3D: {elapsed:.6f} s")
    t0 = time.perf_counter()
    # Varias señales en un eje (usa formatos variados)
    plot_signals_vs_time(
        out,
        signals=["x", "V(y)", "osc1_z"],
        title="Rössler (x, y, z) vs tiempo",
        save_path=spice_files_path / "signals_vs_time.png",
        stride=1,
        linewidth=1.2
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución plot Sing vs time: {elapsed:.6f} s")
    t0 = time.perf_counter()
    # Pares Y vs X en grillas 2×3 (7 pares → 2 figuras)
    pairs_xy = [
        ("x", "y"),          # y vs x de un mismo oscilador
        ("y", "x"),
        ("z", "x"),
        ("V(x)", "osc1_y"),
        ("x_osc1", "z_osc1"),
        ("osc1_y", "osc1_z"),
        ("V(y)", "V(z)"),
    ]
    plot_signal_pairs_xy_grid(
        out,
        pairs=pairs_xy,
        title_prefix="Rössler: Y vs X",
        save_dir=spice_files_path,
        stride=1,
        linewidth=1.2,
        equal_aspect=True    # útil para comparar atractores proyectados
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución plot comparasion grid: {elapsed:.6f} s")

