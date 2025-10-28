# -*- coding: utf-8 -*-
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Debe contener: generate_sim_roessler, run_spice, analyze_result_multi
from Netlist import generate_sim_roessler, run_spice, analyze_result_multi


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades de índices y extracción básica
# ─────────────────────────────────────────────────────────────────────────────
def _indices_present(out_multi: Dict) -> List[int]:
    """
    Devuelve la lista ordenada de índices de osciladores presentes,
    parseando claves como 'x_osc3', 'y_osc12', etc.
    """
    osc_set = set()
    for ch in ("x", "y", "z"):
        for node in out_multi.get(ch, {}).keys():
            m = re.match(r"(x|y|z)_osc(\d+)$", node)
            if m:
                osc_set.add(int(m.group(2)))
    return sorted(osc_set)


def get_xyz_for_osc_raw(out_multi: Dict, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Devuelve (t_ref, x_i, y_i, z_i) SIN resamplear ni centrar.
    """
    t = np.asarray(out_multi["time"])
    try:
        x_i = np.asarray(out_multi["x"][f"x_osc{i}"])
        y_i = np.asarray(out_multi["y"][f"y_osc{i}"])
        z_i = np.asarray(out_multi["z"][f"z_osc{i}"])
    except KeyError as e:
        raise KeyError(f"Falta la señal para osc{i}: {e}") from e
    return t, x_i, y_i, z_i


# ─────────────────────────────────────────────────────────────────────────────
# Resample / centrado (igual para TODAS las señales)
# ─────────────────────────────────────────────────────────────────────────────
def _uniform_timebase(time_ref: np.ndarray) -> np.ndarray:
    """
    Genera una malla temporal uniforme entre t0 y t_end,
    con el mismo número de muestras que time_ref.
    """
    return np.linspace(time_ref[0], time_ref[-1], len(time_ref))


def _resample_and_center(time_ref: np.ndarray, signal: np.ndarray, t_uniform: np.ndarray) -> np.ndarray:
    """
    Interpola 'signal' definido en 'time_ref' sobre 't_uniform',
    y le resta la media.
    """
    sig_new = np.interp(t_uniform, time_ref, signal)
    sig_new = sig_new - np.mean(sig_new)
    return sig_new
    # Original
    # time_new = np.linspace(time[0], time[-1], len(signal)) 
    # #signal_new = np.interp(time_new, time, signal) 
    # #time = time_new 
    # signal = signal_new - np.mean(signal_new)

def get_xyz_for_osc_resampled(out_multi: Dict, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Devuelve (t_u, x_i_resamp, y_i_resamp, z_i_resamp),
    todas las señales remuestreadas a la misma malla uniforme y con media cero.
    """
    t_ref, x_raw, y_raw, z_raw = get_xyz_for_osc_raw(out_multi, i)
    t_u = _uniform_timebase(t_ref)
    x_u = _resample_and_center(t_ref, x_raw, t_u)
    y_u = _resample_and_center(t_ref, y_raw, t_u)
    z_u = _resample_and_center(t_ref, z_raw, t_u)
    return t_u, x_u, y_u, z_u


# ─────────────────────────────────────────────────────────────────────────────
# Parseo de nombres de señal
# ─────────────────────────────────────────────────────────────────────────────
def _parse_signal_name_multi(sig: str) -> Tuple[str, str]:
    """
    Acepta:
      - 'oscN_x', 'oscN_y', 'oscN_z'
      - 'x_oscN', 'y_oscN', 'z_oscN'
      - 'V(x_oscN)', 'V(y_oscN)', 'V(z_oscN)'
    Retorna (canal, clave_dict) p.ej. ('y', 'y_osc3')
    """
    s = sig.strip().lower()

    m = re.match(r"v\(([xyz])_osc(\d+)\)$", s)
    if m:
        ch, idx = m.group(1), m.group(2)
        return ch, f"{ch}_osc{idx}"

    m = re.match(r"([xyz])_osc(\d+)$", s)
    if m:
        ch, idx = m.group(1), m.group(2)
        return ch, f"{ch}_osc{idx}"

    m = re.match(r"osc(\d+)_([xyz])$", s)
    if m:
        idx, ch = m.group(1), m.group(2)
        return ch, f"{ch}_osc{idx}"

    raise ValueError(
        f"Nombre de señal no reconocido: '{sig}'. "
        f"Usa 'oscN_x', 'oscN_y', 'oscN_z' o 'x_oscN' o 'V(x_oscN)'."
    )


def _get_series_multi_resampled(
    out_multi: Dict[str, Any],
    sig: str
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Devuelve (t_uniform, y_uniform_centrada, label_legible)
    para la señal pedida. Hace:
      - parse de nombre
      - toma serie cruda
      - resamplea a malla uniforme global
      - resta la media
    """
    if "time" not in out_multi:
        raise ValueError("El dict 'out_multi' no contiene 'time'.")

    ch, key = _parse_signal_name_multi(sig)

    if ch not in out_multi or key not in out_multi[ch]:
        disp = sorted(list(out_multi.get(ch, {}).keys()))
        raise KeyError(f"No existe '{key}' en out_multi['{ch}']. Disponibles: {disp}")

    t_ref = np.asarray(out_multi["time"])
    y_ref = np.asarray(out_multi[ch][key])

    t_u = _uniform_timebase(t_ref)
    y_u = _resample_and_center(t_ref, y_ref, t_u)

    label = key
    return t_u, y_u, label


# ─────────────────────────────────────────────────────────────────────────────
# 1) Señales vs tiempo (múltiples) en un mismo eje
# ─────────────────────────────────────────────────────────────────────────────
def plot_signals_vs_time_multi(
    out_multi: Dict[str, Any],
    signals: List[str],
    title: str = "Señales vs tiempo",
    save_path: Optional[Path] = None,
    stride: int = 1,
    linewidth: float = 1.4,
):
    """
    Grafica todas las señales indicadas en 'signals' vs tiempo en el mismo eje.
    Cada señal tiene SU propio color distinto.
    Todas las señales se remuestrean a la misma malla uniforme y se centran en media 0.
    """
    if not signals:
        raise ValueError("Debes entregar al menos una señal.")

    # Ciclo de colores consistente
    color_cycle = plt.cm.tab10(np.linspace(0, 1, max(len(signals), 10)))

    fig, ax = plt.subplots(figsize=(9, 4.8))

    for idx, sig in enumerate(signals):
        t_u, y_u, label = _get_series_multi_resampled(out_multi, sig)
        ax.plot(
            t_u[::stride],
            y_u[::stride],
            label=label,
            linewidth=linewidth,
            color=color_cycle[idx % len(color_cycle)],
        )

    ax.set_xlabel("Tiempo [s] (remuestreado uniforme)")
    ax.set_ylabel("Tensión [V] (media removida)")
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


# ─────────────────────────────────────────────────────────────────────────────
# 2) Pares Y vs X en grillas 2×3 (6 por figura)
# ─────────────────────────────────────────────────────────────────────────────
def plot_signal_pairs_xy_grid_multi(
    out_multi: Dict[str, Any],
    pairs: List[Tuple[str, str]],
    title_prefix: str = "Y vs X (paramétrico por pares)",
    save_dir: Optional[Path] = None,
    stride: int = 1,
    linewidth: float = 1.4,
    equal_aspect: bool = False,
):
    """
    Grafica un conjunto de pares como Y vs X (paramétrico).
    Cada tupla es (sigY, sigX) y se dibuja un subplot por tupla.
    - 6 subplots por figura (2 filas × 3 columnas). Si hay más, crea más figuras.
    - Color: cada subplot tiene un color distinto, independiente del canal.
    - Remuestreo y centrado de ambas señales antes de graficar.

    Ejemplo:
      pairs = [("osc1_x","osc2_x"), ("osc1_y","osc2_z"), ...]
      => primer elemento (Y), segundo (X).
    """
    if not pairs:
        raise ValueError("La lista 'pairs' está vacía.")

    ncols, nrows, per_fig = 3, 2, 6
    total = len(pairs)
    nfigs = (total + per_fig - 1) // per_fig

    # Paleta por subplot
    color_cycle = plt.cm.tab10(np.linspace(0, 1, max(len(pairs), 10)))

    for fig_idx in range(nfigs):
        start = fig_idx * per_fig
        end = min((fig_idx + 1) * per_fig, total)
        chunk = pairs[start:end]

        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 7), sharex=False, sharey=False)
        axes = np.atleast_2d(axes)
        ax_list = axes.flatten()

        for k, (sigY, sigX) in enumerate(chunk):
            ax = ax_list[k]

            # Serie Y remuestreada
            tY_u, yY_u, labelY = _get_series_multi_resampled(out_multi, sigY)
            # Serie X remuestreada
            tX_u, yX_u, labelX = _get_series_multi_resampled(out_multi, sigX)

            # Aquí asumimos misma longitud tras remuestreo uniforme global
            # (se usa la misma duración y mismo Nref, por construcción)
            x_vals = yX_u[::stride]
            y_vals = yY_u[::stride]

            color_pair = color_cycle[(start + k) % len(color_cycle)]

            ax.plot(
                x_vals,
                y_vals,
                linewidth=linewidth,
                color=color_pair,
            )
            ax.grid(True, linewidth=0.4)
            ax.set_xlabel(f"{labelX} (centrada)")
            ax.set_ylabel(f"{labelY} (centrada)")
            ax.set_title(f"Par {start + k + 1}: {labelY} vs {labelX}", fontsize=10)

            if equal_aspect:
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

def plot_signal_pairs_xy_heatmap_multi(
    out_multi: Dict[str, Any],
    pairs: List[Tuple[str, str]],
    title_prefix: str = "Densidad Y vs X (mapa de calor)",
    save_dir: Optional[Path] = None,
    stride: int = 1,
    nbins: int = 200,
    equal_aspect: bool = False,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "inferno",
    colorbar: bool = True,
):
    """
    Versión "heatmap" de plot_signal_pairs_xy_grid_multi.
    Para cada tupla (sigY, sigX):
      - sigY define el eje Y,
      - sigX define el eje X,
    pero en lugar de dibujar la órbita paramétrica se dibuja
    un mapa de densidad (histograma 2D) de los puntos (X,Y).

    Parámetros principales:
    - pairs: lista de tuplas (sigY, sigX).
    - stride: submuestreo antes de acumular (1 = sin submuestreo).
    - nbins: número de bins en cada eje para el histograma 2D.
    - equal_aspect: fuerza misma escala en ejes X/Y.
    - vmin, vmax: límites manuales para la escala de color (opcional).
    - cmap: colormap para la densidad.
    - colorbar: si True, agrega barra de color por subplot.

    Produce 6 subplots por figura (2 filas × 3 columnas).
    """
    if not pairs:
        raise ValueError("La lista 'pairs' está vacía.")

    ncols, nrows, per_fig = 3, 2, 6
    total = len(pairs)
    nfigs = (total + per_fig - 1) // per_fig  # redondeo hacia arriba

    for fig_idx in range(nfigs):
        start = fig_idx * per_fig
        end = min((fig_idx + 1) * per_fig, total)
        chunk = pairs[start:end]

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(12, 7),
            sharex=False,
            sharey=False
        )
        axes = np.atleast_2d(axes)
        ax_list = axes.flatten()

        for k, (sigY, sigX) in enumerate(chunk):
            ax = ax_list[k]

            # Serie Y remuestreada y centrada
            tY_u, yY_u, labelY = _get_series_multi_resampled(out_multi, sigY)
            # Serie X remuestreada y centrada
            tX_u, yX_u, labelX = _get_series_multi_resampled(out_multi, sigX)

            # Asumimos misma longitud tras remuestreo uniforme global.
            x_vals = yX_u[::stride]
            y_vals = yY_u[::stride]

            # Construimos histograma 2D
            # bins se calculan automáticamente de acuerdo al rango de datos
            H, xedges, yedges = np.histogram2d(
                x_vals,
                y_vals,
                bins=nbins
            )
            # H tiene shape (nbins, nbins), xedges e yedges tienen len(nbins+1)

            # Transponemos/cambiamos ejes para que X sea horizontal y Y vertical
            # histogram2d devuelve H de forma H[x_bin, y_bin]
            # pcolormesh espera Z[i,j] mapeado a X[i],Y[j]
            Z = H.T

            # Plot heatmap
            mesh = ax.pcolormesh(
                xedges,
                yedges,
                Z,
                shading="auto",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax
            )

            # Estilo del subplot
            ax.set_xlabel(f"{labelX} (centrada)")
            ax.set_ylabel(f"{labelY} (centrada)")
            ax.set_title(
                f"Par {start + k + 1}: {labelY} vs {labelX}",
                fontsize=10
            )
            ax.grid(False)

            # Escala 1:1 opcional
            if equal_aspect:
                xr = x_vals.max() - x_vals.min()
                yr = y_vals.max() - y_vals.min()
                m = max(xr, yr) / 2.0
                xm = 0.5 * (x_vals.max() + x_vals.min())
                ym = 0.5 * (y_vals.max() + y_vals.min())
                ax.set_xlim(xm - m, xm + m)
                ax.set_ylim(ym - m, ym + m)
                ax.set_aspect("equal", adjustable="box")

            if colorbar:
                cbar = fig.colorbar(mesh, ax=ax)
                cbar.set_label("Densidad (recuentos por celda)", fontsize=8)

        # Eliminar subplots vacíos si chunk < 6
        for k in range(len(chunk), per_fig):
            fig.delaxes(ax_list[k])

        # Título general de la figura
        fig.suptitle(
            f"{title_prefix} — Fig {fig_idx + 1}/{nfigs}",
            fontsize=12,
            y=0.98
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # Guardado opcional
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            out_path = save_dir / f"pairs_xy_heatmap_fig_{fig_idx+1:02d}.png"
            fig.savefig(out_path, dpi=300)
            print(f"Heatmap guardado en: {out_path}")

        plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 3) Plot 3D: todas las órbitas x–y–z en el mismo eje 3D
#     - cada oscilador distinto color
#     - con resampleo y centrado
# ─────────────────────────────────────────────────────────────────────────────
def plot_xyz_3d_all(
    out_multi: Dict,
    title: str = "Red de Rössler: trayectorias x-y-z",
    save_path: Path | None = None,
    stride: int = 1,
    linewidth: float = 1.2,
    alpha: float = 0.95,
):
    """
    Dibuja todas las trayectorias (x_i, y_i, z_i) en un mismo sistema de ejes 3D.
    - Cada oscilador va en un color distinto.
    - TODAS las señales se remuestrean sobre la misma malla uniforme y se centran.
    """
    if "time" not in out_multi:
        raise ValueError("out_multi no contiene 'time'. ¿Llamaste a analyze_result_multi?")

    osc_idxs = _indices_present(out_multi)
    if not osc_idxs:
        raise ValueError("No se detectaron osciladores en out_multi.")

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # paleta por oscilador
    color_cycle = plt.cm.tab10(np.linspace(0, 1, max(len(osc_idxs), 10)))

    xs_all, ys_all, zs_all = [], [], []

    for idx_pos, i in enumerate(osc_idxs):
        t_u, x_u, y_u, z_u = get_xyz_for_osc_resampled(out_multi, i)

        x_plot = x_u[::stride]
        y_plot = y_u[::stride]
        z_plot = z_u[::stride]

        ax.plot(
            x_plot,
            y_plot,
            z_plot,
            label=f"osc{i}",
            linewidth=linewidth,
            alpha=alpha,
            color=color_cycle[idx_pos % len(color_cycle)],
        )

        xs_all.append(x_plot)
        ys_all.append(y_plot)
        zs_all.append(z_plot)

    # Etiquetas y estilo
    ax.set_xlabel("x (centrada) [V]")
    ax.set_ylabel("y (centrada) [V]")
    ax.set_zlabel("z (centrada) [V]")
    ax.set_title(title)
    ax.grid(True, linewidth=0.4)
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)

    # Escala igual en los 3 ejes
    x_all = np.concatenate(xs_all)
    y_all = np.concatenate(ys_all)
    z_all = np.concatenate(zs_all)
    xr = x_all.max() - x_all.min()
    yr = y_all.max() - y_all.min()
    zr = z_all.max() - z_all.min()
    mr = max(xr, yr, zr) / 2.0
    xm = 0.5 * (x_all.max() + x_all.min())
    ym = 0.5 * (y_all.max() + y_all.min())
    zm = 0.5 * (z_all.max() + z_all.min())
    ax.set_xlim(xm - mr, xm + mr)
    ax.set_ylim(ym - mr, ym + mr)
    ax.set_zlim(zm - mr, zm + mr)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        print(f"Gráfico guardado en: {save_path}")

    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN de ejemplo
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Define conexiones (N=3) – fila=receptor, columna=fuente, tupla=(bx,by,bz)
    connections = [
        #      osc1            osc2            osc3            osc4            osc5            osc6       ← fuentes
        [(0,0,0), (0,1,0), (0,0,0), (0,0,0), (0,0,0), (0,1,0)],
        [(0,1,0), (0,0,0), (0,1,0), (0,0,0), (0,0,0), (0,0,0)],
        [(0,0,0), (0,1,0), (0,0,0), (0,1,0), (0,0,0), (0,0,0)],
        [(0,0,0), (0,0,0), (0,1,0), (0,0,0), (0,1,0), (0,0,0)],
        [(0,0,0), (0,0,0), (0,0,0), (0,1,0), (0,0,0), (0,1,0)],
        [(0,1,0), (0,0,0), (0,0,0), (0,0,0), (0,1,0), (0,0,0)]
]
    N = len(connections)

    # Rutas (ajusta a tu PC)
    spice_exe = r"C:\Users\crist\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
    work_dir  = Path(__file__).resolve().parent / "spice"
    std_dio   = r"C:\Users\crist\AppData\Local\LTspice\lib\cmp\standard.dio"
    uoa_lib   = "ADI.lib"  # o ruta absoluta si LTspice no la resuelve

    # Validación mínima de archivos
    for pth, label in [(spice_exe, "LTspice.exe"), (std_dio, "standard.dio")]:
        if not os.path.isfile(pth):
            raise FileNotFoundError(f"Ruta inexistente para {label}: {pth}")

    # Genera netlist (usar listas por oscilador)
    import random
    from typing import List

    def gci(
        N: int,
        valor_base: float,
        rango: float,
        semilla: int
    ) -> List[float]:
        rng = random.Random(semilla)

        if valor_base != 0.0:
            low  = valor_base * (1.0 - rango)
            high = valor_base * (1.0 + rango)
        else:
            # alrededor de 0: usamos rango como amplitud absoluta
            low  = -abs(rango)
            high = +abs(rango)

        return [rng.uniform(low, high) for _ in range(N)]       


    t0 = time.perf_counter()
    simpath = generate_sim_roessler(
        spice_files_path=work_dir,
        std_dio_lib_path=std_dio,
        uoa1_lib_path=uoa_lib,
        connections=connections,
        t_stop=0.5, t_start_save=0.05, t_max=1e-5,
        ic_x=[0.0]*N, ic_y=gci(N, 0.1, 0.10, 123), ic_z=[0.0]*N, #cond inicial aleatoria 10%
        R4_value=["35k"]*N,
        R_coupling_value="500000k", # el acomplamiento deber mucho mayor que los 5000k ohm 
        R_coupler="1k"
    )

    # Corre la simulación
    t0 = time.perf_counter()
    raw = run_spice(spice_exe_path=spice_exe, spice_files_path=work_dir)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución simulación: {elapsed:.6f} s")
    t0 = time.perf_counter()
    # Analiza: devuelve dict con time + dicts x/y/z por oscilador
    out_multi = analyze_result_multi(raw)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución analisis: {elapsed:.6f} s")
    t0 = time.perf_counter()
    # 3D: todas las trayectorias (resampleadas y centradas)
    plot_xyz_3d_all(
        out_multi,
        title="Red de Rössler: trayectorias x-y-z (remuestreadas, centradas)",
        save_path=work_dir / "rossler_all_3D.png",
        stride=1,
        linewidth=1.0,
        alpha=0.95
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución plot 3D: {elapsed:.6f} s")
    t0 = time.perf_counter()
    # 1) Varias señales vs tiempo (mismo eje), cada una con color distinto
    plot_signals_vs_time_multi(
        out_multi,
        signals=[
            "osc1_y",
            "osc2_y",
            "osc3_y",
            "osc4_y",
            "osc5_y"
        ],
        title="Señales vs tiempo (remuestreadas, centradas)",
        save_path=work_dir / "signals_vs_time_multi.png",
        stride=1,
        linewidth=0.6
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución sign vs time: {elapsed:.6f} s")
    t0 = time.perf_counter()
    # 2) Pares Y vs X, color distinto por subplot
    pairs_xy = [
        ("osc1_y", "osc2_y"),
        ("osc1_y", "osc3_y"),
        ("osc2_y", "osc3_y"),
        ("osc1_y", "osc4_y"),
        ("osc2_y", "osc4_y"),
        ("osc3_y", "osc4_y"),
        ("osc1_y", "osc5_y"),
        ("osc2_y", "osc5_y"),
        ("osc3_y", "osc5_y"),
        ("osc4_y", "osc5_y")
    ]
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución simulación: {elapsed:.6f} s")
    t0 = time.perf_counter()
    plot_signal_pairs_xy_grid_multi(
        out_multi,
        pairs=pairs_xy,
        title_prefix="Comparaciones Ym vs Yn (remuestreadas, centradas)",
        save_dir=work_dir,
        stride=1,
        linewidth=0.6,
        equal_aspect=True
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución simulación: {elapsed:.6f} s")
    t0 = time.perf_counter()
    plot_signal_pairs_xy_heatmap_multi(
        out_multi,
        pairs=pairs_xy,
        title_prefix="Mapa de densidad Y vs X",
        save_dir=work_dir,
        stride=1,
        nbins=200,
        equal_aspect=True,
        cmap="inferno",
        colorbar=True
    )
    
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"Tiempo de ejecución comarasion grid: {elapsed:.6f} s")
    t0 = time.perf_counter()