# -*- coding: utf-8 -*-
import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Set, Optional, Iterable

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import matplotlib.lines as mlines


# ─────────────────────────────────────────────────────────────────────────────
# Modelo de Osciladores y Red
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Oscillator:
    name: str
    inputs: Set[str] = field(default_factory=set)    # quién le pega
    outputs: Set[str] = field(default_factory=set)   # a quién le pega


class OscillatorNetwork:
    """
    Red de osciladores con canales X/Y/Z.

    - Cada arista está etiquetada por canal: 'x', 'y' o 'z'.
    - La conectividad se representa como una matriz NxN de tuplas (bx,by,bz),
      donde bx,by,bz ∈ {0,1} indican si el oscilador fuente j entrega X,Y,Z
      al oscilador receptor i.

    modos:
        "manual"
        "anillo"
        "random"
        "one_for_all"

    channels:
        Subconjunto de {'x','y','z'} que define qué canales se usan
        al generar las conexiones automáticas.

    self_loops:
        Controla si se permiten auto-conexiones (un oscilador conectado a sí
        mismo). Por defecto está desactivado (False).

    Definición de "one_for_all" (generalizada a N osciladores):
        Sea N el número total de osciladores y llamemos hub = oscN.

        1. Hub → todos los demás:
            oscN → osc1, oscN → osc2, ..., oscN → osc(N-1)
        2. Vuelta parcial al hub:
            osc1 → oscN
            osc2 → oscN
        3. Estructura cerrada entre el resto:
            Definimos la secuencia:
                seq = [1, N-1, N-2, ..., 2]  (índices humanos)
            Ejemplos:
                N=5 → seq = [1,4,3,2]
                N=4 → seq = [1,3,2]
                N=3 → seq = [1,2]
                N=2 → seq = [1]

            Luego se agregan conexiones dirigidas en ciclo:
                seq[0]→seq[1], seq[1]→seq[2], ..., seq[-2]→seq[-1], seq[-1]→seq[0]

            Eso implementa:
                osc1 → osc(N-1)
                osc(N-1) → osc(N-2)
                ...
                osc2 → osc1

        Todo lo anterior se aplica para cada canal seleccionado en 'channels'.
    """

    def __init__(self,
                 n_oscillators: int,
                 osc_in: Optional[int] = None,
                 osc_out: Optional[int] = None,
                 modo: str = "manual",
                 seed: int = 42,
                 self_loops: bool = False):
        """
        n_oscillators : número total de osciladores
        osc_in        : grado de entrada deseado por nodo (solo para modo 'random')
        osc_out       : grado de salida deseado por nodo (solo para 'random'/'anillo')
        modo          : 'manual' | 'anillo' | 'random' | 'one_for_all'
        seed          : semilla para aleatoriedad
        self_loops    : permitir conexiones de un oscilador hacia sí mismo
                        (False por defecto)
        """
        if n_oscillators < 1:
            raise ValueError("n_oscillators debe ser ≥ 1.")
        self.n = n_oscillators
        self.osc_in = osc_in
        self.osc_out = osc_out
        self.modo = modo.lower().strip()
        self.rng = random.Random(seed)
        self.self_loops = self_loops  # << nuevo parámetro

        self.nodes: List[Oscillator] = [
            Oscillator(name=f"osc{i+1}") for i in range(self.n)
        ]

        # Lista de aristas canalizadas: (src_name, dst_name, canal)
        # canal ∈ {'x','y','z'}
        self.edges_ch: List[Tuple[str, str, str]] = []

    # ── utilidades de nombres ────────────────────────────────────────────────
    @staticmethod
    def _name(i: int) -> str:
        """Convierte índice 0-based a 'oscX'."""
        return f"osc{i+1}"

    def _get_node(self, name: str) -> Oscillator:
        return self.nodes[int(name.replace("osc", "")) - 1]

    # ── gestión interna de aristas canalizadas ───────────────────────────────
    def _add_edge_ch(self, src: str, dst: str, ch: str) -> None:
        """
        Agrega una arista canalizada src→dst por canal ch ('x','y' o 'z').

        Respeta el flag self_loops:
        - Si self_loops == False y src == dst, no se agrega.
        """
        ch = ch.lower()
        if ch not in ("x", "y", "z"):
            raise ValueError(f"Canal inválido: {ch}")

        # bloqueo de auto-conexiones si está desactivado
        if not self.self_loops and (src == dst):
            return

        if (src, dst, ch) in self.edges_ch:
            return

        self.edges_ch.append((src, dst, ch))
        self._get_node(src).outputs.add(dst)
        self._get_node(dst).inputs.add(src)

    def connections_list(self) -> List[Tuple[str, str, str]]:
        """Devuelve las aristas canalizadas actuales [(src, dst, ch), ...]."""
        return list(self.edges_ch)

    # ── definir red desde matriz explícita ───────────────────────────────────
    def set_from_tuple_matrix(self, M: List[List[Tuple[int, int, int]]]) -> None:
        """
        Define la red a partir de una matriz NxN de tuplas (bx,by,bz).

        Convención:
        - fila i    → receptor (dst = osc(i+1))
        - columna j → fuente   (src = osc(j+1))
        - M[i][j] = (bx,by,bz)

        Esta operación también respeta el flag self_loops. Es decir,
        si M[i][i] tiene (1,0,0) pero self_loops=False, no se crea esa arista.
        """
        if (not isinstance(M, list)) or len(M) != self.n:
            raise ValueError("La matriz debe ser lista NxN de tuplas (bx,by,bz).")
        for row in M:
            if (not isinstance(row, list)) or len(row) != self.n:
                raise ValueError("La matriz debe ser NxN.")

        # reset
        self.edges_ch.clear()
        for v in self.nodes:
            v.inputs.clear()
            v.outputs.clear()

        for i in range(self.n):  # receptor
            dst = self._name(i)
            for j in range(self.n):  # fuente
                src = self._name(j)
                bx, by, bz = M[i][j]
                if bx not in (0, 1) or by not in (0, 1) or bz not in (0, 1):
                    raise ValueError(f"Valores no binarios en M[{i}][{j}]: {M[i][j]}")
                if bx == 1:
                    self._add_edge_ch(src, dst, "x")
                if by == 1:
                    self._add_edge_ch(src, dst, "y")
                if bz == 1:
                    self._add_edge_ch(src, dst, "z")

    def tuple_adjacency_matrix(self) -> List[List[Tuple[int, int, int]]]:
        """
        Retorna la matriz NxN de tuplas (bx,by,bz) de la red actual.
        i=fila=receptor, j=columna=fuente.
        """
        idx: Dict[str, int] = {self._name(k): k for k in range(self.n)}
        acc = [[{"x": 0, "y": 0, "z": 0} for _ in range(self.n)] for _ in range(self.n)]
        for (src, dst, ch) in self.edges_ch:
            i = idx[dst]  # receptor
            j = idx[src]  # fuente
            acc[i][j][ch] = 1

        M = [[(0, 0, 0) for _ in range(self.n)] for _ in range(self.n)]
        for i in range(self.n):
            for j in range(self.n):
                d = acc[i][j]
                M[i][j] = (d["x"], d["y"], d["z"])
        return M

    # ── constructores automáticos ────────────────────────────────────────────
    def _check_degrees_exact(self) -> bool:
        """Verifica que cada nodo tenga osc_in entradas y osc_out salidas."""
        if self.osc_in is None or self.osc_out is None:
            return True
        return all(
            len(n.inputs) == self.osc_in and len(n.outputs) == self.osc_out
            for n in self.nodes
        )

    def _channels_iter(self, channels: Iterable[str]) -> List[str]:
        """
        Normaliza el parámetro channels:
        - Debe ser iterable de subset {'x','y','z'}.
        - Retorna lista única ordenada.
        """
        valid = []
        for ch in channels:
            ch = ch.lower()
            if ch not in ("x", "y", "z"):
                raise ValueError(f"Canal inválido en channels: {ch}")
            if ch not in valid:
                valid.append(ch)
        if not valid:
            raise ValueError("channels no puede ser vacío.")
        return valid

    def build_ring_general(
        self,
        channels: Iterable[str] = ("y",),
    ) -> None:
        """
        Anillo dirigido:
        Cada oscilador se conecta hacia adelante y hacia atrás cierto número
        de pasos, usando los canales en 'channels'.

        Requiere self.osc_out:
        - k_f = vecinos hacia adelante
        - k_b = vecinos hacia atrás
        """
        chans = self._channels_iter(channels)

        if self.osc_out is None:
            raise ValueError("build_ring_general requiere osc_out definido.")
        k_f = (self.osc_out + 1) // 2  # vecinos hacia adelante
        k_b = self.osc_out // 2       # vecinos hacia atrás

        # reset
        self.edges_ch.clear()
        for v in self.nodes:
            v.inputs.clear()
            v.outputs.clear()

        for i in range(self.n):
            src = self._name(i)
            # hacia adelante
            for s in range(1, k_f + 1):
                dst = self._name((i + s) % self.n)
                for ch in chans:
                    self._add_edge_ch(src, dst, ch)
            # hacia atrás
            for b in range(1, k_b + 1):
                dst = self._name((i - b) % self.n)
                for ch in chans:
                    self._add_edge_ch(src, dst, ch)

    def build_random_degree_exact(
        self,
        channels: Iterable[str] = ("y",),
        max_restarts: int = 200
    ) -> None:
        """
        Red aleatoria en la que cada oscilador tiene exactamente osc_in entradas
        y osc_out salidas, agregando las aristas en todos los canales indicados.

        Respeta self_loops: no se crearán auto-conexiones si self_loops=False.
        """
        chans = self._channels_iter(channels)

        if self.osc_in is None or self.osc_out is None:
            raise ValueError("osc_in/osc_out deben definirse para 'random'.")

        n = self.n
        target_in = {self._name(i): self.osc_in for i in range(n)}
        target_out = {self._name(i): self.osc_out for i in range(n)}

        for _attempt in range(max_restarts):
            # reset
            self.edges_ch.clear()
            for v in self.nodes:
                v.inputs.clear()
                v.outputs.clear()

            out_stubs = [
                self._name(i) for i in range(n)
                for _ in range(target_out[self._name(i)])
            ]
            in_stubs = [
                self._name(i) for i in range(n)
                for _ in range(target_in[self._name(i)])
            ]
            self.rng.shuffle(out_stubs)
            self.rng.shuffle(in_stubs)

            ok = True
            used_pairs: Set[Tuple[str, str]] = set()
            for s in range(len(out_stubs)):
                src = out_stubs[s]
                dst = in_stubs[s]

                # Si no se permiten self-loops y src==dst,
                # intentamos permutar para evitarlos.
                if (not self.self_loops) and (src == dst):
                    swapped = False
                    for t in range(s + 1, len(out_stubs)):
                        alt_dst = in_stubs[t]
                        alt_src = out_stubs[t]
                        # preferimos pares que no sean self-loop y no repetidos
                        if alt_src != dst and src != alt_dst:
                            in_stubs[s], in_stubs[t] = in_stubs[t], in_stubs[s]
                            dst = in_stubs[s]
                            swapped = True
                            break
                    if not swapped:
                        ok = False
                        break

                # Evitar duplicados exactos src→dst
                if (src, dst) in used_pairs:
                    swapped = False
                    for t in range(s + 1, len(out_stubs)):
                        alt_dst = in_stubs[t]
                        alt_src = out_stubs[t]
                        # buscamos un intercambio que elimine la colisión
                        if ((src, alt_dst) not in used_pairs and
                            (alt_src, dst) not in used_pairs and
                            ((self.self_loops) or (src != alt_dst)) and
                            ((self.self_loops) or (alt_src != dst))):
                            in_stubs[s], in_stubs[t] = in_stubs[t], in_stubs[s]
                            dst = in_stubs[s]
                            swapped = True
                            break
                    if not swapped:
                        ok = False
                        break

                # Después de swaps, chequeamos nuevamente self-loop si está prohibido
                if (not self.self_loops) and (src == dst):
                    ok = False
                    break

                used_pairs.add((src, dst))
                for ch in chans:
                    self._add_edge_ch(src, dst, ch)

            if ok and self._check_degrees_exact():
                return

        raise RuntimeError("No fue posible construir la red aleatoria con los grados solicitados.")

    def build_one_for_all(
        self,
        channels: Iterable[str] = ("y",)
    ) -> None:
        """
        Topología "one_for_all" generalizada a N osciladores.

        hub = oscN

        1) hub → todos los demás (1..N-1)
        2) osc1 → hub, osc2 → hub  (si existen)
        3) Secuencia interna:
            seq = [1, N-1, N-2, ..., 2]  (índices humanos)
            Conexiones dirigidas en ciclo a lo largo de seq.

        Respeta self_loops (aunque en esta construcción no deberían aparecer).
        """
        chans = self._channels_iter(channels)

        # reset
        self.edges_ch.clear()
        for v in self.nodes:
            v.inputs.clear()
            v.outputs.clear()

        # hub = último oscilador
        hub_idx = self.n - 1
        hub = self._name(hub_idx)  # "oscN"

        # 1) hub → todos los demás
        for i in range(self.n - 1):
            dst = self._name(i)  # osc1 ... oscN-1
            if dst == hub:
                continue
            for ch in chans:
                self._add_edge_ch(hub, dst, ch)

        # 2) osc1 → hub, osc2 → hub (si existen)
        if self.n >= 1:
            o1 = self._name(0)  # osc1
            for ch in chans:
                self._add_edge_ch(o1, hub, ch)
        if self.n >= 2:
            o2 = self._name(1)  # osc2
            for ch in chans:
                self._add_edge_ch(o2, hub, ch)

        # 3) secuencia interna
        if self.n == 1:
            return  # trivial

        # seq_idx es en 0-based:
        # [0, N-2, N-3, ..., 1]
        seq_idx = [0]
        if self.n >= 3:
            for k in range(self.n - 2, 0, -1):  # N-2, N-3, ..., 1
                if k not in seq_idx:
                    seq_idx.append(k)

        if len(seq_idx) > 1:
            # conexiones secuenciales
            for a, b in zip(seq_idx[:-1], seq_idx[1:]):
                src = self._name(a)
                dst = self._name(b)
                for ch in chans:
                    self._add_edge_ch(src, dst, ch)

            # cierre del ciclo
            last = self._name(seq_idx[-1])
            first = self._name(seq_idx[0])
            for ch in chans:
                self._add_edge_ch(last, first, ch)

    # ── build público ────────────────────────────────────────────────────────
    def build(
        self,
        channels: Iterable[str] = ("y",)
    ) -> None:
        """
        Construye la red según self.modo usando los canales indicados.
        Respeta self_loops.
        """
        if self.modo == "anillo":
            self.build_ring_general(channels=channels)
        elif self.modo == "random":
            self.build_random_degree_exact(channels=channels)
        elif self.modo == "one_for_all":
            self.build_one_for_all(channels=channels)
        elif self.modo == "manual":
            # no se construye nada automáticamente;
            # se espera llamada explícita a set_from_tuple_matrix(...)
            pass
        else:
            raise ValueError("modo debe ser 'anillo', 'random', 'one_for_all' o 'manual'.")

    # ── Layouts para graficar ────────────────────────────────────────────────
    def _circular_layout(
        self,
        radius: float = 1.0
    ) -> Dict[str, Tuple[float, float]]:
        """
        Distribuye los nodos en circunferencia de radio 'radius'.
        """
        return {
            self._name(i): (
                math.cos(2 * math.pi * i / self.n) * radius,
                math.sin(2 * math.pi * i / self.n) * radius
            )
            for i in range(self.n)
        }

    def _hub_layout(
        self,
        hub_name: str,
        radius: float = 1.0
    ) -> Dict[str, Tuple[float, float]]:
        """
        Layout especial:
        - hub_name va al centro (0,0).
        - el resto se reparte en círculo.
        """
        others = [self._name(i) for i in range(self.n) if self._name(i) != hub_name]
        pos: Dict[str, Tuple[float, float]] = {}

        # Hub en el centro
        pos[hub_name] = (0.0, 0.0)

        if len(others) == 0:
            return pos

        for k, name in enumerate(others):
            angle = 2 * math.pi * k / len(others)
            x = math.cos(angle) * radius
            y = math.sin(angle) * radius
            pos[name] = (x, y)

        return pos

    def _choose_hub_by_degree(self) -> str:
        """
        Selecciona el nodo con más conexiones totales (entradas + salidas).
        En empates, toma el primero.
        En "one_for_all", esto debería ser oscN.
        """
        best_name = None
        best_deg = -1
        for osc in self.nodes:
            deg = len(osc.inputs) + len(osc.outputs)
            if deg > best_deg:
                best_deg = deg
                best_name = osc.name
        return best_name if best_name is not None else self._name(0)

    # ── Visualización ────────────────────────────────────────────────────────
    def plot(
        self,
        figsize: Tuple[float, float] = (7, 7),
        radius: float = 1.2,
        node_radius: float = 0.1,
        arc_rad: float = 0.2,
        lw: float = 1.8
    ) -> None:
        """
        Dibuja la red:

        - Si modo == "one_for_all":
              El nodo con más conexiones (normalmente oscN) se coloca al centro.
              El resto va en círculo.
          En caso contrario:
              disposición circular estándar.

        - Flechas dirigidas entre nodos.
        - Color por canal:
              X = rojo
              Y = negro
              Z = azul
        - Para pares bidireccionales en el mismo canal, se aumenta curvatura.
        - Canales distintos entre el mismo par usan curvaturas distintas:
              X = rad positiva
              Y = rad = 0
              Z = rad negativa
        """
        # Layout
        if self.modo == "one_for_all":
            hub_name = self._choose_hub_by_degree()
            pos = self._hub_layout(hub_name=hub_name, radius=radius)
        else:
            pos = self._circular_layout(radius=radius)

        fig, ax = plt.subplots(figsize=figsize)
        ax.set_aspect('equal')
        ax.axis('off')

        # Dibujar nodos
        for name, (x, y) in pos.items():
            ax.add_patch(Circle(
                (x, y),
                node_radius,
                fill=False,
                linewidth=2,
                zorder=3,
                edgecolor="black"
            ))
            ax.text(x, y, name,
                    ha='center', va='center',
                    fontsize=10,
                    zorder=4,
                    color="black")

        # Mapeo de color
        # X = rojo, Y = negro, Z = azul
        ch_color = {"x": "red", "y": "black", "z": "blue"}
        # Curvatura base por canal
        ch_rad = {"x": +arc_rad, "y": 0.0, "z": -arc_rad}

        # Separación extra si hay ida y vuelta misma pareja / mismo canal
        rad_delta_bidirect = 0.16

        # Agrupar canales por par dirigido
        pair2chs: Dict[Tuple[str, str], Set[str]] = {}
        for (src, dst, ch) in self.edges_ch:
            pair2chs.setdefault((src, dst), set()).add(ch)

        def arrow(start_xy, end_xy, curved: float, color: str, z: int = 2):
            x1, y1 = start_xy
            x2, y2 = end_xy
            vx, vy = x2 - x1, y2 - y1
            L = math.hypot(vx, vy)
            if L == 0:
                return
            ux, uy = vx / L, vy / L
            # recortar para que la flecha no entre al círculo
            start = (x1 + ux * node_radius, y1 + uy * node_radius)
            end   = (x2 - ux * node_radius, y2 - uy * node_radius)

            ax.add_patch(FancyArrowPatch(
                start,
                end,
                arrowstyle='->',
                mutation_scale=12,
                linewidth=lw,
                color=color,
                connectionstyle=f"arc3,rad={curved}",
                zorder=z
            ))

        def self_loop(center_xy, color: str, base_rad: float):
            # loop local sobre el mismo nodo
            x, y = center_xy
            rloc = node_radius * 1.25
            start = (x + rloc, y)
            end = (x + rloc + 1e-6, y + 1e-6)
            loop_rad = base_rad if base_rad != 0 else 0.8
            ax.add_patch(FancyArrowPatch(
                start,
                end,
                arrowstyle='->',
                mutation_scale=12,
                linewidth=lw,
                color=color,
                connectionstyle=f"arc3,rad={loop_rad}",
                zorder=2
            ))

        # Primer barrido: src→dst
        for (src, dst), chs in sorted(pair2chs.items()):
            for ch in sorted(chs):
                color = ch_color[ch]
                base_rad = ch_rad[ch]

                if src == dst:
                    # self-loop (solo aparecerá si self_loops=True)
                    self_loop(pos[src], color=color, base_rad=base_rad)
                    continue

                reverse_same = (
                    (dst, src) in pair2chs and
                    ch in pair2chs[(dst, src)]
                )

                if reverse_same:
                    arrow(pos[src],
                          pos[dst],
                          curved=base_rad + rad_delta_bidirect,
                          color=color)
                else:
                    arrow(pos[src],
                          pos[dst],
                          curved=base_rad,
                          color=color)

        # Segundo barrido: dst→src para completar bidireccionales
        for (dst, src), chs in sorted(pair2chs.items()):
            for ch in sorted(chs):
                if src == dst:
                    continue
                color = ch_color[ch]
                base_rad = ch_rad[ch]
                reverse_same = (
                    (src, dst) in pair2chs and
                    ch in pair2chs[(src, dst)]
                )
                if reverse_same:
                    arrow(pos[dst],
                          pos[src],
                          curved=base_rad + rad_delta_bidirect,
                          color=color)

        # Ajuste de ejes
        all_x = [xy[0] for xy in pos.values()]
        all_y = [xy[1] for xy in pos.values()]
        max_range = max(
            (max(all_x) - min(all_x)) + node_radius * 4,
            (max(all_y) - min(all_y)) + node_radius * 4,
            radius * 2.0,
            1.0
        )
        margin = max_range * 0.6
        cx = (max(all_x) + min(all_x)) / 2.0
        cy = (max(all_y) + min(all_y)) / 2.0
        ax.set_xlim(cx - margin, cx + margin)
        ax.set_ylim(cy - margin, cy + margin)

        # Leyenda
        ax.set_title("Red de osciladores — X=rojo, Y=negro, Z=azul", color="black")
        legend_handles = [
            mlines.Line2D([], [], color="red",   lw=lw, label='Canal X'),
            mlines.Line2D([], [], color="black", lw=lw, label='Canal Y'),
            mlines.Line2D([], [], color="blue",  lw=lw, label='Canal Z'),
        ]
        ax.legend(handles=legend_handles,
                  loc="upper left",
                  frameon=True,
                  fontsize=9)

        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades de salida
# ─────────────────────────────────────────────────────────────────────────────
def format_matrix_literal(M: List[List[Tuple[int, int, int]]]) -> str:
    """
    Devuelve un string en el formato solicitado, listo para pegar:

        M = [
            #      osc1        osc2        osc3 ... ← fuentes
            [(0,0,0), (0,1,0), ...],
            ...
        ]

    Fila i = receptor osc(i+1)
    Columna j = fuente   osc(j+1)
    """
    n = len(M)
    lines = []
    lines.append("M = [")
    header = "        #      " + "        ".join(
        [f"osc{j+1}".ljust(8) for j in range(n)]
    ) + "   ← fuentes"
    lines.append(header)

    for i, row in enumerate(M):
        row_items = []
        for t in row:
            row_items.append(f"({t[0]},{t[1]},{t[2]})")
        row_str = ", ".join(row_items)

        if i < n - 1:
            lines.append(f"        [{row_str}],")
        else:
            lines.append(f"        [{row_str}]")
    lines.append("]")
    return "\n".join(lines)


def print_matrix_literal(M: List[List[Tuple[int, int, int]]]) -> None:
    """
    Imprime en consola exactamente el bloque M = [...] con el encabezado.
    """
    print(format_matrix_literal(M))


# ─────────────────────────────────────────────────────────────────────────────
# main de ejemplo 
# ─────────────────────────────────────────────────────────────────────────────
def main():
#   """
#   Demostración con 4 ejemplos de redes de 5 osciladores:
#   1. one_for_all
#    2. random
#    3. anillo
#    4. manual
#
#    Convenciones de color en las gráficas:
#        X = rojo
#        Y = negro
#        Z = azul
#    """
#
#    # ─────────────────────────────────────────────────────────────────────
#    # 1. one_for_all
#    # ─────────────────────────────────────────────────────────────────────
#    print("\n=== EJEMPLO 1: one_for_all ===")
#    net_one = OscillatorNetwork(
#        n_oscillators=5,
#        modo="one_for_all",
#        seed=111,
#        self_loops=False   # sin autoconexión
#    )
#    # Solo canal Y (negro)
#    net_one.build(channels=('y',))
#
#    M_one = net_one.tuple_adjacency_matrix()
#    print_matrix_literal(M_one)
#
#    net_one.plot(
#        figsize=(6, 6),
#        radius=1.2,
#        node_radius=0.11,
#        arc_rad=0.22,
#        lw=1.8
#    )
#
#    # ─────────────────────────────────────────────────────────────────────
#    # 2. random
#    # ─────────────────────────────────────────────────────────────────────
#    print("\n=== EJEMPLO 2: random ===")
#    net_rand = OscillatorNetwork(
#        n_oscillators=5,
#        osc_in=2,          # 2 entradas por oscilador
#        osc_out=2,         # 2 salidas por oscilador
#        modo="random",
#        seed=222,
#        self_loops=False   # sin autoconexión
#    )
#    # Conecta usando canales X (rojo) e Y (negro)
#    net_rand.build(channels=('x', 'y'))
#
#    M_rand = net_rand.tuple_adjacency_matrix()
#    print_matrix_literal(M_rand)
#
#    net_rand.plot(
#        figsize=(6, 6),
#        radius=1.2,
#        node_radius=0.11,
#        arc_rad=0.22,
#        lw=1.8
#    )
#
    # ─────────────────────────────────────────────────────────────────────
    # 3. anillo
    # ─────────────────────────────────────────────────────────────────────
    print("\n=== EJEMPLO 3: anillo ===")
    net_ring = OscillatorNetwork(
        n_oscillators=5,
        osc_out=3,         # define cuántos vecinos conecta (adelante/atrás)
        modo="random",
        seed=333,
        self_loops=False   # sin autoconexión
    )
    # Por ejemplo, canales X (rojo) y Z (azul)
    net_ring.build(channels=("z","y"))

    M_ring = net_ring.tuple_adjacency_matrix()
    print_matrix_literal(M_ring)

    net_ring.plot(
        figsize=(6, 6),
        radius=1.2,
        node_radius=0.11,
        arc_rad=0.22,
        lw=1.8
    )

    # ─────────────────────────────────────────────────────────────────────
    # 4. manual
    # ─────────────────────────────────────────────────────────────────────
    #print("\n=== EJEMPLO 4: manual ===")
    # Matriz manual M_manual:
    # Fila i = receptor osc(i+1)
    # Columna j = fuente   osc(j+1)
    # Cada tupla es (bx,by,bz).
    # Aquí sólo usamos canal Y (=1 en la segunda posición).
        #      osc1        osc2        osc3        osc4        osc5   ← fuentes
    #M_manual = [
    #    [(0,0,0), (0,0,0), (0,0,0), (0,0,0), (0,1,0)],
    #    [(0,1,0), (0,0,0), (0,0,0), (0,0,0), (0,1,0)],
    #    [(0,0,0), (0,1,0), (0,0,0), (0,0,0), (0,1,0)],
    #    [(0,0,0), (0,0,0), (0,1,0), (0,0,0), (0,1,0)],
    #    [(0,0,0), (0,0,0), (0,0,0), (0,1,0), (0,0,0)]
    #]
#
    #net_manual = OscillatorNetwork(
    #    n_oscillators=5,
    #    modo="manual",
    #    seed=444,
    #    self_loops=False   # sin autoconexión
    #)
    #net_manual.set_from_tuple_matrix(M_manual)
#
    ## Confirmamos la misma matriz (puede cambiar si self_loops recortara algo)
    #M_manual_effective = net_manual.tuple_adjacency_matrix()
    #print_matrix_literal(M_manual_effective)
#
    #net_manual.plot(
    #    figsize=(6, 6),
    #    radius=1.2,
    #    node_radius=0.11,
    #    arc_rad=0.22,
    #    lw=1.8
    #)
#

if __name__ == "__main__":
    main()
