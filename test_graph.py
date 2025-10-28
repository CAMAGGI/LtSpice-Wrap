# -*- coding: utf-8 -*-
import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Set, Optional

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch


# ─────────────────────────────────────────────────────────────────────────────
# Modelo
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Oscillator:
    name: str
    inputs: Set[str] = field(default_factory=set)   # nombres de nodos que entran (independiente de canal)
    outputs: Set[str] = field(default_factory=set)  # nombres de nodos que salen (independiente de canal)


class OscillatorNetwork:
    """
    Red de osciladores con soporte de conexiones canalizadas:
      - Canales: 'x', 'y', 'z' (mapean a X, Y, Z).
      - Matriz de entrada NxN con tuplas (bx,by,bz) ∈ {0,1}^3:
          fila i (receptor), columna j (fuente).
          p.ej. M[i][j]=(1,0,1) => osc(i+1) recibe X y Z desde osc(j+1).
      - Soporta self-loops (i==j) y múltiples canales entre un mismo par.
    """
    def __init__(self,
                 n_oscillators: int,
                 osc_in: Optional[int] = None,
                 osc_out: Optional[int] = None,
                 modo: str = "manual",
                 seed: int = 42):
        if n_oscillators < 1:
            raise ValueError("n_oscillators debe ser ≥ 1.")
        self.n = n_oscillators
        self.osc_in  = osc_in
        self.osc_out = osc_out
        self.modo = modo.lower().strip()
        self.rng = random.Random(seed)

        self.nodes: List[Oscillator] = [Oscillator(name=f"osc{i+1}") for i in range(self.n)]
        # edges canalizadas: (src, dst, ch) con ch ∈ {'x','y','z'}
        self.edges_ch: List[Tuple[str, str, str]] = []

    # ── Utilidades de nombres ────────────────────────────────────────────────
    @staticmethod
    def _name(i: int) -> str:
        return f"osc{i+1}"

    def _get_node(self, name: str) -> Oscillator:
        return self.nodes[int(name.replace("osc", "")) - 1]

    # ── API de aristas canalizadas ───────────────────────────────────────────
    def _add_edge_ch(self, src: str, dst: str, ch: str) -> None:
        """Agrega arista canalizada (permite self-loop y múltiples canales)."""
        ch = ch.lower()
        if ch not in ("x", "y", "z"):
            raise ValueError(f"Canal inválido: {ch}")
        if (src, dst, ch) in self.edges_ch:
            return
        self.edges_ch.append((src, dst, ch))
        self._get_node(src).outputs.add(dst)
        self._get_node(dst).inputs.add(src)

    def connections_list(self) -> List[Tuple[str, str, str]]:
        """Lista de aristas canalizadas [(src, dst, ch), ...]."""
        return list(self.edges_ch)

    # ── Matrices ─────────────────────────────────────────────────────────────
    def set_from_tuple_matrix(self, M: List[List[Tuple[int, int, int]]]) -> None:
        """
        Define la red a partir de la matriz NxN de tuplas (bx, by, bz).
        Fila i = receptor (dst), columna j = fuente (src).
        """
        if not isinstance(M, list) or len(M) != self.n:
            raise ValueError("La matriz debe ser una lista NxN de tuplas (bx,by,bz).")
        for row in M:
            if not isinstance(row, list) or len(row) != self.n:
                raise ValueError("La matriz debe ser NxN.")
        # reset
        self.edges_ch.clear()
        for v in self.nodes:
            v.inputs.clear(); v.outputs.clear()

        for i in range(self.n):         # receptor
            dst = self._name(i)
            for j in range(self.n):     # fuente
                src = self._name(j)
                bx, by, bz = M[i][j]
                if bx not in (0,1) or by not in (0,1) or bz not in (0,1):
                    raise ValueError(f"Valores no binarios en M[{i}][{j}]: {M[i][j]}")
                if bx == 1: self._add_edge_ch(src, dst, "x")
                if by == 1: self._add_edge_ch(src, dst, "y")
                if bz == 1: self._add_edge_ch(src, dst, "z")

    def tuple_adjacency_matrix(self) -> List[List[Tuple[int, int, int]]]:
        """
        Retorna matriz NxN de tuplas (bx,by,bz) con presencia 0/1 por canal.
        Fila i=dst, Columna j=src.
        """
        idx: Dict[str, int] = {self._name(k): k for k in range(self.n)}
        M = [[(0,0,0) for _ in range(self.n)] for _ in range(self.n)]
        # acumulación por canal
        acc = [[{"x":0,"y":0,"z":0} for _ in range(self.n)] for _ in range(self.n)]
        for (src, dst, ch) in self.edges_ch:
            i = idx[dst]; j = idx[src]
            acc[i][j][ch] = 1
        for i in range(self.n):
            for j in range(self.n):
                d = acc[i][j]
                M[i][j] = (d["x"], d["y"], d["z"])
        return M

    def print_tuple_adjacency(self, header: bool = True) -> None:
        """Imprime la matriz de tuplas (bx,by,bz)."""
        M = self.tuple_adjacency_matrix()
        labels = [self._name(i) for i in range(self.n)]
        if header:
            print(" " * 8 + " ".join(f"{lab:^13s}" for lab in labels))
        for i, row in enumerate(M):
            if header:
                print(f"{labels[i]:>6s} " + " ".join(f"{str(t):>13s}" for t in row))
            else:
                print(" ".join(str(t) for t in row))

    # ── Construcciones clásicas (opcional, canal por defecto 'y') ────────────
    def build_ring_general(self, channel_default: str = "y") -> None:
        """Mantiene compatibilidad; usa canal 'y' por defecto."""
        k_f = (self.osc_out + 1) // 2
        k_b = self.osc_out // 2
        for i in range(self.n):
            src = self._name(i)
            for s in range(1, k_f + 1):
                dst = self._name((i + s) % self.n)
                self._add_edge_ch(src, dst, channel_default)
            for b in range(1, k_b + 1):
                dst = self._name((i - b) % self.n)
                self._add_edge_ch(src, dst, channel_default)

    def build_random_degree_exact(self, channel_default: str = "y", max_restarts: int = 200) -> None:
        """Versión canalizada: asigna canal_default a todas las aristas generadas."""
        if self.osc_in is None or self.osc_out is None:
            raise ValueError("osc_in/osc_out deben definirse para construcción aleatoria.")
        n = self.n
        target_in  = {self._name(i): self.osc_in  for i in range(n)}
        target_out = {self._name(i): self.osc_out for i in range(n)}

        for _attempt in range(max_restarts):
            # reset
            self.edges_ch.clear()
            for v in self.nodes:
                v.inputs.clear(); v.outputs.clear()

            out_stubs = [self._name(i) for i in range(n) for _ in range(target_out[self._name(i)])]
            in_stubs  = [self._name(i) for i in range(n) for _ in range(target_in[self._name(i)])]
            self.rng.shuffle(out_stubs)
            self.rng.shuffle(in_stubs)

            ok = True
            used_pairs: Set[Tuple[str, str]] = set()
            for s in range(len(out_stubs)):
                src = out_stubs[s]; dst = in_stubs[s]
                if (src, dst) in used_pairs:
                    swapped = False
                    for t in range(s + 1, len(out_stubs)):
                        alt_dst = in_stubs[t]; alt_src = out_stubs[t]
                        if (src, alt_dst) not in used_pairs and (alt_src, dst) not in used_pairs:
                            in_stubs[s], in_stubs[t] = in_stubs[t], in_stubs[s]
                            dst = in_stubs[s]; swapped = True; break
                    if not swapped:
                        ok = False; break
                used_pairs.add((src, dst))
                self._add_edge_ch(src, dst, channel_default)

            if ok and self._check_degrees_exact():
                return
        raise RuntimeError("No fue posible construir la red aleatoria cumpliendo grados exactos.")

    def _check_degrees_exact(self) -> bool:
        if self.osc_in is None or self.osc_out is None:
            return True
        return all(len(n.inputs) == self.osc_in and len(n.outputs) == self.osc_out for n in self.nodes)

    def build(self) -> None:
        if self.modo == "anillo":
            self.build_ring_general()
        elif self.modo == "random":
            self.build_random_degree_exact()
        elif self.modo == "manual":
            # nada: esperar a set_from_tuple_matrix(...)
            pass
        else:
            raise ValueError("modo debe ser 'anillo', 'random' o 'manual'.")

    # ── Visualización ────────────────────────────────────────────────────────
    def _circular_layout(self, radius: float = 1.0) -> Dict[str, Tuple[float, float]]:
        return {self._name(i): (math.cos(2*math.pi*i/self.n)*radius,
                                math.sin(2*math.pi*i/self.n)*radius)
                for i in range(self.n)}

   # ── Visualización (flechas curvas por canal) ────────────────────────────────
    def plot(self, figsize=(7, 7), radius=1.0, node_radius: float = 0.1,
            arc_rad: float = 0.18, lw: float = 1.8) -> None:
        """
        Dibuja nodos en círculo y aristas con flechas curvas.
        - Colores por canal: X=rojo, Y=verde, Z=azul.
        - Curvaturas separadas por canal para que no se solapen.
        - Si existen ambas direcciones entre un par, se dibujan ambas.
        - Self-loops visibles con arco local.
        """
        import math
        from matplotlib.patches import Circle, FancyArrowPatch
        import matplotlib.pyplot as plt

        pos = self._circular_layout(radius=radius)
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_aspect('equal'); ax.axis('off')

        # Nodos
        for name, (x, y) in pos.items():
            ax.add_patch(Circle((x, y), node_radius, fill=False, linewidth=2, zorder=3))
            ax.text(x, y, name, ha='center', va='center', fontsize=10, zorder=4)

        # Colores por canal y radios base (separación por canal)
        ch_color = {"x": "red", "y": "green", "z": "blue"}
        # para parecerse al estilo antiguo: Y centrado, X curvatura +, Z curvatura −
        ch_rad   = {"x": +arc_rad, "y": 0.0, "z": -arc_rad}

        # Para pares bidireccionales de un mismo canal, agrega un pequeño delta
        # para separar aún más las dos flechas opuestas.
        rad_delta_bidirect = 0.16

        # Agrupar por par y canal:
        # dict[(src, dst)] -> set('x','y','z')
        pair2chs = {}
        for (src, dst, ch) in self.edges_ch:
            pair2chs.setdefault((src, dst), set()).add(ch)

        def arrow(start, end, curved: float, color: str, z: int = 2):
            x1, y1 = start; x2, y2 = end
            vx, vy = x2 - x1, y2 - y1
            L = math.hypot(vx, vy)
            if L == 0:
                return
            ux, uy = vx / L, vy / L
            s = (x1 + ux * node_radius, y1 + uy * node_radius)
            e = (x2 - ux * node_radius, y2 - uy * node_radius)
            ax.add_patch(FancyArrowPatch(
                s, e, arrowstyle='->', mutation_scale=12, linewidth=lw, color=color,
                connectionstyle=f"arc3,rad={curved}", zorder=z
            ))

        def self_loop(center, color: str, base_rad: float):
            """Arco local sobre el propio nodo con color del canal."""
            x, y = center
            r = node_radius * 1.25
            s = (x + r, y)
            e = (x + r + 1e-6, y + 1e-6)  # evita L=0 exacto
            ax.add_patch(FancyArrowPatch(
                s, e, arrowstyle='->', mutation_scale=12, linewidth=lw, color=color,
                connectionstyle=f"arc3,rad={base_rad if base_rad != 0 else 0.8}", zorder=2
            ))

        # Conjunto auxiliar para no perder pares al evaluar bidireccionalidad
        all_pairs = set(pair2chs.keys())
        # Añadimos explícitamente el inverso para detectar bidireccionales fácilmente
        all_pairs |= {(b, a) for (a, b) in list(all_pairs)}

        # Recorremos todos los pares dirigidos presentes
        for (src, dst) in sorted(pair2chs.keys()):
            channels = sorted(pair2chs[(src, dst)])  # e.g., ['x','y']
            src_pos = pos[src]; dst_pos = pos[dst]

            for ch in channels:
                base_rad = ch_rad[ch]
                color = ch_color[ch]

                if src == dst:
                    # self-loop canalizado
                    self_loop(src_pos, color=color, base_rad=base_rad)
                    continue

                # ¿Existe la arista opuesta en el mismo canal?
                has_reverse_same_ch = (dst, src) in pair2chs and (ch in pair2chs[(dst, src)])

                if has_reverse_same_ch:
                    # Dibuja ambas direcciones con un pequeño delta adicional
                    arrow(src_pos, dst_pos, curved=base_rad + rad_delta_bidirect, color=color)
                    # la opuesta se dibujará cuando el bucle pase por (dst,src, ch),
                    # con el mismo delta; no duplicamos aquí.
                else:
                    # Solo esta dirección
                    arrow(src_pos, dst_pos, curved=base_rad, color=color)

        # Ahora dibujar el "lado opuesto" para los casos bidireccionales en el mismo canal
        for (dst, src) in sorted(pair2chs.keys()):
            channels = sorted(pair2chs[(dst, src)])
            dst_pos = pos[dst]; src_pos = pos[src]
            for ch in channels:
                base_rad = ch_rad[ch]; color = ch_color[ch]
                has_reverse_same_ch = (src, dst) in pair2chs and (ch in pair2chs[(src, dst)])
                if src == dst:
                    continue
                if has_reverse_same_ch:
                    # Completa la pareja opuesta con el mismo delta
                    arrow(dst_pos, src_pos, curved=base_rad + rad_delta_bidirect, color=color)

        margin = radius + max(0.35, node_radius * 3)
        ax.set_xlim(-margin, margin); ax.set_ylim(-margin, margin)
        ax.set_title("Red de osciladores (flechas curvas) — X=rojo, Y=verde, Z=azul")
        # Leyenda mínima
        import matplotlib.lines as mlines
        leg = [
            mlines.Line2D([], [], color=ch_color['x'], lw=lw, label='Canal X'),
            mlines.Line2D([], [], color=ch_color['y'], lw=lw, label='Canal Y'),
            mlines.Line2D([], [], color=ch_color['z'], lw=lw, label='Canal Z'),
        ]
        ax.legend(handles=leg, loc="upper left", frameon=True, fontsize=9)
        plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Ejemplo de uso con matriz de tuplas
# ─────────────────────────────────────────────────────────────────────────────
   # Matriz NxN de tuplas (bx,by,bz). Fila=receptor, Columna=fuente.
   # Ejemplo N=5 con varias combinaciones y self-loops.
def main():
    M = [
        #      osc1        osc2        osc3        osc4        osc5   ← fuentes
        [(0,0,0), (0,0,0), (0,0,0),(0,0,0),(0,1,0)],  # osc2 recibe y_osc1
        [(0,1,0), (0,0,0), (0,0,0),(0,0,0),(0,1,0)],  # osc1 recibe x_osc1 y y_osc3
        [(0,0,0), (0,1,0), (0,0,0),(0,0,0),(0,1,0)],
        [(0,0,0), (0,0,0), (0,1,0),(0,0,0),(0,1,0)],
        [(0,0,0), (0,0,0), (0,0,0),(0,1,0),(0,0,0)] # osc5 ← X2, Y3, Z4, X5(self),Z5(self)
    ]
    n = len(M)

    net = OscillatorNetwork(n_oscillators=n, modo="manual")
    net.set_from_tuple_matrix(M)

    print("Matriz (bx,by,bz):")
    net.print_tuple_adjacency(header=True)

    print("\nAristas canalizadas (src, dst, ch):")
    for e in net.connections_list():
        print(e)

    # Visualización
    net.plot(figsize=(8, 8), radius=1.25, node_radius=0.11, arc_rad=0.22)


#def main():
#    n_osc = 4       # cantidad de osciladores
#    indeg_outdeg = 2 # cada nodo se conecta a 1 vecino hacia adelante y 1 hacia atrás
#    net = OscillatorNetwork(
#        n_oscillators=n_osc,
#        osc_in=indeg_outdeg,
#        osc_out=indeg_outdeg,
#        modo="random",
#        seed=123
#    )
#    net.build()                       # genera el anillo en canal Y
#    net.print_tuple_adjacency()       # muestra la matriz (bx,by,bz)
#    net.plot(figsize=(7,7), radius=1.2, node_radius=0.1, arc_rad=0.22)
#    
if __name__ == "__main__":
    main()
