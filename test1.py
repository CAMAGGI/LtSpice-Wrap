# -*- coding: utf-8 -*-
import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Set

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch


@dataclass
class Oscillator:
    name: str
    inputs: Set[str] = field(default_factory=set)
    outputs: Set[str] = field(default_factory=set)


class OscillatorNetwork:
    def __init__(self, n_oscillators: int, osc_in: int, osc_out: int,
                 modo: str = "anillo", seed: int = 42):
        if n_oscillators < 2:
            raise ValueError("n_oscillators debe ser ≥ 2.")
        if osc_in < 2 or osc_out < 2:
            raise ValueError("osc_in y osc_out deben ser ≥ 2.")
        if osc_in > n_oscillators - 1 or osc_out > n_oscillators - 1:
            raise ValueError("osc_in/osc_out no pueden exceder n_oscillators-1.")

        # Con grados uniformes por nodo, debe cumplirse indeg = outdeg
        if osc_in != osc_out:
            raise ValueError("Se requiere osc_in == osc_out con grados uniformes por nodo.")

        self.n = n_oscillators
        self.osc_in = osc_in
        self.osc_out = osc_out
        self.modo = modo.lower().strip()
        self.rng = random.Random(seed)

        self.nodes: List[Oscillator] = [Oscillator(name=f"osc{i+1}") for i in range(self.n)]
        self.edges: List[Tuple[str, str]] = []  # (src, dst)

    # ── Utilidades ────────────────────────────────────────────────────────────
    @staticmethod
    def _name(i: int) -> str: return f"osc{i+1}"

    def _get_node(self, name: str) -> Oscillator:
        return self.nodes[int(name.replace("osc", "")) - 1]

    def _add_edge(self, src: str, dst: str) -> None:
        if src == dst:  # sin self-loops
            return
        if (src, dst) in self.edges:
            return
        self.edges.append((src, dst))
        self._get_node(src).outputs.add(dst)
        self._get_node(dst).inputs.add(src)

    def connections_list(self) -> List[List[str]]:
        return [[s, d] for (s, d) in self.edges]

    # ── NUEVO: Matriz de adyacencia ──────────────────────────────────────────
    def adjacency_matrix(self) -> List[List[int]]:
        """
        Retorna la matriz de adyacencia M (n x n) con:
        M[i][j] = 1 si existe arista osc(i+1) -> osc(j+1), en otro caso 0.
        Filas: salidas del nodo i. Columnas: entradas al nodo j.
        """
        idx: Dict[str, int] = {self._name(i): i for i in range(self.n)}
        M = [[0 for _ in range(self.n)] for _ in range(self.n)]
        for (src, dst) in self.edges:
            i = idx[src]
            j = idx[dst]
            M[i][j] = 1
        return M

    def print_adjacency(self, header: bool = True) -> None:
        """Imprime la matriz de adyacencia con 0/1."""
        M = self.adjacency_matrix()
        labels = [self._name(i) for i in range(self.n)]
        if header:
            print("    " + " ".join(f"{lab:>5s}" for lab in labels))
        for i, row in enumerate(M):
            if header:
                print(f"{labels[i]:>4s} " + " ".join(f"{v:>5d}" for v in row))
            else:
                print(" ".join(str(v) for v in row))

    # ── Topologías ───────────────────────────────────────────────────────────
    def build_ring_general(self) -> None:
        # Distribuye osc_out en sucesores y predecesores
        k_f = (self.osc_out + 1) // 2
        k_b = self.osc_out // 2
        for i in range(self.n):
            src = self._name(i)
            for s in range(1, k_f + 1):
                dst = self._name((i + s) % self.n)
                self._add_edge(src, dst)
            for b in range(1, k_b + 1):
                dst = self._name((i - b) % self.n)
                self._add_edge(src, dst)

    def build_random_degree_exact(self, max_restarts: int = 200) -> None:
        n = self.n
        target_in = {self._name(i): self.osc_in for i in range(n)}
        target_out = {self._name(i): self.osc_out for i in range(n)}

        for _attempt in range(max_restarts):
            # reset
            self.edges.clear()
            for v in self.nodes:
                v.inputs.clear(); v.outputs.clear()

            out_stubs = [self._name(i) for i in range(n) for _ in range(target_out[self._name(i)])]
            in_stubs  = [self._name(i) for i in range(n) for _ in range(target_in[self._name(i)])]
            self.rng.shuffle(out_stubs)
            self.rng.shuffle(in_stubs)

            ok = True
            used_pairs: Set[Tuple[str, str]] = set()
            for s in range(len(out_stubs)):
                src = out_stubs[s]
                dst = in_stubs[s]
                if src == dst or (src, dst) in used_pairs:
                    swapped = False
                    for t in range(s + 1, len(out_stubs)):
                        alt_dst = in_stubs[t]
                        alt_src = out_stubs[t]
                        if src != alt_dst and (src, alt_dst) not in used_pairs \
                           and alt_src != dst and (alt_src, dst) not in used_pairs:
                            in_stubs[s], in_stubs[t] = in_stubs[t], in_stubs[s]
                            dst = in_stubs[s]
                            swapped = True
                            break
                    if not swapped:
                        ok = False
                        break
                used_pairs.add((src, dst))
                self._add_edge(src, dst)

            if ok and self._check_degrees_exact():
                return
        raise RuntimeError("No fue posible construir la red aleatoria cumpliendo grados exactos.")

    def _check_degrees_exact(self) -> bool:
        return all(len(n.inputs) == self.osc_in and len(n.outputs) == self.osc_out for n in self.nodes)

    def build(self) -> None:
        if self.modo == "anillo":
            self.build_ring_general()
        elif self.modo == "random":
            self.build_random_degree_exact()
        else:
            raise ValueError("modo debe ser 'anillo' o 'random'.")

    # ── Visualización ────────────────────────────────────────────────────────
    def _circular_layout(self, radius: float = 1.0):
        return {self._name(i): (math.cos(2*math.pi*i/self.n)*radius,
                                math.sin(2*math.pi*i/self.n)*radius)
                for i in range(self.n)}

    def plot(self, figsize=(7, 7), radius=1.0, node_radius: float = 0.1, arc_rad: float = 0.18) -> None:
        pos = self._circular_layout(radius=radius)
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_aspect('equal'); ax.axis('off')

        # nodos
        for name, (x, y) in pos.items():
            ax.add_patch(Circle((x, y), node_radius, fill=False, linewidth=2, zorder=3))
            ax.text(x, y, name, ha='center', va='center', fontsize=10, zorder=4)

        # aristas (curvatura para pares opuestos)
        present = set(self.edges)
        drawn = set()

        def arrow(start, end, curved=0.0):
            x1, y1 = start; x2, y2 = end
            vx, vy = x2 - x1, y2 - y1
            L = math.hypot(vx, vy)
            if L == 0: return
            ux, uy = vx/L, vy/L
            s = (x1 + ux*node_radius, y1 + uy*node_radius)
            e = (x2 - ux*node_radius, y2 - uy*node_radius)
            ax.add_patch(FancyArrowPatch(
                s, e, arrowstyle='->', mutation_scale=12, linewidth=1.6,
                connectionstyle=f"arc3,rad={curved}", zorder=2
            ))

        for (src, dst) in self.edges:
            pair = tuple(sorted([src, dst]))
            if pair in drawn:
                continue
            p1, p2 = pos[src], pos[dst]
            if (src, dst) in present and (dst, src) in present:
                arrow(p1, p2, curved=+arc_rad)
                arrow(p2, p1, curved=+arc_rad)
            elif (src, dst) in present:
                arrow(p1, p2, curved=0.0)
            elif (dst, src) in present:
                arrow(p2, p1, curved=0.0)
            drawn.add(pair)

        margin = radius + max(0.35, node_radius*3)
        ax.set_xlim(-margin, margin); ax.set_ylim(-margin, margin)
        ax.set_title(f"Red de osciladores ({self.modo}) | n={self.n} | indeg=outdeg={self.osc_out}")
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Ejemplo de uso
# ─────────────────────────────────────────────────────────────────────────────

def main():
    n_oscillators = 15
    osc_in = 3
    osc_out = 3
    modo = "anillo"   # 'anillo' o 'random'

    net = OscillatorNetwork(n_oscillators, osc_in, osc_out, modo=modo, seed=123)
    net.build()

    # Conexiones y matriz
    print("Conexiones (lista de listas):")
    for s, d in net.connections_list():
        print([s, d])

    print("\nMatriz de adyacencia (filas: src, columnas: dst):")
    net.print_adjacency(header=True)

    # Visual
    net.plot(figsize=(7, 7), radius=1.1, node_radius=0.1, arc_rad=0.22)


if __name__ == "__main__":
    main()
