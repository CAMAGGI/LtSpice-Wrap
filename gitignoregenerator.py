#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from pathlib import Path


def find_spice_subdirs(spice_dir: Path):
    """
    Devuelve las subcarpetas de 'spice' que cumplen el patrón:
    20xxxxxx_xxxxxx (x = dígito).
    """
    pattern = re.compile(r"^20\d{6}_\d{6}$")
    return sorted(
        d for d in spice_dir.iterdir()
        if d.is_dir() and pattern.match(d.name)
    )


def write_gitignore(spice_dir: Path, dirs):
    """
    Crea o sobrescribe spice/.gitignore con reglas para ignorar
    todas las carpetas encontradas.
    """
    gitignore_path = spice_dir / ".gitignore"

    lines = [
        "# Ignorar subcarpetas de simulaciones en 'spice'\n",
        "# Coinciden con el patrón 20xxxxxx_xxxxxx\n",
    ]
    for d in dirs:
        # Cada entrada ignora la carpeta completa
        lines.append(f"/{d.name}/\n")

    gitignore_path.write_text("".join(lines), encoding="utf-8")
    print(f".gitignore generado en {gitignore_path} con {len(dirs)} entradas.")


def main():
    spice_dir = Path("spice")

    if not spice_dir.is_dir():
        raise SystemExit(f"No existe la carpeta '{spice_dir.resolve()}'")

    dirs = find_spice_subdirs(spice_dir)

    if not dirs:
        raise SystemExit("No se encontraron subcarpetas con patrón 20xxxxxx_xxxxxx en 'spice'.")

    write_gitignore(spice_dir, dirs)


if __name__ == "__main__":
    main()
