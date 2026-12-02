"""Identidad de los nombres: sin distinguir mayúsculas en ASCII.

PDDL no distingue mayúsculas. HPDL tampoco, pero, como SIADEX, solo en las letras ASCII:
``PEÑA`` y ``Peña`` son nombres distintos. Como los nombres de PDDL son ASCII, plegar solo
las letras ASCII vale para los dos lenguajes, y el loader identifica así todos los nombres.
"""

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def fold(text: str) -> str:
    """El texto con las letras ASCII en minúsculas (las demás no cambian)."""
    return text.translate(_ASCII_LOWER)
