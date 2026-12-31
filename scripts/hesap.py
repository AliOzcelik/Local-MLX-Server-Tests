"""Exact arithmetic for ./bilig belge. The model writes HESAP lines, this file computes them."""

import ast, operator, re
from fractions import Fraction

MARK = "HESAP:"
SPAN = re.compile(r"s[üu]re\(\s*(\d{1,2})[.:](\d\d)\s*[,;-]\s*(\d{1,2})[.:](\d\d)\s*\)", re.I)
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def minutes(m):
    a, b, c, d = map(int, m.groups())
    if a > 24 or c > 24 or b > 59 or d > 59:
        raise ValueError("saat")
    if (a, b) == (c, d):
        raise ValueError("Başlangıç ve bitiş aynı")
    # An end before the start means the interval crosses midnight.
    return str((c * 60 + d - a * 60 - b) % 1440)


def compute(text):
    """Numbers, + - * / ( ) and sure(HH:MM, HH:MM) in minutes. Anything else is rejected."""
    if len(text) > 500:
        raise ValueError("uzun")
    text = SPAN.sub(minutes, text)
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(r"(?<![\d.,])[1-9]\d{0,2}(?:\.\d{3})+(?![\d.])", lambda m: m[0].replace(".", ""), text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    if not re.fullmatch(r"[\d\s.+*/()-]+", text) or "**" in text or "//" in text:
        raise ValueError("ifade")

    def walk(n):
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -walk(n.operand)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return Fraction(str(n.value))
        raise ValueError("ifade")

    try:
        return walk(ast.parse(text.strip(), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, RecursionError) as e:
        raise ValueError("ifade") from e


def note(text):
    """Say so when an interval was read as crossing midnight, since swapped times look the same."""
    late = any((int(a), int(b)) > (int(c), int(d)) for a, b, c, d in SPAN.findall(text))
    return " (bitiş başlangıçtan önce yazıldı, ertesi gün sayıldı)" if late else ""


def turkish(x):
    text = f"{float(round(x, 4)):,.4f}".rstrip("0").rstrip(".")
    return text.translate(str.maketrans(",.", ".,"))


def requests(text):
    """Expressions the model asked for, without anything it guessed after an equals sign."""
    lines = [l.strip().strip("*`") for l in text.splitlines()]
    return [l[len(MARK) :].partition("=")[0].strip(" *`") for l in lines if l.startswith(MARK)]


def hide(text):
    """Remove HESAP lines from streamed text. Hold back a last line that may still become one."""
    lines = text.split("\n")
    keep = [l for l in lines[:-1] if not l.strip().strip("*`").startswith(MARK)]
    last = lines[-1].strip().strip("*`")
    if not (last.startswith(MARK) or (lines[-1] and MARK.startswith(last))):
        keep.append(lines[-1])
    elif keep:
        keep.append("")
    return "\n".join(keep)
