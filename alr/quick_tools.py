"""Everyday Tier-0 tools that only compute on their input: no files, no
network, no subprocesses. Safe over HTTP. alr/commands.py decides when a
request is one of these; invalid input raises ToolInputError.
"""
from __future__ import annotations

import ast
import base64
import binascii
import hashlib
import math
import operator
import re
import secrets
import string
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict
from urllib.parse import quote, unquote


class ToolInputError(ValueError):
    pass


# --- Calculator --------------------------------------------------------
MAX_EXPRESSION = 200
MAX_POWER_BITS = 4096  # "9**9**9" must not hang the server

_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round}


def _power(a, b):
    if abs(b) * max(1, math.log2(abs(a) + 1)) > MAX_POWER_BITS:
        raise ToolInputError("number too large")
    return a ** b


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Mod: operator.mod, ast.Pow: _power, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and len(node.args) == 1 and not node.keywords):
        return _FUNCS[node.func.id](_eval(node.args[0]))
    raise ToolInputError("not plain arithmetic")


def format_number(value) -> str:
    if isinstance(value, complex) or (isinstance(value, float) and not math.isfinite(value)):
        raise ToolInputError("no real result")
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else f"{value:.12g}"
    return str(value)


def calculator(payload: Dict[str, Any]) -> str:
    text = str(payload.get("expression", "")).lower().strip()
    if not text or len(text) > MAX_EXPRESSION:
        raise ToolInputError("'expression' required (at most 200 characters)")
    num = r"(\d+(?:\.\d+)?)"
    text = re.sub(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?![\d,])", lambda m: m.group(1).replace(",", ""), text)
    text = re.sub(r"\bsquare root of\s+" + num, r"sqrt(\1)", text)
    text = re.sub(num + r"\s*(?:%|percent)\s+of\s+" + num, r"(\1*\2/100)", text)
    text = re.sub(num + r"\s*(?:%|percent)\s+off\s+" + num, r"(\2-\1*\2/100)", text)
    if "%" in text:
        raise ToolInputError("ambiguous percentage")  # "200 + 10%" has two readings
    for word, symbol in (("divided by", "/"), ("multiplied by", "*"), ("times", "*"), ("plus", "+"),
                         ("minus", "-"), ("mod", "%"), ("squared", "**2"), ("cubed", "**3")):
        text = re.sub(rf"\b{word}\b", symbol, text)
    text = re.sub(r"(?<=[\d)])\s*[x×]\s*(?=[\d(])", "*", text).replace("÷", "/").replace("^", "**")
    try:
        return format_number(_eval(ast.parse(text.strip(), mode="eval").body))
    except (SyntaxError, ArithmeticError, ValueError, TypeError, RecursionError, MemoryError) as e:
        raise ToolInputError(f"cannot calculate: {e}") from e


# --- Units -------------------------------------------------------------
# unit -> (dimension, size in the dimension's base unit)
_UNITS: Dict[str, tuple] = {}
for _dim, _table in {
    "length": {"mm millimeter millimetre": 0.001, "cm centimeter centimetre": 0.01, "m meter metre": 1,
               "km kilometer kilometre": 1000, "inch inches": 0.0254, "ft foot feet": 0.3048,
               "yd yard": 0.9144, "mi mile": 1609.344},
    "weight": {"mg milligram": 1e-6, "g gram": 0.001, "kg kilogram kilo": 1, "tonne": 1000,
               "oz ounce": 0.028349523125, "lb lbs pound": 0.45359237},
    "volume": {"ml milliliter millilitre": 0.001, "l liter litre": 1},
    "time": {"sec second": 1, "min minute": 60, "hr hour": 3600, "day": 86400, "week": 604800},
    "speed": {"kmh km/h kph": 1 / 3.6, "mph": 0.44704, "m/s": 1},
    "data": {"byte bytes": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
             "kib": 2 ** 10, "mib": 2 ** 20, "gib": 2 ** 30, "tib": 2 ** 40},
}.items():
    for _names, _size in _table.items():
        for _n in _names.split():
            _UNITS[_n] = (_dim, _size)
            if len(_n) > 2:
                _UNITS.setdefault(_n + "s", (_dim, _size))
_TEMPS = {"c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k"}


def unit_convert(payload: Dict[str, Any]) -> str:
    try:
        value = float(str(payload["value"]).replace(",", ""))
        src, dst = (str(payload[k]).lower().replace("°", "").strip() for k in ("from", "to"))
    except (KeyError, ValueError) as e:
        raise ToolInputError("'value', 'from' and 'to' required") from e
    if src in _TEMPS and dst in _TEMPS:
        s, d = _TEMPS[src], _TEMPS[dst]
        celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[s]
        out = {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[d]
    elif src in _UNITS and dst in _UNITS and _UNITS[src][0] == _UNITS[dst][0]:
        out = value * _UNITS[src][1] / _UNITS[dst][1]
    else:
        raise ToolInputError(f"cannot convert {src} to {dst}")
    return f"{format_number(value)} {src} = {format_number(float(f'{out:.8g}'))} {dst}"


# --- Dates -------------------------------------------------------------
def parse_date(text: str, upcoming: bool = False) -> date:
    """ISO or spelled-out months. 03/04/2026 is refused: its meaning depends
    on the country. Without a year: this year, or the next one if `upcoming`."""
    text = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", text.strip().lower().replace(",", " "))
    text = " ".join(text.split())
    today = date.today()
    relative = {"today": 0, "now": 0, "tomorrow": 1, "yesterday": -1}
    if text in relative:
        return today + timedelta(days=relative[text])
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    for fmt in ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
        try:
            found = datetime.strptime(f"{text} {today.year}", fmt).date()
            return found.replace(year=today.year + 1) if upcoming and found < today else found
        except ValueError:
            continue
    raise ToolInputError(f"unrecognised date: {text}")


def _long_date(d: date) -> str:
    return f"{d:%A}, {d.day} {d:%B %Y}"


def current_time(payload: Dict[str, Any]) -> str:
    zone = None
    place = str(payload.get("place") or "").strip().lower().replace(" ", "_")
    if place:
        from zoneinfo import ZoneInfo, available_timezones

        if place in ("utc", "gmt"):
            zone = timezone.utc
        else:
            names = [z for z in sorted(available_timezones()) if z.lower().rsplit("/", 1)[-1] == place and "/" in z]
            if not names:
                raise ToolInputError(f"unknown city or time zone: {place}")
            zone = ZoneInfo(names[0])
    now = datetime.now(zone) if zone else datetime.now().astimezone()
    return f"{_long_date(now.date())}, {now:%H:%M} {now.tzname()}"


def date_math(payload: Dict[str, Any]) -> str:
    try:
        if "offset_days" in payload:
            days = int(payload["offset_days"])
            return _long_date(date.today() + timedelta(days=days))
        if "weekday_of" in payload:
            return _long_date(parse_date(str(payload["weekday_of"])))
        start = parse_date(str(payload.get("start", "today")))
        end = parse_date(str(payload["end"]), upcoming="start" not in payload)
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        raise ToolInputError(str(e)) from e
    days = (end - start).days
    return f"{days} day{'' if abs(days) == 1 else 's'} ({_long_date(start)} to {_long_date(end)})"


def timestamp_convert(payload: Dict[str, Any]) -> str:
    try:
        value = int(payload["timestamp"])
        if value > 10 ** 11:  # milliseconds
            value //= 1000
        return f"{datetime.fromtimestamp(value, timezone.utc):%Y-%m-%d %H:%M:%S} UTC"
    except (KeyError, TypeError, ValueError, OverflowError, OSError) as e:
        raise ToolInputError(f"invalid timestamp: {e}") from e


# --- Text --------------------------------------------------------------
def _text(payload: Dict[str, Any]) -> str:
    text = payload.get("text") or payload.get("context_text")
    if not text:
        raise ToolInputError("'text' required")
    return str(text)


def text_stats(payload: Dict[str, Any]) -> str:
    text = _text(payload)
    return f"{len(text.split())} words, {len(text)} characters, {len(text.splitlines())} lines"


_TRANSFORMS = {
    "uppercase": str.upper,
    "lowercase": str.lower,
    "title case": string.capwords,
    "sort lines": lambda t: "\n".join(sorted(t.splitlines(), key=str.lower)),
    "unique lines": lambda t: "\n".join(dict.fromkeys(t.splitlines())),
    "base64 encode": lambda t: base64.b64encode(t.encode()).decode(),
    "base64 decode": lambda t: base64.b64decode(t.strip(), validate=True).decode(),
    "url encode": lambda t: quote(t, safe=""),
    "url decode": unquote,
    "md5": lambda t: hashlib.md5(t.encode()).hexdigest(),  # noqa: S324 - checksum on request
    "sha1": lambda t: hashlib.sha1(t.encode()).hexdigest(),  # noqa: S324
    "sha256": lambda t: hashlib.sha256(t.encode()).hexdigest(),
}


def text_transform(payload: Dict[str, Any]) -> str:
    fn = _TRANSFORMS.get(payload.get("action"))
    if fn is None:
        raise ToolInputError(f"'action' must be one of {sorted(_TRANSFORMS)}")
    try:
        return fn(_text(payload))
    except (binascii.Error, UnicodeError) as e:
        raise ToolInputError(f"cannot {payload['action']}: {e}") from e


_EXTRACT = {
    "emails": re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,8}"),
    "urls": re.compile(r"https?://[^\s<>\"')\]]+"),
}


def extract_items(payload: Dict[str, Any]) -> str:
    pattern = _EXTRACT.get(payload.get("kind"))
    if pattern is None:
        raise ToolInputError(f"'kind' must be one of {sorted(_EXTRACT)}")
    found = dict.fromkeys(m.rstrip(".,;:") for m in pattern.findall(_text(payload)))
    return "\n".join(found) or f"no {payload['kind']} found"


# --- Random ------------------------------------------------------------
def generate_id(payload: Dict[str, Any]) -> str:
    if payload.get("kind") != "password":
        return str(uuid.uuid4())
    try:
        length = int(payload.get("length") or 20)
    except (TypeError, ValueError) as e:
        raise ToolInputError("'length' must be an integer") from e
    if not 8 <= length <= 128:
        raise ToolInputError("password length must be 8 to 128")
    return "".join(secrets.choice(string.ascii_letters + string.digits + "-_!@#%") for _ in range(length))


QUICK_TOOLS = {
    "calculator": calculator,
    "unit_convert": unit_convert,
    "current_time": current_time,
    "date_math": date_math,
    "timestamp_convert": timestamp_convert,
    "text_stats": text_stats,
    "text_transform": text_transform,
    "extract_items": extract_items,
    "generate_id": generate_id,
}
