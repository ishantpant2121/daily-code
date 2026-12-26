"""Read explicit mappings so services can test configuration without process mutations."""
import math
from collections.abc import Mapping

def env_bool(values: Mapping[str,str], key: str, *, default: bool | None = None) -> bool:
    if key not in values:
        if default is None: raise ValueError(f"{key} is required")
        return default
    text = values[key].strip().lower()
    if text in {"true","1","yes","on"}: return True
    if text in {"false","0","no","off"}: return False
    raise ValueError(f"{key} must be a boolean")

def env_int(values: Mapping[str,str], key: str, *, minimum: int, maximum: int,
            default: int | None = None) -> int:
    if minimum > maximum: raise ValueError("invalid bounds")
    try:
        value = int(values[key]) if key in values else default
    except ValueError:
        raise ValueError(f"{key} must be an integer") from None
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} outside allowed range")
    return value


def env_float(values: Mapping[str, str], key: str, *, minimum: float, maximum: float,
              default: float | None = None) -> float:
    """Read a finite real configuration value within inclusive bounds."""
    if not all(math.isfinite(x) for x in (minimum, maximum)) or minimum > maximum:
        raise ValueError("invalid bounds")
    try:
        raw = values[key] if key in values else default
        if raw is None or isinstance(raw, bool):
            raise ValueError
        value = float(raw)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{key} must be a finite number") from None
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{key} outside allowed range")
    return value


def env_choice(values: Mapping[str, str], key: str, *, choices: tuple[str, ...],
               default: str | None = None) -> str:
    """Read an exact allowed choice without echoing invalid input."""
    if not choices or not all(isinstance(choice, str) and choice for choice in choices):
        raise ValueError("choices must be nonempty strings")
    value = values.get(key, default)
    if value not in choices:
        raise ValueError(f"{key} is not an allowed choice")
    return value
