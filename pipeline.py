from functools import reduce
from typing import Callable, Any

def compose(*funcs: Callable) -> Callable:
    """Category theory composition: g ∘ f pipeline mapper."""
    return lambda initial: reduce(lambda acc, f: f(acc), funcs, initial)