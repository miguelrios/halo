"""Shorthand for writing declarations."""


def T(name): return ("f", "t", name)  # noqa: E704  a field of the target record
def P(name): return ("f", "p", name)  # noqa: E704  a field of the target's parent
def X(name): return ("f", "x", name)  # noqa: E704  a field of one child row
def R(name): return ("r", name)  # noqa: E704  a value from the rules tool
def C(value): return ("c", value)  # noqa: E704  a constant
def D(name): return ("d", name)  # noqa: E704  a derived value
def IN(name): return ("in", name)  # noqa: E704  an input


J = ("j",)
DEC = ("dec",)
TODAY = ("in", "today")
COUNT = ("count",)
IDS = ("ids",)
DECISION = ("decision", DEC, "dec", "Which rule decided")


def days(a, b): return ("days", a, b)  # noqa: E704
def both(a, b): return ("and", a, b)  # noqa: E704
def either(a, b): return ("or", a, b)  # noqa: E704
def when(labels, a, b=("c", 0)): return ("when", list(labels), a, b)  # noqa: E704
