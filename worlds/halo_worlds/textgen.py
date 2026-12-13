"""Seeded building blocks for synthetic records and free text. Every name and company here is made up."""

from __future__ import annotations

import datetime as dt
import random

FIRST = (
    "Ada Amara Anders Anika Arjun Beatriz Bram Callum Carmen Chidi Clara Dario Dalia Edda Elif Emeka Enzo Farah "
    "Felix Freya Gael Greta Hana Hugo Idris Ines Ivo Jalen Jorge Junia Kai Kavya Lars Leila Lior Lucia Mateo Mei "
    "Milan Nadia Naoki Nia Noor Odette Omar Oskar Paloma Pavel Priya Quinn Rafael Rhea Rosa Sami Selma Soren Tariq "
    "Thea Tomas Uma Vera Viktor Wren Xavi Yara Yusuf Zane Zofia"
).split()
LAST = (
    "Abara Acosta Bakker Banerjee Castillo Chen Dalgaard Delgado Ekström Falk Farouk Garza Haddad Halvorsen Ibarra "
    "Ito Jovanovic Kader Keller Lindqvist Lopes Madaki Marin Nakamura Novak Okafor Olsen Petrov Quiroga Rahman "
    "Reyes Sandoval Sato Tanaka Thorsen Ueda Vargas Vasquez Weller Xu Yilmaz Zamora Zielinski"
).split()
_CO_A = "Alder Brightwater Cobalt Dovetail Emberline Fernhill Granite Harborview Ironwood Juniper Kestrel Lanternworks Meridian Northgate Oakfield Pinecrest Quarry Redmoor Saltmarsh Tidewater Umberfield Vantage Westbrook Yarrow".split()
_CO_B = "Supply Logistics Studio Foods Labs Outfitters Hardware Textiles Robotics Partners Clinic Bakery Freight Design Systems Works Media Farms Optics Travel".split()
_CO_C = ("LLC", "Inc", "Co", "Group", "Ltd", "GmbH")

CATALOG = {
    "electronics": ["wireless earbuds", "USB-C dock", "mechanical keyboard", "portable monitor", "webcam", "bluetooth speaker"],
    "kitchen": ["cast iron skillet", "pour-over kettle", "chef's knife", "stand mixer bowl", "espresso tamper", "bamboo cutting board"],
    "apparel": ["rain jacket", "merino sweater", "trail running shoes", "canvas tote", "wool beanie", "linen shirt"],
    "home": ["desk lamp", "throw blanket", "wall shelf", "ceramic planter", "blackout curtains", "door mat"],
    "toys": ["wooden train set", "puzzle box", "building blocks", "plush fox", "kite", "marble run"],
    "outdoors": ["camping stove", "trekking poles", "dry bag", "headlamp", "hammock", "water filter"],
    "beauty": ["face serum", "shampoo bar", "hand cream", "beard oil", "clay mask", "lip balm set"],
    "books": ["field guide", "cookbook", "sketchbook", "atlas", "poetry collection", "graphic novel"],
}

_GREET = ("Hi,", "Hello,", "Hey there,", "Good morning,", "Hi team,", "To whom it may concern,", "hello -", "")
_SIGN = ("Thanks", "Thank you", "Best", "Regards", "Cheers", "thx", "Please advise", "")
_FILLER = (
    "I've been a customer for a while.", "Sorry for the long message.", "I'm writing from my phone so excuse typos.",
    "I already tried the help page.", "My partner said I should just write in.", "Not sure who handles this.",
    "I was traveling last week and only saw this now.", "This is the second time I'm writing.", "",
    "Hope you're having a good week.", "I don't need a call back, email is fine.",
)


def person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def email_for(rng: random.Random, name: str) -> str:
    first, last = name.lower().replace("ö", "o").split()[:2]
    style = rng.randrange(4)
    local = (f"{first}.{last}", f"{first[0]}{last}", f"{first}{rng.randrange(10, 99)}", f"{last}.{first}")[style]
    return f"{local}@{rng.choice(('example.com', 'example.org', 'example.net', 'mail.example.com'))}"


def company(rng: random.Random) -> str:
    return f"{rng.choice(_CO_A)} {rng.choice(_CO_B)} {rng.choice(_CO_C)}"


def product(rng: random.Random, category: str | None = None) -> tuple[str, str]:
    category = category or rng.choice(sorted(CATALOG))
    return category, rng.choice(CATALOG[category])


def sku(rng: random.Random) -> str:
    return "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3)) + f"-{rng.randrange(1000, 9999)}"


def price(rng: random.Random, low: int = 500, high: int = 40000) -> int:
    """Price in cents, with realistic endings."""
    cents = rng.choice((0, 0, 49, 50, 95, 99, 99, rng.randrange(100)))
    return rng.randrange(low // 100, high // 100) * 100 + cents


def money(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(cents) // 100:,}.{abs(cents) % 100:02d}"


def start_day(rng: random.Random) -> str:
    return (dt.date(2025, 1, 6) + dt.timedelta(days=rng.randrange(0, 1000))).isoformat()


def add_days(day: str, n: int) -> str:
    return (dt.date.fromisoformat(day) + dt.timedelta(days=n)).isoformat()


def days_between(earlier: str, later: str) -> int:
    return (dt.date.fromisoformat(later) - dt.date.fromisoformat(earlier)).days


def weekday(day: str) -> int:
    """Monday = 0 .. Sunday = 6."""
    return dt.date.fromisoformat(day).weekday()


def _typo(rng: random.Random, text: str) -> str:
    words = text.split(" ")
    spots = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not spots:
        return text
    i = rng.choice(spots)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.6 else w[:j] + w[j + 1:]
    return " ".join(words)


def message(rng: random.Random, core: str, name: str | None = None, extra: tuple[str, ...] = (), filler: tuple[str, ...] = _FILLER) -> str:
    """Wrap the meaningful sentence(s) in the clutter real messages carry: greeting, filler, sign-off, typos."""
    parts = [rng.choice(_GREET)]
    filler = [f for f in (rng.choice(filler), rng.choice(extra) if extra and rng.random() < 0.6 else "") if f]
    body = [core] + filler
    rng.shuffle(body) if rng.random() < 0.35 else None
    parts += body
    sign = rng.choice(_SIGN)
    if sign:
        parts.append(f"{sign}{',' if name and rng.random() < 0.7 else ''} {name.split()[0] if name and rng.random() < 0.7 else ''}".strip())
    text = " ".join(p for p in parts if p)
    if rng.random() < 0.3:
        text = _typo(rng, text)
    if rng.random() < 0.15:
        text = text.lower()
    return text
