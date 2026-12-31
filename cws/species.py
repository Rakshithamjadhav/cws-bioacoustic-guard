"""Single source of truth for species metadata (config/species_config.json)."""
import json
import re
from functools import lru_cache
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "species_config.json"


@lru_cache(maxsize=4)
def _load(path: str) -> tuple:
    return tuple(json.loads(Path(path).read_text())["species"])


def load_species(path=None) -> list:
    return list(_load(str(path or CONFIG_PATH)))


def _names(entry: dict) -> set:
    """Canonical scientific name plus the genus/species synonyms listed in xc_queries."""
    out = {entry["scientific_name"].lower()}
    for q in entry.get("xc_queries", []):
        m = re.match(r"gen:(\w+)\s+sp:(\w+)", q)
        if m:
            out.add(f"{m.group(1)} {m.group(2)}".lower())
    return out


def resolve(name: str, path=None):
    """Find the config entry for a scientific name or a known synonym (case-insensitive), else None."""
    key = (name or "").strip().lower()
    for e in load_species(path):
        if key in _names(e):
            return e
    return None


REGIONAL_PATH = CONFIG_PATH.parent / "regional_birds.json"


@lru_cache(maxsize=1)
def regional_config() -> dict:
    return json.loads(REGIONAL_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def ghats_names() -> frozenset:
    """Lower-case names of the Ghats allowlist, including the labels BirdNET uses for the same birds."""
    cfg = regional_config()
    own = {e["scientific_name"].lower() for e in load_species() if e.get("group") == "birds" and {"Western Ghats", "Eastern Ghats"} & set(e.get("regions", []))}
    return frozenset({e["scientific_name"].lower() for e in cfg["allowlist"]} | {k.lower() for k in cfg.get("synonyms", {})} | own)


@lru_cache(maxsize=1)
def _target_names() -> frozenset:
    cfg = regional_config()
    t = {e["scientific_name"].lower() for e in cfg["allowlist"] if e.get("l2_target")}
    return frozenset(t | {k.lower() for k, v in cfg.get("synonyms", {}).items() if v.lower() in t})


def is_ghats_target(name: str) -> bool:
    """Species eligible for the lower-confidence L2 rule: a deliberately smaller set than the L3 allowlist."""
    return (name or "").lower() in _target_names() or canonical_name(name).lower() in _target_names()


@lru_cache(maxsize=1)
def _non_birds() -> frozenset:
    return frozenset(n.lower() for n in regional_config().get("non_birds", []))


def is_non_bird(name: str) -> bool:
    return (name or "").lower() in _non_birds()


def on_ghats_list(name: str) -> bool:
    return (name or "").lower() in ghats_names() or canonical_name(name).lower() in ghats_names()


def canonical_name(name: str) -> str:
    e = resolve(name)
    return e["scientific_name"] if e else name


def iucn_status(name: str) -> str:
    """IUCN code from the config, or 'NE' when the species is not in our table."""
    e = resolve(name)
    return e["iucn_status"] if e else "NE"


def common_name(name: str) -> str:
    e = resolve(name)
    return e["common_name"] if e else ""


def priority_species(path=None) -> tuple:
    return tuple(e["scientific_name"] for e in load_species(path) if e.get("priority_review"))


def species_names(group=None) -> list:
    return [e["scientific_name"] for e in load_species() if group in (None, e["group"])]


def regions(name: str) -> list:
    e = resolve(name)
    return list(e.get("regions", [])) if e else []
