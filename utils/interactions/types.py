"""Interaction type vocabulary (aligned with FLOWR / FLOWR.root ProLIF lists)."""

from __future__ import annotations

# Full ProLIF-style names (subset used at train/eval time via config).
DEFAULT_PROLIF_INTERACTIONS: list[str] = [
    "Cationic",
    "Anionic",
    "XBAcceptor",
    "XBDonor",
    "CationPi",
    "PiCation",
    "PiStacking",
    "HBAcceptor",
    "HBDonor",
]

# Distance / SMARTS overrides used by FLOWR BindingInteractions.
INTERACTION_PARAMETERS: dict = {
    "HBAcceptor": {
        "distance": 3.7,
        "donor": "[$([O,S,#7;+0]),$([N+1])]-[H]",
    },
    "HBDonor": {"distance": 3.7},
    "CationPi": {"distance": 5.5},
    "PiCation": {"distance": 5.5},
    "Anionic": {"distance": 5},
    "Cationic": {"distance": 5},
}

# Optional coarse groups (same idea as FLOWR BindingInteractions.group_*).
GROUPED_INTERACTION_NAMES: list[str] = [
    "ionic-interaction",
    "halogen-bond",
    "pi-cation",
    "pi-stacking",
    "hbond",
]

GROUP_IONIC_MAP = {"Cationic": "ionic-interaction", "Anionic": "ionic-interaction"}
GROUP_HALOGEN_MAP = {"XBAcceptor": "halogen-bond", "XBDonor": "halogen-bond"}
GROUP_PI_MAP = {"CationPi": "pi-cation", "PiCation": "pi-cation"}
GROUP_HBOND_MAP = {"HBAcceptor": "hbond", "HBDonor": "hbond"}
GROUP_PISTACK_MAP = {"PiStacking": "pi-stacking"}
