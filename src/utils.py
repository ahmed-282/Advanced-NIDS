import logging
import re
from typing import Iterable

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
LOGGER = logging.getLogger("AdvancedNIDS")

LABEL_MAPPING = {
    "benign": "Benign",
    "ddos": "DDoS",
    "dos": "DoS",
    "doshulk": "DoS",
    "dosgoldeneye": "DoS",
    "dosslowloris": "DoS",
    "dosslowhttptest": "DoS",
    "ftp-patator": "BruteForce",
    "ssh-patator": "BruteForce",
    "portscan": "PortScan",
    "webattack": "WebAttack",
    "webattackbruteforce": "WebAttack",
    "webattackxss": "WebAttack",
    "webattacksqlinjection": "WebAttack",
    "bot": "Bot",
    "infiltration": "Other",
    "heartbleed": "Other",
}


def normalize_label(label: object) -> str:
    text = str(label).strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def normalize_column_name(name: object) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")
    return text


def normalize_columns(frame) -> list[str]:
    names = [normalize_column_name(name) for name in frame.columns]
    counts = {}
    unique = []
    for name in names:
        count = counts.get(name, 0)
        counts[name] = count + 1
        unique.append(name if count == 0 else f"{name}_{count}")
    frame.columns = unique
    return unique


def map_attack_label(label: object) -> str:
    normalized = normalize_label(label)
    if normalized in LABEL_MAPPING:
        return LABEL_MAPPING[normalized]
    if "benign" in normalized:
        return "Benign"
    if "ddos" in normalized or "distributed" in normalized:
        return "DDoS"
    if "dos" in normalized:
        return "DoS"
    if "patator" in normalized:
        return "BruteForce"
    if "port" in normalized and "scan" in normalized:
        return "PortScan"
    if "web" in normalized and "attack" in normalized:
        return "WebAttack"
    if "sql" in normalized and "injection" in normalized:
        return "WebAttack"
    if normalized == "bot":
        return "Bot"
    return "Other"


def map_attack_labels(labels: Iterable[object]) -> tuple[list[str], list[str]]:
    mapped = [map_attack_label(label) for label in labels]
    unique_original = sorted({str(label).strip() for label in labels if str(label).strip()}, key=str.lower)
    unmapped = [label for label in unique_original if map_attack_label(label) == "Other"
                and normalize_label(label) not in {"infiltration", "heartbleed"}]
    return mapped, unmapped
