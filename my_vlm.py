"""Prompt of our fine-tuned VLM: the answer is the species only; confidence comes from token probabilities."""
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent


def prompt_short() -> str:
    taxa = pd.read_csv(ROOT / "taxonomy.csv")
    names = "\n".join(f"- {t.scientific_name} ({t.common_name})" for t in taxa.itertuples())
    return ("Identify the bird species in this photo. Choose only from this list:\n"
            f"{names}\n"
            'Answer with JSON only: {"species": "<scientific name from the list, or empty string if you are not sure>"}')
