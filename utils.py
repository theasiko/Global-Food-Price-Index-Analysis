import os
import json
from datetime import datetime

DATA_DIR = 'data'
OUTPUT_DIR = 'output'


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_json(obj, filename):
    ensure_dirs()
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def load_csv(path):
    import pandas as pd
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise