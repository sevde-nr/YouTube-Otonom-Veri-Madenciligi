"""Active visual quality profile (config/visual_profiles.json), shared by 18 (grade/captions/export), 24 and 25
(procedural quality). Missing file -> baseline (historical behaviour)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config' / 'visual_profiles.json'


def load(name=None, path=CONFIG):
    if not Path(path).is_file():
        return 'baseline_v1', {'grade': None, 'captions': None, 'export_1080x1920': False, 'procedural': {}}
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    name = name or cfg['active']
    if name not in cfg['profiles']:
        raise ValueError(f'Bilinmeyen gorsel profil: {name}')
    return name, cfg['profiles'][name]


def procedural_params(base_params, name=None, path=CONFIG):
    """Engine params + the profile's procedural quality settings (they are part of the clip fingerprint)."""
    out = dict(base_params)
    out.update(load(name, path)[1].get('procedural') or {})
    return out
