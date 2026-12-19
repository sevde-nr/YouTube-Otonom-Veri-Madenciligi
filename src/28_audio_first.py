"""Audio-first production step (used by `auto_shorts.py prepare` when a production profile is active).

Order: script -> real TTS -> measured duration -> (if too long) drop ONE whole low-priority beat and
re-synthesize, at most `max_shorten_attempts` times -> whisper alignment -> caption/script check ->
voice_track.json. The scene plan (12) is then built from the measured word times.

Never: speed up speech, cut a sentence, lower audio quality, or loop forever. If the hard limit cannot
be met, ProductionGateError is raised and the job is blocked for publishing.
Every attempt keeps its own folder (nothing is overwritten or deleted).
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from asset_fingerprint import canonical_hash, script_hash, sha256_file, sha256_text  # noqa: E402

VOICE_DIR = ROOT / 'outputs' / 'voice'
TRACK = VOICE_DIR / 'voice_track.json'
RATE_LOG = VOICE_DIR / 'tts_rate_observations.jsonl'
MIN_RATE_OBSERVATIONS = 5


class ProductionGateError(RuntimeError):
    """Production must stop and the job must not be published."""

    def __init__(self, message: str, attempts: list | None = None, draft: dict | None = None):
        super().__init__(message)
        self.attempts = attempts or []
        self.draft = draft


def voice_identity(cfg: dict, engine_used: str) -> dict:
    engine_cfg = cfg.get(engine_used, {})
    whisper = cfg.get('whisper', {})
    return {'engine': engine_used, 'voice': engine_cfg.get('voice'), 'speed': engine_cfg.get('speed'),
            'lang': engine_cfg.get('lang'), 'model_sha256': engine_cfg.get('sha256'),
            'whisper_model': Path(str(whisper.get('model') or '')).name, 'min_recall': whisper.get('min_recall')}


def voice_fingerprint(draft: dict, cfg: dict, engine_used: str) -> dict:
    return {'kind': 'voice', 'script_sha256': script_hash(draft),
            'narration_sha256': sha256_text(' '.join(draft['narration'].split())),
            'voice_sha256': canonical_hash(voice_identity(cfg, engine_used))}


SRT_TIME = re.compile(r'^\d\d:\d\d:\d\d,\d{3} --> ')


def caption_words(srt_path: Path) -> list[str]:
    words = []
    for line in Path(srt_path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.isdigit() or SRT_TIME.match(line):
            continue
        words.extend(line.split())
    return words


def check_captions(srt_path: Path, narration: str) -> list[str]:
    """Subtitles must carry the script text word for word (no loss, no change of meaning)."""
    got, want = caption_words(srt_path), narration.split()
    if got == want:
        return []
    return [f'altyazi metni senaryo ile ayni degil ({len(got)} / {len(want)} kelime)']


def log_rate(path: Path, track: dict, cfg: dict, words: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = track['tts']['engine_used']
    rec = {'at_utc': datetime.now(timezone.utc).isoformat(), **voice_identity(cfg, engine),
           'words': words, 'seconds': round(track['duration'], 3),
           'words_per_second': round(words / track['duration'], 3) if track['duration'] else None}
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + '\n')


def rate_estimate(path: Path, cfg: dict, default_rate: float, min_n: int = MIN_RATE_OBSERVATIONS) -> dict:
    """Median measured words/second for the configured voice once >= min_n observations exist.

    Below min_n the default is kept: a single observation must not recalibrate the estimate.
    The hard duration gate never relies on this estimate; it uses measured audio.
    """
    identity = voice_identity(cfg, cfg['engine'])
    rates = []
    if Path(path).is_file():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if all(rec.get(k) == identity[k] for k in ('engine', 'voice', 'speed', 'lang')) and rec.get('words_per_second'):
                rates.append(float(rec['words_per_second']))
    if len(rates) >= min_n:
        return {'words_per_second': round(statistics.median(rates), 3), 'source': 'measured_median', 'n': len(rates)}
    return {'words_per_second': default_rate, 'source': 'default_uncalibrated', 'n': len(rates),
            'observed_rates': rates}


def produce(draft: dict, voice_mod, script_mod, cfg: dict, profile: dict, out_dir: Path = VOICE_DIR,
            engines=None, whisper=None, rate_log: Path | None = RATE_LOG, now=None) -> tuple[dict, dict]:
    """Return (final_draft, voice_track). Raises ProductionGateError when the gate cannot be met."""
    engine_name = cfg['engine']
    speed = cfg.get(engine_name, {}).get('speed', 1.0)
    if speed != 1.0:
        raise ProductionGateError(f'TTS hizi {speed}: kisa format icin yapay hizlandirma/yavaslatma yasak (1.0 olmali).')
    hard_max = float(profile['hard_max_seconds'])
    limit = hard_max - float(profile.get('audio_safety_margin_seconds', 0.0))
    low, high = profile['target_seconds']
    planned = (draft.get('duration_decision') or {}).get('planned_seconds')
    soft = min(limit, float(planned)) if planned else limit   # model-planned duration: soft target <= hard limit
    soft_note = None
    stamp = (now or datetime.now(timezone.utc)).strftime('%Y%m%dT%H%M%S%fZ')
    attempts = []
    whisper = whisper or voice_mod.run_whisper
    for attempt in range(int(profile['max_shorten_attempts']) + 1):
        folder = Path(out_dir) / 'attempts' / f'{stamp}_a{attempt}'
        folder.mkdir(parents=True, exist_ok=False)
        try:
            track = voice_mod.build_voice_track(draft, folder, cfg, engines, whisper)
        except (RuntimeError, OSError, ValueError) as exc:
            raise ProductionGateError(f'Seslendirme uretilemedi: {type(exc).__name__}: {str(exc)[:300]}',
                                      attempts, draft) from exc
        words = len(draft['narration'].split())
        if rate_log:
            log_rate(rate_log, track, cfg, words)
        record = {'attempt': attempt, 'words': words, 'seconds': round(track['duration'], 3),
                  'engine_used': track['tts']['engine_used'], 'timing': track['timing'], 'folder': str(folder),
                  'beats_removed': list(draft.get('beats_removed', []))}
        attempts.append(record)
        required = profile.get('require_tts_engine')
        if required and track['tts']['engine_used'] != required:
            raise ProductionGateError(f'TTS motoru {track["tts"]["engine_used"]}; profil {required} gerektiriyor '
                                      f'(yedek ses kalite sartini karsilamaz).', attempts, draft)
        if profile.get('require_whisper_alignment') and track['timing']['source'] != 'whisper_aligned':
            raise ProductionGateError('Whisper hizalamasi saglanamadi: ' + str(track['timing'].get('reason')),
                                      attempts, draft)
        caption_problems = check_captions(track['srt'], draft['narration'])
        if caption_problems:
            raise ProductionGateError('; '.join(caption_problems), attempts, draft)
        if track['duration'] <= soft:
            break
        within_hard = track['duration'] <= limit
        if within_hard and attempt >= int(profile['max_shorten_attempts']):
            soft_note = f'Planlanan sure {soft:.1f} sn saglanamadi ({track["duration"]:.2f} sn); kesin sinir icinde kabul edildi.'
            break
        shorter = script_mod.shorten_draft(draft)
        if shorter is None and within_hard:
            soft_note = f'Planlanan sure {soft:.1f} sn icin cikarilacak dusuk oncelikli cumle yok ({track["duration"]:.2f} sn); kabul edildi.'
            break
        if shorter is None:
            raise ProductionGateError(
                f'Ses {track["duration"]:.2f} sn > sinir {limit:.2f} sn ve cikarilabilecek dusuk oncelikli cumle kalmadi. '
                'Hizlandirma/cumle kesme yapilmaz; uretim ve yayin engellendi.', attempts, draft)
        record['next_action'] = 'removed beat: ' + shorter['beats_removed'][-1]['text']
        draft = shorter
    else:
        raise ProductionGateError(
            f'{profile["max_shorten_attempts"]} kisaltma denemesinden sonra ses hala {attempts[-1]["seconds"]} sn '
            f'(> {limit:.2f}). Uretim ve yayin engellendi.', attempts, draft)

    warnings = [soft_note] if soft_note else []
    if track['duration'] < float(low):
        message = f'Ses {track["duration"]:.2f} sn hedef araligin ({low}-{high}) altinda.'
        if profile.get('block_below_target'):
            raise ProductionGateError(message, attempts, draft)
        warnings.append(message + ' (uyari; profil bunu engellemiyor)')
    voice_track = {
        'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'fingerprint': voice_fingerprint(draft, cfg, track['tts']['engine_used']),
        'wav': str(track['wav']), 'wav_sha256': sha256_file(track['wav']),
        'srt': str(track['srt']), 'srt_sha256': sha256_file(track['srt']),
        'duration_seconds': round(track['duration'], 3), 'subtitle_count': track['subtitle_count'],
        'words': track['words'], 'word_times': track['word_times'],
        'tts': track['tts'], 'timing': track['timing'],
        'hard_max_seconds': hard_max, 'gate_limit_seconds': limit, 'target_seconds': [low, high],
        'planned_seconds': planned, 'planned_met': (track['duration'] <= soft) if planned else None,
        'within_target': low <= track['duration'] <= high, 'attempts': attempts, 'warnings': warnings,
    }
    draft = dict(draft)
    draft['production_gate'] = {'status': 'audio_passed', 'audio_seconds': voice_track['duration_seconds'],
                                'hard_max_seconds': hard_max, 'attempts': len(attempts), 'warnings': warnings}
    return draft, voice_track


def write_track(track: dict, path: Path = TRACK) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():  # keep the previous track next to its attempt folder, never overwrite silently
        old = json.loads(path.read_text(encoding='utf-8'))
        backup = path.with_name('voice_track_superseded_' + old.get('created_at_utc', 'unknown').replace(':', '')[:17] + '.json')
        if not backup.exists():
            backup.write_text(path.read_text(encoding='utf-8'), encoding='utf-8')
    path.write_text(json.dumps(track, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return path


def check_track(track: dict, draft: dict, cfg: dict) -> list[str]:
    """Problems that make a stored voice track unusable for this draft (compose/plan consistency)."""
    problems = []
    expected = voice_fingerprint(draft, cfg, track.get('tts', {}).get('engine_used', cfg['engine']))
    if track.get('fingerprint') != expected:
        problems.append('ses izi (senaryo/ses ayari) mevcut taslakla uyusmuyor')
    for key in ('wav', 'srt'):
        path = Path(track.get(key) or '')
        if not path.is_file():
            problems.append(f'{key} dosyasi yok: {path}')
        elif sha256_file(path) != track.get(key + '_sha256'):
            problems.append(f'{key} dosyasi ses izinden sonra degismis')
    return problems
