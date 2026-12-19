"""Voiceover, speech-timed subtitles and post-render text overlays (no LLM, no network).

* TTS engines behind one interface (config/voice.json): Kokoro ONNX (local, optional package)
  and Windows SAPI (fallback). The engine actually used is always reported.
* Timing: FFmpeg's built-in `whisper` audio filter with a local ggml model gives real speech
  segments; the SCRIPT text stays the subtitle text (ASR is used only for timing). If whisper is
  unavailable or its transcript matches the script poorly, proportional timing is used and the
  fallback is reported (never hidden).
* Scene spans come from the same word timings, so cuts follow the narration.
* Readable text is never expected from image/video models: titles and short scene labels are
  drawn afterwards with FFmpeg drawtext (text files + a copied font, no path escaping issues).
"""
from __future__ import annotations

import argparse
import difflib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config' / 'voice.json'


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    if cfg['engine'] not in ENGINES:
        raise ValueError(f"Bilinmeyen TTS motoru: {cfg['engine']}")
    for name in cfg.get('fallback', []):
        if name not in ENGINES:
            raise ValueError(f'Bilinmeyen yedek TTS motoru: {name}')
    return cfg


def resolve(path_text: str | None, env: str | None = None) -> Path | None:
    """Config paths are project-relative (portable); an environment variable may override them."""
    if env and os.environ.get(env, '').strip():
        path_text = os.environ[env].strip()
    if not path_text:
        return None
    path = Path(os.path.expandvars(path_text))
    return path if path.is_absolute() else ROOT / path


def run(cmd, cwd=None):
    p = subprocess.run([str(x) for x in cmd], cwd=cwd, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    if p.returncode:
        raise RuntimeError(f'Komut basarisiz ({p.returncode}): {" ".join(map(str, cmd[:3]))}...\n{p.stderr[-2000:]}')
    return p.stdout


def audio_duration(path: Path) -> float:
    return float(run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                      '-of', 'default=noprint_wrappers=1:nokey=1', str(path)]).strip())


# ---------------------------------------------------------------- TTS engines
class SapiTTS:
    name = 'sapi'

    def unavailable_reason(self, cfg):
        return None if os.name == 'nt' else 'Windows SAPI yalniz Windows uzerinde calisir'

    def synthesize(self, text, wav: Path, cfg):
        spec = importlib.util.spec_from_file_location('renderer11', ROOT / 'src' / '11_video_renderer.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.windows_speech(text, wav, int(cfg.get('sapi', {}).get('rate', 0)))


class KokoroTTS:
    """Kokoro ONNX run in an ISOLATED interpreter (project venv), so the main data-mining
    environment never needs the TTS packages."""
    name = 'kokoro'

    @staticmethod
    def python(cfg):
        return resolve(cfg.get('kokoro', {}).get('python'), 'YTO_TTS_PYTHON')

    def unavailable_reason(self, cfg):
        k = cfg.get('kokoro', {})
        py = self.python(cfg)
        if not py or not py.is_file():
            return f'Kokoro Python yorumlayicisi yok: {py}'
        for key, env in (('model', 'YTO_KOKORO_MODEL'), ('voices', 'YTO_KOKORO_VOICES')):
            path = resolve(k.get(key), env)
            if not path or not path.is_file():
                return f'Kokoro {key} dosyasi yok: {path}'
        check = subprocess.run([str(py), '-c', 'import kokoro_onnx, soundfile'], capture_output=True, text=True)
        if check.returncode:
            return 'kokoro_onnx/soundfile izole ortamda yuklenemiyor: ' + (check.stderr or '')[-300:]
        return None

    def synthesize(self, text, wav: Path, cfg):
        text_file = wav.with_suffix('.txt')
        text_file.write_text(text, encoding='utf-8')
        k = cfg['kokoro']
        run([self.python(cfg), Path(__file__).resolve(), 'kokoro-synth', '--text-file', text_file, '--out', wav,
             '--model', resolve(k['model'], 'YTO_KOKORO_MODEL'), '--voices', resolve(k['voices'], 'YTO_KOKORO_VOICES'),
             '--voice', k.get('voice', 'af_heart'), '--speed', k.get('speed', 1.0), '--lang', k.get('lang', 'en-us')])


def kokoro_synth_inprocess(text, out, model, voices, voice, speed, lang):
    from kokoro_onnx import Kokoro  # only inside the isolated TTS interpreter
    import soundfile as sf
    samples, rate = Kokoro(str(model), str(voices)).create(text, voice=voice, speed=float(speed), lang=lang)
    sf.write(str(out), samples, rate)


ENGINES = {'sapi': SapiTTS, 'kokoro': KokoroTTS}


def synthesize(text: str, wav: Path, cfg: dict, engines=None) -> dict:
    """Try the configured engine, then the fallbacks; report what was actually used."""
    engines = engines or {name: cls() for name, cls in ENGINES.items()}
    if not text.strip():
        raise ValueError('Seslendirme metni bos.')
    skipped = []
    for name in [cfg['engine']] + [n for n in cfg.get('fallback', []) if n != cfg['engine']]:
        engine = engines[name]
        reason = engine.unavailable_reason(cfg)
        if reason:
            skipped.append({'engine': name, 'reason': reason})
            continue
        try:
            engine.synthesize(text, wav, cfg)
        except Exception as exc:
            skipped.append({'engine': name, 'reason': f'{type(exc).__name__}: {str(exc)[:300]}'})
            continue
        if wav.is_file() and wav.stat().st_size > 0:
            return {'engine_used': name, 'configured_engine': cfg['engine'],
                    'fallback_used': name != cfg['engine'], 'skipped': skipped}
        skipped.append({'engine': name, 'reason': 'ses dosyasi uretilmedi'})
    raise RuntimeError('Hicbir TTS motoru calismadi: ' + json.dumps(skipped, ensure_ascii=False))


# ---------------------------------------------------------------- timing
def parse_whisper_jsonl(text: str) -> list[dict]:
    """FFmpeg whisper JSON lines (ms). Zero-length segments are merged into the previous one."""
    segments = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if 'start' not in row or 'end' not in row:
            continue
        start, end = int(row['start']) / 1000.0, int(row['end']) / 1000.0
        words = str(row.get('text', '')).split()
        if not words:
            continue
        if end <= start and segments:
            segments[-1]['words'].extend(words)
            continue
        segments.append({'start': start, 'end': max(end, start + 0.05), 'words': words})
    return segments


def run_whisper(wav: Path, model: Path, workdir: Path) -> list[dict]:
    """FFmpeg whisper filter; relative paths avoid Windows drive-colon escaping in filter args."""
    if not model.is_file():
        raise RuntimeError(f'Whisper modeli yok: {model}')
    try:
        model_arg = Path(os.path.relpath(model, workdir)).as_posix()
    except ValueError as exc:  # different Windows drive
        raise RuntimeError('Whisper modeli calisma klasoruyle ayni surucude olmali.') from exc
    if "'" in model_arg:
        raise RuntimeError('Whisper model yolu tek tirnak iceremez.')
    destination = workdir / 'whisper.json'
    destination.unlink(missing_ok=True)
    filter_arg = f"whisper=model='{model_arg}':language=en:destination=whisper.json:format=json:max_len=45"
    run(['ffmpeg', '-hide_banner', '-y', '-i', wav.name, '-af', filter_arg, '-f', 'null', '-'], cwd=workdir)
    if not destination.is_file():
        raise RuntimeError('Whisper zamanlama dosyasi uretilmedi.')
    return parse_whisper_jsonl(destination.read_text(encoding='utf-8', errors='replace'))


def whisper_word_times(segments: list[dict]) -> list[tuple[str, float, float]]:
    """Distribute each segment's time over its words by character length (segment-level ASR)."""
    words = []
    for seg in segments:
        weights = [max(1, len(w)) for w in seg['words']]
        total = sum(weights)
        t = seg['start']
        for word, weight in zip(seg['words'], weights):
            dt = (seg['end'] - seg['start']) * weight / total
            words.append((word, t, t + dt))
            t += dt
    return words


def norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", '', word.lower())


def align(script_words: list[str], asr_words: list[tuple[str, float, float]], duration: float):
    """Map script words to ASR word times; unmatched words are interpolated. Returns (times, recall)."""
    n = len(script_words)
    times: list[tuple[float, float] | None] = [None] * n
    matcher = difflib.SequenceMatcher(None, [norm(w) for w in script_words], [norm(w[0]) for w in asr_words],
                                      autojunk=False)
    matched = 0
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            _, start, end = asr_words[block.b + k]
            times[block.a + k] = (start, end)
            matched += 1
    known = [i for i, t in enumerate(times) if t is not None]
    for i in range(n):
        if times[i] is not None:
            continue
        prev = max([k for k in known if k < i], default=None)
        nxt = min([k for k in known if k > i], default=None)
        left = times[prev][1] if prev is not None else 0.0
        right = times[nxt][0] if nxt is not None else duration
        lo, hi = (prev if prev is not None else -1), (nxt if nxt is not None else n)
        step = max(right - left, 0.0) / (hi - lo)
        start = left + step * (i - lo - 1)
        times[i] = (start, start + step)
    return [(float(a), float(b)) for a, b in times], (matched / n if n else 0.0)


def proportional_times(script_words: list[str], duration: float):
    n = len(script_words)
    return [(duration * i / n, duration * (i + 1) / n) for i in range(n)]


# ---------------------------------------------------------------- subtitles
def timestamp(seconds: float) -> str:
    ms = round(max(0.0, seconds) * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'


def chunk_words(words: list[str], max_words=6, max_chars=38) -> list[tuple[int, int]]:
    """Index ranges [start, end) of subtitle chunks; sentence ends close a chunk early."""
    chunks, start = [], 0
    for i, word in enumerate(words):
        length = len(' '.join(words[start:i + 1]))
        if i > start and (i - start >= max_words or length > max_chars):
            chunks.append((start, i))
            start = i
        if word.endswith(('.', '?', '!')) and i + 1 - start >= 2:
            chunks.append((start, i + 1))
            start = i + 1
    if start < len(words):
        chunks.append((start, len(words)))
    return chunks


def two_lines(text_words: list[str], single_max=22) -> str:
    full = ' '.join(text_words)
    if len(full) <= single_max or len(text_words) == 1:
        return full
    best = min(range(1, len(text_words)), key=lambda i: (max(len(' '.join(text_words[:i])),
                                                            len(' '.join(text_words[i:]))), i))
    return ' '.join(text_words[:best]) + '\n' + ' '.join(text_words[best:])


def write_srt(path: Path, words: list[str], times, duration: float) -> int:
    entries = []
    chunks = chunk_words(words)
    for k, (a, b) in enumerate(chunks):
        start = times[a][0]
        end = times[b - 1][1]
        if k + 1 < len(chunks):
            end = max(end, min(times[chunks[k + 1][0]][0], end + 0.4))
            end = min(end, times[chunks[k + 1][0]][0])
        end = min(max(end, start + 0.3), duration)
        entries.append(f'{k + 1}\n{timestamp(start)} --> {timestamp(end)}\n{two_lines(words[a:b])}\n')
    path.write_text('\n'.join(entries), encoding='utf-8')
    return len(entries)


def scene_spans(scene_word_counts: list[int], times, duration: float) -> list[tuple[float, float]]:
    """Scene i starts when its first word starts (scene 1 at 0) and ends where the next begins."""
    if sum(scene_word_counts) != len(times):
        raise ValueError('Sahne kelime sayilari anlatimla uyusmuyor.')
    starts, index = [], 0
    for count in scene_word_counts:
        starts.append(times[index][0] if index < len(times) else duration)
        index += count
    starts[0] = 0.0
    ends = starts[1:] + [duration]
    return [(s, e) for s, e in zip(starts, ends)]


# ---------------------------------------------------------------- overlays
def wrap(text: str, width=20, max_lines=2) -> str:
    """One line if it fits, otherwise the most balanced two-line split; longer text is refused."""
    words = text.split()
    if len(text) <= width or len(words) == 1:
        if len(text) > width * 1.5:
            raise ValueError(f'Bindirme metni cok uzun: {text!r}')
        return ' '.join(words)
    best = min(range(1, len(words)), key=lambda i: max(len(' '.join(words[:i])), len(' '.join(words[i:]))))
    lines = [' '.join(words[:best]), ' '.join(words[best:])]
    if max_lines < 2 or max(map(len, lines)) > width * 1.5:
        raise ValueError(f'Bindirme metni cok uzun: {text!r}')
    return '\n'.join(lines)


def plan_overlays(draft: dict, spans, cfg: dict) -> list[dict]:
    """Title card at the start + optional short per-scene label (scene['overlay_text'])."""
    ov = cfg.get('overlay', {})
    if not ov.get('enabled', True):
        return []
    items = []
    title = (draft.get('overlay_title') or draft.get('title') or '').strip()
    if title and ov.get('title_seconds', 0) > 0:
        items.append({'text': wrap(title, ov.get('wrap_chars', 20)), 'start': 0.0,
                      'end': min(float(ov['title_seconds']), spans[0][1] if spans else ov['title_seconds']),
                      'kind': 'title'})
    for scene, (start, end) in zip(draft.get('scenes', []), spans):
        label = (scene.get('overlay_text') or '').strip()
        if not label:
            continue
        if len(label) > ov.get('max_label_chars', 40):
            raise ValueError(f'overlay_text cok uzun (>{ov.get("max_label_chars", 40)}): {label!r}')
        if items and items[0]['kind'] == 'title' and start < items[0]['end']:
            start = items[0]['end']
        if end - start >= 0.6:
            items.append({'text': wrap(label, ov.get('wrap_chars', 20)), 'start': start, 'end': end, 'kind': 'label'})
    return items


def overlay_filter(items: list[dict], workdir: Path, cfg: dict) -> str:
    """drawtext chain reading text files from workdir; font copied as font.ttf (relative paths only)."""
    if not items:
        return ''
    ov = cfg.get('overlay', {})
    font = resolve(ov.get('fontfile'))
    if not font or not font.is_file():
        raise RuntimeError(f'Bindirme fontu yok: {font}')
    shutil.copyfile(font, workdir / 'font.ttf')
    parts = []
    for i, item in enumerate(items, start=1):
        name = f'overlay_{i:02d}.txt'
        (workdir / name).write_text(item['text'], encoding='utf-8')
        size = ov.get('title_font_size', 54) if item['kind'] == 'title' else ov.get('label_font_size', 44)
        parts.append(
            f"drawtext=fontfile=font.ttf:textfile={name}:fontsize={size}:fontcolor=white:"
            f"line_spacing=8:box=1:boxcolor=black@0.45:boxborderw=18:x=(w-text_w)/2:y=h*{ov.get('y_ratio', 0.11)}:"
            f"enable='between(t,{item['start']:.3f},{item['end']:.3f})'")
    return ','.join(parts)


# ---------------------------------------------------------------- orchestration
def build_voice_track(draft: dict, workdir: Path, cfg: dict, engines=None, whisper=run_whisper) -> dict:
    narration = (draft.get('narration') or '').strip()
    words = narration.split()
    if not words:
        raise ValueError('Anlatim metni bos.')
    wav = workdir / 'narration.wav'
    tts = synthesize(narration, wav, cfg, engines)
    post = cfg.get('post_process') or {}
    if post.get('enabled'):
        # Optional light mastering (off by default). Raw TTS is kept; duration is unchanged.
        raw = workdir / 'narration_raw.wav'
        wav.replace(raw)
        tts['post_process'] = master(raw, wav, float(post.get('target_lufs', -14.0)),
                                     float(post.get('true_peak', -1.5)), float(post.get('lra', 11.0)),
                                     post.get('chain', MASTER_CHAIN))
    duration = audio_duration(wav)
    w = cfg.get('whisper', {})
    timing = {'source': 'proportional', 'recall': None, 'drift_seconds': None, 'reason': None}
    times = None
    if w.get('enabled', True):
        try:
            segments = whisper(wav, resolve(w.get('model'), 'YTO_WHISPER_MODEL'), workdir)
            asr = whisper_word_times(segments)
            if not asr:
                raise RuntimeError('Whisper segment uretmedi.')
            aligned, recall = align(words, asr, duration)
            drift = abs(asr[-1][2] - duration)
            timing.update(recall=round(recall, 3), drift_seconds=round(drift, 3))
            if recall >= float(w.get('min_recall', 0.7)):
                times, timing['source'] = aligned, 'whisper_aligned'
            else:
                timing['reason'] = f'ASR-metin eslesmesi dusuk ({recall:.2f})'
        except Exception as exc:
            timing['reason'] = f'{type(exc).__name__}: {str(exc)[:300]}'
    else:
        timing['reason'] = 'whisper kapali'
    if times is None:
        times = proportional_times(words, duration)
    srt = workdir / 'captions.srt'
    count = write_srt(srt, words, times, duration)
    scene_counts = [len((s.get('on_screen_text') or s.get('narration_segment') or '').split())
                    for s in draft.get('scenes', [])]
    try:
        spans = scene_spans(scene_counts, times, duration)
        span_source = timing['source']
    except ValueError:
        total = sum(max(1, c) for c in scene_counts) or 1
        acc, spans = 0.0, []
        for c in scene_counts:
            d = duration * max(1, c) / total
            spans.append((acc, acc + d))
            acc += d
        span_source = 'word_weight_fallback'
    return {'wav': wav, 'duration': duration, 'srt': srt, 'subtitle_count': count, 'spans': spans,
            'span_source': span_source, 'tts': tts, 'timing': timing, 'words': words,
            'word_times': [(round(a, 3), round(b, 3)) for a, b in times]}


DEFAULT_DRAFT = ROOT / 'outputs' / 'content_generation' / 'video_script_draft.json'


def voice_test(draft_path: Path, out_dir: Path | None = None, cfg: dict | None = None,
               engines=None, whisper=run_whisper) -> dict:
    """Run TTS + whisper alignment alone; never overwrites an existing test directory."""
    import time
    draft = json.loads(Path(draft_path).read_text(encoding='utf-8'))
    if out_dir is None:
        out_dir = ROOT / 'outputs' / 'voice_test' / time.strftime('%Y%m%dT%H%M%S')
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'Cikti klasoru bos degil: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    result = build_voice_track(draft, out_dir, cfg or load_config(), engines, whisper)
    report = {
        'draft': str(draft_path),
        'wav': str(result['wav']),
        'srt': str(result['srt']),
        'duration_seconds': round(result['duration'], 3),
        'subtitle_count': result['subtitle_count'],
        'scene_count': len(draft.get('scenes', [])),
        'scene_spans': [[round(a, 3), round(b, 3)] for a, b in result['spans']],
        'span_source': result['span_source'],
        'tts': result['tts'],
        'timing': result['timing'],
    }
    (out_dir / 'voice_test_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                                    encoding='utf-8')
    return report


COMPARE_VOICES = ['af_heart', 'af_bella', 'af_nicole', 'af_sarah', 'am_michael', 'am_adam', 'bf_emma', 'bm_george']


def kokoro_voice_list(cfg) -> list[str] | None:
    """Voices inside the INSTALLED voices file (no download); None if Kokoro is unavailable."""
    tts = KokoroTTS()
    if tts.unavailable_reason(cfg):
        return None
    k = cfg['kokoro']
    out = subprocess.run([str(tts.python(cfg)), str(Path(__file__).resolve()), 'kokoro-voices',
                          '--model', str(resolve(k['model'], 'YTO_KOKORO_MODEL')),
                          '--voices', str(resolve(k['voices'], 'YTO_KOKORO_VOICES'))],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def pause_stats(wav: Path, noise_db: int = -35, min_pause: float = 0.25) -> dict:
    proc = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(wav), '-af',
                           f'silencedetect=n={noise_db}dB:d={min_pause}', '-f', 'null', '-'],
                          capture_output=True, text=True)
    pauses = [float(x) for x in re.findall(r'silence_duration: ([0-9.]+)', proc.stderr)]
    return {'pause_count': len(pauses), 'pause_total_seconds': round(sum(pauses), 3),
            'longest_pause_seconds': round(max(pauses), 3) if pauses else 0.0,
            'rule': f'sessizlik < {noise_db} dB ve >= {min_pause} sn'}


MASTER_CHAIN = 'highpass=f=70,acompressor=threshold=-20dB:ratio=2:attack=5:release=80:makeup=1'


def _loudnorm_json(stderr: str) -> dict:
    block = stderr[stderr.rfind('{'):stderr.rfind('}') + 1]
    return json.loads(block)


def loudness(wav: Path, pre: str = '') -> dict:
    """EBU R128 measurement (integrated LUFS, true peak dBTP, loudness range LU) with FFmpeg loudnorm analysis."""
    af = (pre + ',' if pre else '') + 'loudnorm=print_format=json'
    proc = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(wav), '-af', af, '-f', 'null', '-'],
                          capture_output=True, text=True)
    d = _loudnorm_json(proc.stderr)
    return {'integrated_lufs': float(d['input_i']), 'true_peak_dbtp': float(d['input_tp']),
            'loudness_range_lu': float(d['input_lra']), 'threshold': float(d['input_thresh']),
            'target_offset': float(d['target_offset'])}


def master(wav: Path, out: Path, target_lufs: float = -14.0, true_peak: float = -1.5, lra: float = 11.0,
           chain: str = MASTER_CHAIN) -> dict:
    """Light voice mastering: high-pass + gentle 2:1 compression + two-pass linear loudness normalisation.
    Duration is unchanged (no speed-up, no trimming); the source WAV is not modified."""
    before = loudness(wav)
    m = loudness(wav, chain)
    rate = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=sample_rate',
                           '-of', 'csv=p=0', str(wav)], capture_output=True, text=True, check=True).stdout.strip() or '24000'
    norm = (f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:measured_I={m['integrated_lufs']}:"
            f"measured_TP={m['true_peak_dbtp']}:measured_LRA={m['loudness_range_lu']}:"
            f"measured_thresh={m['threshold']}:offset={m['target_offset']}:linear=true")
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(wav), '-af', chain + ',' + norm, '-ar', rate,
                    '-c:a', 'pcm_s16le', str(out)], check=True)
    after = loudness(out)
    return {'chain': chain, 'target_lufs': target_lufs, 'target_true_peak': true_peak, 'before': before, 'after': after,
            'duration_before': round(audio_duration(wav), 3), 'duration_after': round(audio_duration(out), 3)}


def reference_draft(topic: str, out_path: Path) -> Path:
    """Fixed comparison text: a curated short script (same text for every voice), not the changing production draft."""
    spec = importlib.util.spec_from_file_location('script_gen_ref', ROOT / 'src' / '10_script_generation.py')
    sg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sg)
    name, profile = sg.load_profile()
    draft = sg.make_short_draft({'topic': topic, 'duration_band_seconds': '16-30'}, name, profile)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding='utf-8')
    return out_path


def voice_compare(draft_path: Path, voices: list[str], out_dir: Path | None = None, cfg: dict | None = None,
                  engines=None, whisper=run_whisper, available: list[str] | None = None,
                  limit_seconds: float | None = None, do_master: bool = True) -> dict:
    """Same narration with several INSTALLED Kokoro voices -> separate WAVs + objective metrics.
    Writes only into a new folder; production voice files are never touched. Naturalness is judged by listening."""
    import time
    cfg = json.loads(json.dumps(cfg or load_config()))
    draft = json.loads(Path(draft_path).read_text(encoding='utf-8'))
    words = (draft.get('narration') or '').split()
    if limit_seconds is None:
        pc = draft.get('production_constraint') or {}
        limit_seconds = (float(pc['hard_max_seconds']) - float(pc.get('audio_safety_margin', 0.1))
                         if pc.get('hard_max_seconds') else None)
    out_dir = Path(out_dir or ROOT / 'outputs' / 'voice_compare' / time.strftime('%Y%m%dT%H%M%S'))
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'Cikti klasoru bos degil: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    if available is None:
        available = kokoro_voice_list(cfg)
    rows = []
    for voice in voices:
        row = {'voice': voice, 'gender': {'f': 'kadin', 'm': 'erkek'}.get(voice[1:2], '?'),
               'accent': {'a': 'Amerikan', 'b': 'Ingiliz'}.get(voice[:1], '?')}
        if available is not None and voice not in available:
            rows.append(dict(row, status='kurulu ses dosyasinda yok (indirilmedi)'))
            continue
        vcfg = json.loads(json.dumps(cfg))
        vcfg.update(engine='kokoro', fallback=[])  # never let SAPI stand in for a Kokoro voice
        vcfg['kokoro']['voice'] = voice
        workdir = out_dir / voice
        workdir.mkdir()
        try:
            track = build_voice_track(draft, workdir, vcfg, engines, whisper)
        except Exception as exc:
            rows.append(dict(row, status=f'hata: {type(exc).__name__}: {str(exc)[:200]}'))
            continue
        dur = track['duration']
        group = out_dir / row['gender']
        group.mkdir(exist_ok=True)
        listen = group / f'{voice}.wav'
        shutil.copy2(track['wav'], listen)
        mastering = None
        if do_master:
            try:
                mastering = master(listen, group / f'{voice}_mastered.wav')
            except Exception as exc:  # measurement must not hide the raw comparison
                mastering = {'error': f'{type(exc).__name__}: {str(exc)[:200]}'}
        rows.append(dict(row, status='ok', wav=str(track['wav']), listen_wav=str(listen), mastering=mastering,
                         duration_seconds=round(dur, 3),
                         words_per_second=round(len(words) / dur, 2) if dur else None,
                         speed=vcfg['kokoro'].get('speed', 1.0),
                         whisper_source=track['timing']['source'], whisper_recall=track['timing']['recall'],
                         fits_limit=(dur <= limit_seconds) if limit_seconds else None,
                         **pause_stats(track['wav'])))
    report = {'draft': str(draft_path), 'out_dir': str(out_dir), 'words': len(words), 'limit_seconds': limit_seconds,
              'production_voice_unchanged': True, 'voices': rows, 'reference_voice': 'af_heart',
              'listening_sheet': str(out_dir / 'listening_sheet.csv'),
              'note': 'Dogallik ve telaffuz dinleyerek secilir; recall yalniz anlasilirlik gostergesidir.'}
    (out_dir / 'voice_compare_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    import csv
    with (out_dir / 'listening_sheet.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['voice', 'gender', 'file', 'naturalness_1_5', 'pauses_punctuation_1_5', 'pronunciation_1_5',
                    'pace_1_5', 'mastered_better_yes_no', 'notes'])
        for r in rows:
            if r.get('status') == 'ok':
                w.writerow([r['voice'], r['gender'], Path(r['listen_wav']).name, '', '', '', '', '', ''])
    return report


def voice_select(voice: str, report_path: Path, master_enabled: bool | None = None, config_path: Path = CONFIG) -> dict:
    """Make the listened-and-chosen voice the production voice. Only a voice that synthesised OK and fit the
    limit in a comparison report can be selected; the previous config is kept as a timestamped copy."""
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    row = next((r for r in report.get('voices', []) if r.get('voice') == voice), None)
    if not row or row.get('status') != 'ok':
        raise ValueError(f'{voice}: karsilastirma raporunda basarili uretim yok.')
    if row.get('fits_limit') is False:
        raise ValueError(f'{voice}: karsilastirma metninde sure sinirini asti; hizlandirma yapilmaz.')
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    backup = Path(config_path).with_name(f'voice_before_select_{time.strftime("%Y%m%dT%H%M%S")}.json')
    shutil.copy2(config_path, backup)
    cfg['kokoro']['voice'] = voice
    if master_enabled is not None:
        cfg.setdefault('post_process', {})['enabled'] = bool(master_enabled)
    cfg['selected_from_report'] = str(report_path)
    Path(config_path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'voice': voice, 'post_process': cfg.get('post_process'), 'backup': str(backup)}


def main():
    parser = argparse.ArgumentParser(description='Seslendirme yardimcisi')
    sub = parser.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('kokoro-synth', help='Izole TTS ortaminda Kokoro ile WAV uret (26 tarafindan cagrilir)')
    k.add_argument('--text-file', type=Path, required=True)
    k.add_argument('--out', type=Path, required=True)
    k.add_argument('--model', type=Path, required=True)
    k.add_argument('--voices', type=Path, required=True)
    k.add_argument('--voice', default='af_heart')
    k.add_argument('--speed', type=float, default=1.0)
    k.add_argument('--lang', default='en-us')
    kv = sub.add_parser('kokoro-voices', help='Kurulu voices dosyasindaki sesleri listele (izole ortamda)')
    kv.add_argument('--model', type=Path, required=True)
    kv.add_argument('--voices', type=Path, required=True)
    cmp_ = sub.add_parser('voice-compare', help='Ayni anlatimi birden fazla kurulu Kokoro sesiyle uret ve karsilastir')
    cmp_.add_argument('--draft', type=Path, default=DEFAULT_DRAFT)
    cmp_.add_argument('--voices', default=','.join(COMPARE_VOICES))
    cmp_.add_argument('--out-dir', type=Path, default=None, help='Varsayilan: outputs/voice_compare/<zaman>')
    cmp_.add_argument('--topic', default=None, help='Sabit karsilastirma metni: kuratorlu senaryo (or. Rainbows)')
    cmp_.add_argument('--no-master', action='store_true', help='Ses seviyesi normalizasyonu denemesini atla')
    sel = sub.add_parser('voice-select', help='Dinleyerek secilen sesi uretim sesi yap (rapordaki basarili ses)')
    sel.add_argument('--voice', required=True)
    sel.add_argument('--report', type=Path, required=True)
    g = sel.add_mutually_exclusive_group()
    g.add_argument('--master', dest='master', action='store_true', default=None)
    g.add_argument('--no-master', dest='master', action='store_false')
    c = sub.add_parser('check', help='Hangi TTS motorunun ve whisper modelinin kullanilabilir oldugunu goster')
    v = sub.add_parser('voice-test', help='Taslak anlatimi icin TTS + whisper hizalamasini tek basina calistir')
    v.add_argument('--draft', type=Path, default=DEFAULT_DRAFT)
    v.add_argument('--out-dir', type=Path, default=None, help='Varsayilan: outputs/voice_test/<zaman>')
    args = parser.parse_args()
    if args.cmd == 'kokoro-synth':
        kokoro_synth_inprocess(args.text_file.read_text(encoding='utf-8'), args.out, args.model, args.voices,
                               args.voice, args.speed, args.lang)
    elif args.cmd == 'kokoro-voices':
        from kokoro_onnx import Kokoro
        print(json.dumps(sorted(Kokoro(str(args.model), str(args.voices)).get_voices())))
    elif args.cmd == 'voice-select':
        print(json.dumps(voice_select(args.voice, args.report, args.master), ensure_ascii=False, indent=2))
    elif args.cmd == 'voice-compare':
        draft = args.draft
        if args.topic:
            draft = reference_draft(args.topic, ROOT / 'outputs' / 'voice_compare' / f'reference_{re.sub(r"[^A-Za-z0-9]+", "_", args.topic)}.json')
        report = voice_compare(draft, [v.strip() for v in args.voices.split(',') if v.strip()], args.out_dir,
                               do_master=not args.no_master)
        for r in report['voices']:
            if r['status'] == 'ok':
                lm = (r.get('mastering') or {})
                lufs = (f"LUFS {lm['before']['integrated_lufs']}->{lm['after']['integrated_lufs']}"
                        if 'after' in lm else 'LUFS -')
                print(f"{r['voice']:<11} {r['gender']:<6} {r['accent']:<8} {r['duration_seconds']:>6} sn  "
                      f"{r['words_per_second']} kel/sn  recall {r['whisper_recall']}  duraklama {r['pause_count']} "
                      f"({r['pause_total_seconds']} sn)  sinir {'OK' if r['fits_limit'] else 'ASIYOR'}  {lufs}  {r['listen_wav']}")
            else:
                print(f"{r['voice']:<11} {r['status']}")
        print('Rapor:', Path(report['out_dir']) / 'voice_compare_report.json')
    elif args.cmd == 'voice-test':
        report = voice_test(args.draft, args.out_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        cfg = load_config()
        report = {name: (cls().unavailable_reason(cfg) or 'kullanilabilir') for name, cls in ENGINES.items()}
        model = resolve(cfg.get('whisper', {}).get('model'), 'YTO_WHISPER_MODEL')
        report['whisper_model'] = f'{model} ({"var" if model and model.is_file() else "YOK"})'
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
