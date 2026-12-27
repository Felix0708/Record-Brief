"""Local, sample-preserving transcription and acoustic speaker attribution."""
from pathlib import Path
import re
import threading
from functools import lru_cache

import numpy as np

RATE = 16000
MODELS = Path(__file__).resolve().parent / "models"
LANGUAGES = {"ko": "한국어", "ja": "일본어", "en": "영어", "ko-ja": "한·일",
             "ko-en": "한·영", "ja-en": "일·영", "ko-ja-en": "한·일·영"}
ENGINES = {"cohere": "Cohere Transcribe 2", "nano": "Cohere 2 Nano",
           "large-v3-turbo": "Whisper Turbo", "large-v3": "Whisper Large-v3",
           "medium": "Whisper Medium", "small": "Whisper Small"}
REPOS = {"cohere": "mlx-community/cohere-transcribe-2.0-8bit",
         "nano": "mlx-community/cohere-transcribe-2.0-nano-8bit",
         "sortformer": "mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16"}
REVISIONS = {"cohere": "062c60e1cbad7fdb2591235b569fb8ba6b709f8b",
             "nano": "a672c2ff33b580749bd81473b4526a1a0b021e9f",
             "sortformer": "e23e6404bd9859e93edbf94a740eb1c7fc58f12e"}
# MLX and Whisper can otherwise load several copies during overlapping meetings.
lock = threading.Lock()


def model_path(name):
    path = MODELS / name
    required = ["config.json", "model.safetensors"]
    if name != "sortformer":
        required.extend(["tokenizer.json", "tokenizer_config.json", "alignment_tokenizer/tokenizer.json",
                         "processor_config.json", "alignment_tokenizer/tokenizer_config.json"])
    if not all((path / item).is_file() for item in required):
        from huggingface_hub import snapshot_download
        snapshot_download(REPOS[name], revision=REVISIONS[name], local_dir=path, token=False,
                          allow_patterns=["*.json", "*.safetensors", "*.jinja"])
    return str(path)


@lru_cache(maxsize=1)
def cohere(name):
    from mlx_audio.stt import load
    return load(model_path(name))


def ranges(audio, mixed):
    """Cut at quiet midpoints, never discard portions classified as non-speech."""
    frame = RATE // 50
    n = len(audio)
    if not n:
        return
    levels = np.sqrt(np.mean(np.pad(audio, (0, -n % frame)).reshape(-1, frame) ** 2, axis=1))
    quiet = levels < max(1e-5, np.percentile(levels, 85) * .01)
    edges = np.diff(np.r_[0, quiet.astype(int), 0])
    start = 0
    limit = (14 if mixed else 28) * RATE
    for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        end = int((a + b) // 2 * frame)
        gap = b - a
        if gap < (6 if mixed else 25):
            continue
        minimum = (1.2 if gap >= 18 else 3) * RATE if mixed else 8 * RATE
        if end - start < minimum or n - end < RATE:
            continue
        while end - start > limit:
            cut = quiet_cut(levels, start, limit, frame)
            yield start, cut
            start = cut
        if end - start >= minimum:
            yield start, end
            start = end
    while n - start > limit:
        cut = quiet_cut(levels, start, limit, frame)
        yield start, cut
        start = cut
    yield start, n


def quiet_cut(levels, start, limit, frame):
    left, right = (start + limit * 2 // 3) // frame, (start + limit) // frame
    return int(left + np.argmin(levels[left:right])) * frame


def timestamp(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"


def acoustic_turns(audio):
    import mlx.core as mx
    mx.set_cache_limit(256 * 1024 * 1024)
    from mlx_audio.vad import load
    model = load(model_path("sortformer"), strict=True)
    state = model.init_streaming_state()
    turns = []
    # feed() includes a padded frame. Anchor each block to its source sample.
    block = 188 * 1280
    for i in range(0, len(audio), block):
        chunk = audio[i:i+block]
        offset = i / RATE - state.frames_processed * .08
        result, state = model.feed(np.pad(chunk, (0, max(0, 1600-len(chunk)))), state,
                                   merge_gap=.16, min_duration=.12)
        for s in result.segments:
            start, end = s.start + offset, min(s.end + offset, (i + len(chunk))/RATE)
            if end > start:
                turns.append((start, end, int(s.speaker)))
    return sorted(turns)


def speaker_at(turns, start, end):
    scores = {}
    for a, b, speaker in turns:
        overlap = min(b, end) - max(a, start)
        if overlap > 0:
            scores[speaker] = scores.get(speaker, 0) + overlap
    if not scores or max(scores.values()) < (end-start)*.35:
        return "화자 미확인"
    if sum(v >= .4*(end-start) for v in scores.values()) > 1:
        return "겹침·전환"
    return f"화자 {max(scores, key=scores.get)+1}"


def canonical(text):
    return ''.join(c for c in text if c.isalnum())


def transcript_lines(start, end, text, words, turns):
    # Slice the original string, not decoded tokens: punctuation and spacing must survive.
    if not turns or not words:
        return [(start, speaker_at(turns, start, end), text)]
    groups, cursor = [], 0
    for word, a, b in words:
        token = word.strip()
        if not token:
            continue
        pos = text.find(token, cursor)
        if pos < 0 or not 0 <= a < b <= end-start+.1:
            return [(start, speaker_at(turns, start, end), text)]
        label = speaker_at(turns, start+a, start+b)
        if not groups or groups[-1][1] != label:
            groups.append((start+a, label, pos if groups else 0))
        cursor = pos + len(token)
    if not groups:
        return [(start, "화자 미확인", text)]
    return [(t, label, text[i:j].strip()) for (t, label, i), j in
            zip(groups, [g[2] for g in groups[1:]] + [len(text)])]


def script(text):
    counts = {key: len(re.findall(pat, text)) for key, pat in
              [('ko', '[가-힣]'), ('ja', '[ぁ-ゟァ-ヿ一-鿿]'), ('en', '[A-Za-z]')]}
    counts['other'] = sum(c.isalpha() for c in re.sub(r'[가-힣ぁ-ゟァ-ヿ一-鿿A-Za-z]', '', text))
    return max(counts, key=counts.get) if max(counts.values()) else None


def recognize(chunk, backend, language, whisper):
    if backend in ('cohere', 'nano'):
        model = cohere(backend)
        try:
            r = model.generate(chunk, language=language or 'auto', transcript_mode='verbatim',
                               word_timestamps=True)
        except ValueError as error:
            if 'Not enough audio frames' not in str(error):
                raise
            r = model.generate(chunk, language=language or 'auto', transcript_mode='verbatim',
                               word_timestamps=False)
            return r.text.strip(), []
        return r.text.strip(), [(w['word'], w['start'], w['end'])
                                for s in r.segments for w in s.get('words', [])]
    model = whisper(backend)
    if model is None:
        raise RuntimeError("Whisper 모델을 불러오지 못했습니다.")
    segments, _ = model.transcribe(chunk, language=language, beam_size=5, best_of=5,
                                   condition_on_previous_text=False, vad_filter=False, word_timestamps=True)
    segments = list(segments)
    return ''.join(s.text for s in segments).strip(), [
        (w.word, w.start, w.end) for s in segments for w in (s.words or [])]


def transcribe(audio_path, backend, languages, whisper, report):
    from faster_whisper.audio import decode_audio
    if languages not in LANGUAGES or backend not in ENGINES:
        raise ValueError("잘못된 언어 또는 전사 모델입니다.")
    allowed = languages.split('-')
    fixed = allowed[0] if len(allowed) == 1 else None
    with lock:
        audio = decode_audio(str(audio_path), sampling_rate=RATE)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError("오디오를 읽을 수 없습니다.")
        try:
            turns = acoustic_turns(audio)
        except Exception as error:
            report['speaker_error'] = type(error).__name__
            turns = []
        rows, reviews, engines = [], [], set()
        report.update(samples=len(audio), processed=0, review=reviews, fallback_count=0,
                      timing_fallbacks=0, engines=[], speaker_count=len({s for _, _, s in turns}))
        current = backend
        for i, j in ranges(audio, fixed is None):
            if i != report['processed']:
                raise RuntimeError("전사 구간이 연속되지 않습니다.")
            chunk = audio[i:j]
            start, end = i/RATE, j/RATE
            region = [(a,b,s) for a,b,s in turns if a < end and b > start]
            if not np.any(chunk):
                report['processed'] = j
                continue
            try:
                text, words = recognize(chunk, current, fixed, whisper)
            except Exception as exc:
                if current not in ('cohere', 'nano'):
                    raise
                report['stt_error'] = type(exc).__name__
                current = 'large-v3-turbo'
                report['fallback_count'] += 1
                text, words = recognize(chunk, current, fixed, whisper)
            engines.add(current)
            reason = None
            if not text and (region or (not turns and np.max(np.abs(chunk)) > .01)):
                reason = "음성 감지·빈 전사"
            elif text and script(text) not in [None, *allowed]:
                reason = "선택 언어 외 출력"
            elif re.search(r'(.{3,24}?)\1{3,}', canonical(text)):
                reason = "연속 반복"
            elif text and not words:
                report['timing_fallbacks'] += 1
                reason = "단어 시간 미확인"
            elif words and region:
                # Voice activity that no word covers often signals a dropped language switch.
                bounds = [0.] + [w[2] for w in words]
                stops = [w[1] for w in words] + [end-start]
                if any(min(end, start+r,b)-max(start+l,a) > 1.2
                       for l,r in zip(bounds,stops) if r-l>1.2 for a,b,_ in region):
                    reason = "발화 공백"
            if reason:
                alt = ''
                wrong_language = reason == "선택 언어 외 출력"
                if wrong_language or (current in ('cohere','nano') and reason != "단어 시간 미확인"):
                    try:
                        retry_language = fixed
                        if wrong_language and not fixed:
                            probabilities = dict(whisper('large-v3-turbo').detect_language(audio=chunk)[2])
                            retry_language = max(allowed, key=lambda key: probabilities.get(key, 0))
                        alt, alt_words = recognize(chunk, 'large-v3-turbo', retry_language, whisper)
                        report['fallback_count'] += 1
                        if alt and (not text or (wrong_language and script(alt) in allowed)):
                            text, words, alt = alt, alt_words, text
                            engines.add('large-v3-turbo')
                    except Exception:
                        reason += " · 대체 전사 실패"
                reviews.append((timestamp(start),timestamp(end),reason,text,alt))
            if text:
                rows.extend(transcript_lines(start, end, text, words, region))
            report['processed'] = j
        report['engines'] = sorted(engines)
        if report['processed'] != len(audio):
            raise RuntimeError("전사 끝 구간을 확인하지 못했습니다.")
        if any(label.startswith("화자 ") and label[-1].isdigit() for _,label,_ in rows):
            report['speaker_text'] = '\n'.join(f"- [{timestamp(t)}] **{label}**: {s}" for t,label,s in rows)
        return '\n'.join(f"[{timestamp(t)}] {s}" for t,_,s in rows)


def label_saved_transcript(audio_path, transcript):
    """Use original line boundaries for sessions without word-level times."""
    from faster_whisper.audio import decode_audio
    entries = []
    for line in transcript.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\[((?:\d+:)?\d+:\d{2})\]\s*(.+)", line)
        if not match:
            raise ValueError("타임스탬프 형식을 확인해주세요. 원문은 그대로 유지했습니다.")
        stamp, text = match.groups()
        seconds = 0
        for part in stamp.split(":"):
            seconds = seconds * 60 + int(part)
        if entries and seconds < entries[-1][0]:
            raise ValueError("녹취 시각이 순서대로 정렬되어 있지 않습니다.")
        entries.append((seconds, stamp, text))
    if not entries:
        raise ValueError("타임스탬프가 있는 발화가 없습니다.")
    with lock:
        audio = decode_audio(str(audio_path), sampling_rate=RATE)
        turns = acoustic_turns(audio)
    duration = len(audio) / RATE
    if entries[-1][0] >= duration:
        raise ValueError("오디오 길이와 녹취 시각이 일치하지 않습니다.")
    rows = []
    count = 0
    for i, (start, stamp, text) in enumerate(entries):
        end = entries[i+1][0] if i+1 < len(entries) else duration
        if end <= start or (i and start == entries[i-1][0]):
            label = "화자 미확인"
        else:
            # Legacy timestamps have second precision and can precede long pauses.
            label = speaker_at(turns, start, min(end, start+6))
        count += int(label[-1].isdigit())
        rows.append(f"- [{stamp}] **{label}**: {text}")
    if not count:
        raise ValueError("음성에서 구별 가능한 화자 구간을 찾지 못했습니다.")
    return "\n".join(rows), count, len(rows)
