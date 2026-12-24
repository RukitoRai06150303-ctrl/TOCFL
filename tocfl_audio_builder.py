"""Build compressed, independently concatenable audio clips for TOCFL.
Input: public index.html vocabulary data only. Output: 4 banks plus a manifest.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import numpy as np

RATE = 24000
BITRATE = 48000
FRAME_BYTES = 144
DECKS = ('B1', 'B2', 'PICK', 'PICK2')
GAPS = (400, 600, 1000, 2000, 3000)

def read_seed(path):
    source = Path(path).read_text(encoding="utf-8")
    start = source.index("let seed=") + len("let seed=")
    seed, _ = json.JSONDecoder().raw_decode(source[start:])
    for deck in DECKS:
        assert isinstance(seed[deck], list) and seed[deck], f"Invalid deck: {deck}"
        assert all(isinstance(row["w"], str) and isinstance(row["j"], str) for row in seed[deck])
    return seed

def encode(samples):
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not np.isfinite(samples).all() or samples.size == 0:
        raise ValueError("Invalid PCM")
    payload = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le",
         "-ar", str(RATE), "-ac", "1", "-i", "pipe:0", "-c:a", "libmp3lame",
         "-b:a", "48k", "-ar", str(RATE), "-ac", "1", "-reservoir", "0",
         "-write_xing", "0", "-id3v2_version", "0", "-write_id3v1", "0",
         "-f", "mp3", "pipe:1"],
        input=np.clip(samples, -1, 1).astype("<f4").tobytes(),
        stdout=subprocess.PIPE, check=True,
    ).stdout
    if not payload or len(payload) % FRAME_BYTES or any(
        payload[i] != 255 or (payload[i+1] & 224) != 224
        for i in range(0, len(payload), FRAME_BYTES)
    ):
        raise ValueError("MP3 not in expected tag-free 48kbps CBR frame format")
    return payload

def clean_audio(samples):
    a = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not np.isfinite(a).all() or not a.size:
        raise ValueError("Speech engine produced invalid audio")
    peak = np.max(np.abs(a))
    if peak < 0.0005:
        raise ValueError("Speech engine produced only silence")
    # Preserve soft starts/ends. Do not chop phonemes.
    ix = np.flatnonzero(np.abs(a) > max(0.001, peak * 0.004))
    if ix.size:
        a = a[max(0, ix[0]-2400):min(a.size, ix[-1]+2401)]
    if peak > 0.92:
        a *= 0.92 / peak
    return np.pad(a, (960, 960))

def make_speaker():
    import torch
    from kokoro import KPipeline
    from opencc import OpenCC
    torch.set_num_threads(3)
    # The newer Mandarin model is substantially better than the original multilingual Mandarin voice.
    # It is Mandarin, not a certified Taiwan-accent recording.
    repo = "hexgrad/Kokoro-82M-v1.1-zh"
    english = KPipeline(lang_code="a", repo_id=repo, model=False)
    def english_phones(text):
        return next(english(text)).phonemes
    zh = KPipeline(lang_code="z", repo_id=repo, device="cpu", en_callable=english_phones)
    ja = KPipeline(lang_code="j", repo_id="hexgrad/Kokoro-82M", device="cpu")
    cc = OpenCC("t2s")
    def speech(lang, text):
        text = text.replace("…", "、" if lang == "ja" else "，")
        text = re.sub(r"[～〜~]", "", text).strip()
        if not text:
            raise ValueError("Empty text")
        pipeline, voice = (zh, "zf_001") if lang == "zh" else (ja, "jf_alpha")
        if lang == "zh":
            text = cc.convert(text)
        if not text.endswith(("。", "！", "？", "!", "?", "、", "，")):
            text += "。"
        chunks = []
        with torch.inference_mode():
            for result in pipeline(text, voice=voice, speed=1.0):
                audio = result.audio
                if audio is not None:
                    if hasattr(audio, "detach"):
                        audio = audio.detach().cpu().numpy()
                    chunks.append(np.asarray(audio, dtype=np.float32))
        if not chunks:
            raise RuntimeError(f"No synthesized audio for {lang}: {text}")
        return clean_audio(np.concatenate(chunks))
    return speech

def build(seed, speaker, out, decks=DECKS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    silence = {str(ms): encode(np.zeros(round(RATE*ms/1000), np.float32)) for ms in GAPS}
    manifest = {
        "format": "TOCFL-AUDIO-V1", "bitrate": BITRATE,
        "voices": {"zh": "Kokoro v1.1 zh / zf_001 (標準中国語・台湾アクセントの保証なし)",
                   "ja": "Kokoro / jf_alpha"},
        "decks": {}
    }
    total = sum(len(seed[d]) for d in decks)
    done = 0
    def get(lang, text):
        key = (lang, text)
        if key not in cache:
            cache[key] = encode(speaker(lang, text))
        return cache[key]
    for deck in decks:
        fname = f"tocfl_audio_{deck}.mp3"
        filepath = out / fname
        entries = []
        with filepath.open("wb") as f:
            def write(data):
                span = [f.tell(), len(data)]
                f.write(data)
                return span
            gaps = {key: write(data) for key, data in silence.items()}
            for row in seed[deck]:
                w, j = row["w"], row["j"]
                if not w.strip() or not j.strip():
                    raise ValueError(f"Missing vocabulary: {deck}, {w}")
                entries.append({"w": w, "j": j, "zh": write(get("zh", w)), "ja": write(get("ja", j))})
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"Generated {done}/{total}: {deck} {w}", flush=True)
        size = filepath.stat().st_size
        if not 0 < size < 90*1024*1024:
            raise RuntimeError(f"Invalid size for {deck}: {size}")
        digest = hashlib.sha256(filepath.read_bytes()).hexdigest()
        manifest["decks"][deck] = {"file": fname, "bytes": size, "sha256": digest,
                                    "gaps": gaps, "entries": entries}
        print(f"Finished {deck}: {len(entries)} items, {size/1048576:.1f} MiB", flush=True)
    # Write manifest last, only after every selected deck is successfully synthesized.
    (out / "tocfl_audio_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return manifest

def combine(seed, source, out):
    """Check every generated deck against the current vocabulary before publishing."""
    import shutil
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    combined = None
    for deck in DECKS:
        folder = source / ("vocab-audio-" + deck)
        partial = json.loads((folder / "tocfl_audio_manifest.json").read_text(encoding="utf-8"))
        if partial.get("format") != "TOCFL-AUDIO-V1" or partial.get("bitrate") != BITRATE:
            raise ValueError(f"Invalid format: {deck}")
        data = partial["decks"][deck]
        expected = [(r["w"], r["j"]) for r in seed[deck]]
        actual = [(r["w"], r["j"]) for r in data["entries"]]
        if expected != actual:
            raise ValueError(f"Vocabulary changed during generation: {deck}")
        filename = f"tocfl_audio_{deck}.mp3"
        if data["file"] != filename:
            raise ValueError(f"Unexpected filename: {deck}")
        bank = (folder / filename).read_bytes()
        if len(bank) != data["bytes"] or hashlib.sha256(bank).hexdigest() != data["sha256"]:
            raise ValueError(f"Corrupt audio bank: {deck}")
        if not bank or len(bank) % FRAME_BYTES:
            raise ValueError(f"Wrong MP3 frame size: {deck}")
        for span in [*data["gaps"].values(), *(r[k] for r in data["entries"] for k in ("zh", "ja"))]:
            start, length = span
            if start < 0 or length <= 0 or start % FRAME_BYTES or length % FRAME_BYTES or start + length > len(bank):
                raise ValueError(f"Invalid clip: {deck}")
        if combined is None:
            combined = {**partial, "decks": {}}
        # Publish the default whole-deck playlist as a real, seekable MP3 URL.
        # No speech is synthesized again: use the exact clips already verified.
        listen_name = f"tocfl_audio_listen_{deck}.mp3"
        listen = out / listen_name
        with listen.open("wb") as f:
            for entry in data["entries"]:
                for start, length in (entry["zh"], data["gaps"]["1000"],
                                      entry["ja"], data["gaps"]["600"]):
                    f.write(bank[start:start+length])
        listen_bytes = listen.stat().st_size
        if not 0 < listen_bytes < 95*1024*1024:
            raise RuntimeError(f"Full playlist is too large for GitHub: {deck}: {listen_bytes}")
        data["listen"] = {"file": listen_name, "bytes": listen_bytes,
                          "sha256": hashlib.sha256(listen.read_bytes()).hexdigest()}
        combined["decks"][deck] = data
        shutil.copyfile(folder / filename, out / filename)
    (out / "tocfl_audio_manifest.json").write_text(json.dumps(combined, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

def reuse_existing(seed, source, out):
    """Upgrade already-published V1 audio banks without running synthesis."""
    import shutil
    import tempfile
    source = Path(source)
    manifest = json.loads((source / "tocfl_audio_manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        for deck in DECKS:
            folder = Path(tmp) / ("vocab-audio-" + deck)
            folder.mkdir()
            entry = manifest["decks"][deck]
            filename = f"tocfl_audio_{deck}.mp3"
            if entry["file"] != filename:
                raise ValueError(f"Unexpected filename: {deck}")
            shutil.copyfile(source / filename, folder / filename)
            partial = {**manifest, "decks": {deck: entry}}
            (folder / "tocfl_audio_manifest.json").write_text(json.dumps(partial, ensure_ascii=False), encoding="utf-8")
        combine(seed, tmp, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", choices=DECKS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--combine", metavar="DIR")
    mode.add_argument("--reuse", metavar="DIR")
    parser.add_argument("--out", default="generated-audio")
    args = parser.parse_args()
    seed = read_seed("index.html")
    if args.combine:
        combine(seed, args.combine, args.out)
    elif args.reuse:
        reuse_existing(seed, args.reuse, args.out)
    else:
        speaker = make_speaker()
        for lang, phrase in (("zh", "你好"), ("ja", "こんにちは")):
            encode(speaker(lang, phrase))
        build(seed, speaker, args.out, (args.deck,) if args.deck else DECKS)
