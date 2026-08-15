"""High-quality vocal/instrumental separation, SpectraLayers "Unmix Song" class.

Uses a Mel-Band Roformer model (the engine behind Ultimate Vocal Remover) via
audio-separator, run on Apple Silicon (MPS). Base htdemucs (generate_all_stems.py)
discards too much instrumental and bleeds vocals; these models keep far more
instrumental with near-zero bleed - on the 016-08_42 reference they match a
SpectraLayers "high" export to within ~0.98 spectral correlation.

For each <name>.mp3 it writes, next to it:
  <name>.hn.wav  - high-quality no-vocals (instrumental)
  <name>.hv.wav  - high-quality vocals
Outputs are 32-bit PCM (the mp3 is decoded to float first so nothing is
quantized to 16-bit). Existing .hn/.hv files are skipped unless --overwrite.

Usage:
  .venv/bin/python generate_hq_stems.py                 # all mp3s under mp3/
  .venv/bin/python generate_hq_stems.py mp3/spravka     # a subtree
  .venv/bin/python generate_hq_stems.py a.mp3 b.mp3      # specific files
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from audio_separator.separator import Separator

MP3_DIR = Path("mp3")
DEFAULT_MODEL = "mel_band_roformer_instrumental_becruily.ckpt"


def collect_mp3s(paths):
    if not paths:
        paths = [MP3_DIR]
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(p.rglob("*.mp3"))
        elif p.suffix.lower() == ".mp3":
            out.append(p)
    return [m for m in out if m.stem]  # skip dotfiles like ".mp3"


def min_input_len(sep):
    """Roformer processes fixed-size chunks; a clip that is one chunk or shorter
    crashes the model's overlap_add (the single-chunk tail path mishandles the
    STFT-framed output length). Anything longer than one chunk is fine, so the
    safe minimum is one chunk plus a second of margin."""
    cfg = sep.model_instance.model_data_cfgdict
    hop = getattr(cfg.model, "stft_hop_length", None) or cfg.audio.hop_length
    chunk = int(hop) * (int(cfg.inference.dim_t) - 1)
    return chunk + int(cfg.audio.sample_rate)


def separate_hq(sep, work, mp3, inst_dst, voc_dst, min_len):
    # Decode to 32-bit float first so the separator writes 32-bit, not 16-bit.
    # The separator writes into its (fixed) output_dir=work using the input's
    # basename, so give each track a unique input name to avoid collisions.
    src = work / f"{mp3.stem}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3),
         "-c:a", "pcm_f32le", str(src)],
        check=True,
    )
    # Pad clips shorter than one chunk up to a full chunk of silence, then trim
    # the stems back to the original length.
    data, sr = sf.read(str(src), always_2d=True)
    n = len(data)
    if n < min_len:
        data = np.concatenate([data, np.zeros((min_len - n, data.shape[1]))])
        sf.write(str(src), data, sr, subtype="FLOAT")

    outs = [work / o for o in sep.separate(str(src))]
    voc = next(o for o in outs if "voc" in o.name.lower())
    inst = next(o for o in outs if o != voc)
    for o, dst in ((inst, inst_dst), (voc, voc_dst)):
        # Roformer resamples to the model rate, so stems come back at out_sr,
        # which may differ from sr (e.g. a 48kHz input returns 44.1kHz). Write at
        # out_sr and trim the padding (n is in input samples) scaled to it, or
        # the file gets mislabeled and plays at the wrong speed/duration.
        y, out_sr = sf.read(str(o), always_2d=True)
        keep = round(n * out_sr / sr)
        sf.write(str(dst), y[:keep], out_sr, subtype="PCM_32")
        o.unlink(missing_ok=True)
    src.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="mp3 files or dirs (default: mp3/)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="audio-separator model filename")
    ap.add_argument("--overwrite", action="store_true", help="re-separate even if outputs exist")
    args = ap.parse_args()

    mp3s = collect_mp3s(args.paths)
    todo = [m for m in mp3s
            if args.overwrite
            or not (m.with_suffix(".hn.wav").exists() and m.with_suffix(".hv.wav").exists())]
    if not todo:
        print("nothing to do (all stems present; use --overwrite to redo)")
        return

    print(f"loading model {args.model} ...", flush=True)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        sep = Separator(output_dir=str(work), output_format="WAV")
        sep.load_model(model_filename=args.model)
        min_len = min_input_len(sep)

        for mp3 in todo:
            inst_dst, voc_dst = mp3.with_suffix(".hn.wav"), mp3.with_suffix(".hv.wav")
            print(f"separating {mp3} ...", flush=True)
            separate_hq(sep, work, mp3, inst_dst, voc_dst, min_len)
            print(f"  wrote {inst_dst} and {voc_dst}", flush=True)


if __name__ == "__main__":
    main()
