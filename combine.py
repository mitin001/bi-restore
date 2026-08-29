#!/usr/bin/env python3
"""Fuse several takes of the same performance into one clean track.

Pass any number of wav files -- all recordings of the same performance. The
tool reconstructs the underlying music by exploiting the redundancy between
takes: the melody is common to all of them, while each take's noise, sound
effects, and voiceover-removal notches are unique to that take. Working per
time-frequency bin, content shared across takes is kept and anything present
in only one take is rejected as an outlier.

Everything is automatic:

  1. Alignment. The longest take anchors the timeline. Every other take is
     matched to it by FFT cross-correlation (integer lag + polarity), and its
     clock drift -- the takes come from different devices, so they run at
     slightly different rates -- is removed by a linear resample calibrated
     from the residual lag measured near both ends of the overlap.

  2. Fusion. The longest take is the backbone; it is kept everywhere so the
     output has one continuous timeline, level, and (coherent) phase -- no
     region switching and so no sudden jumps in loudness. The other takes,
     level-matched to it, only CORRECT it per time-frequency bin: the target
     magnitude is the median of the takes present there, and the backbone is
     multiplied by target/backbone. Noise the backbone alone has is pulled
     down toward the others (median rejects the outlier); frequencies notched
     out of the backbone but still present in another take are filled back in,
     borrowing that take's phase. Where no other take overlaps, the backbone
     passes through untouched.

  3. Reconstruction. A few Griffin-Lim passes reconcile the filled-in bins
     with the backbone's phase, then the signal is rendered by overlap-add
     and peak-normalized.

Because fusion never invents content, notched-out frequencies are recovered
only where another take still has them; a passage missing from every take
stays missing. Clock drift decorrelates the takes at the sample level, so all
fusion is done on magnitude spectra, never on raw waveforms.

Requires: numpy, ffmpeg on PATH.
"""
import argparse
import glob
import os
import shutil
import subprocess
import tempfile

import numpy as np

SR = 44100
WIN = 2048
HOP = 512
CHANNELS = 2
BITFMT = "pcm_s24le"

GL_ITERS = 15          # Griffin-Lim passes to reconcile filled-in bins
CAL_HALF = 1 << 17     # half-length of each drift-calibration window (~3.0 s)
GAIN_CAP = 4.0         # most a bin may be boosted when filling a notch
BAND_HI_HZ = 2000.0    # melodic band used for per-take level matching
TONAL_PCT = 40         # frames below this flatness percentile are "melodic"
LEVEL_PCT = 75         # melodic level = this percentile of melodic-frame energy


def decode(path, channels):
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
         "-ac", str(channels), "-ar", str(SR), "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype="<f4").astype(np.float64).reshape(-1, channels)


def find_lag(a, b):
    """Lag L and sign so a[n] aligns with b[n+L]; sign = correlation polarity."""
    na, nb = len(a), len(b)
    n = 1
    while n < na + nb:
        n *= 2
    cc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    cc = np.concatenate([cc[-(na - 1):], cc[:nb]])
    lags = np.arange(-(na - 1), nb)
    k = int(np.argmax(np.abs(cc)))
    return int(lags[k]), float(np.sign(cc[k]))


def local_lag(ref, x, center, half):
    """Residual lag near `center` (ref index): ref[center+k] aligns x[center+k+d]."""
    lo, hi = center - half, center + half
    a = ref[max(0, lo):min(len(ref), hi)]
    b = x[max(0, lo):min(len(x), hi)]
    n = min(len(a), len(b))
    if n < half:
        return 0
    d, _ = find_lag(a[:n], b[:n])
    return d


def align_take(ref_mono, take):
    """Map a take (stereo) onto the reference timeline: lag, polarity, drift.

    Returns (aligned_stereo[len(ref), CHANNELS], valid_sample[len(ref)]).
    """
    x_mono = take.mean(1)
    lag, sign = find_lag(ref_mono, x_mono)
    x_mono = x_mono * sign

    # Reference indices covered by this take after the coarse lag.
    cov_lo, cov_hi = max(0, -lag), min(len(ref_mono), len(x_mono) - lag)
    span = cov_hi - cov_lo
    c0 = cov_lo + span // 4
    c1 = cov_lo + 3 * span // 4

    # Residual lag near both ends -> linear drift over the reference timeline.
    coarse = np.zeros(len(x_mono))  # x shifted so index n aligns ref index n
    xr0 = np.interp(np.arange(len(ref_mono)) + lag, np.arange(len(x_mono)),
                    x_mono, left=0.0, right=0.0)
    r0 = local_lag(ref_mono, xr0, c0, CAL_HALF)
    r1 = local_lag(ref_mono, xr0, c1, CAL_HALF)
    slope = (r1 - r0) / (c1 - c0) if c1 > c0 else 0.0

    n = np.arange(len(ref_mono))
    xi = n + lag + r0 + slope * (n - c0)          # reference index -> take index
    valid = (xi >= 0) & (xi <= len(take) - 1)

    aligned = np.zeros((len(ref_mono), CHANNELS))
    src = np.arange(len(take))
    for ch in range(CHANNELS):
        aligned[:, ch] = sign * np.interp(xi, src, take[:, ch], left=0.0, right=0.0)
    aligned[~valid] = 0.0
    print(f"    lag {lag:+d} ({lag / SR:+.3f} s)  polarity {sign:+.0f}  "
          f"drift {slope * 1e6:+.1f} ppm  covers {valid.mean() * 100:.0f}%")
    return aligned, valid


def stft(x):
    win = np.hanning(WIN)
    nf = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(nf)[:, None]
    frames = x[idx] * win
    return np.fft.rfft(frames, axis=1)          # [frames, bins]


def istft(S, length):
    win = np.hanning(WIN)
    frames = np.fft.irfft(S, n=WIN, axis=1) * win
    out = np.zeros(length + WIN)
    norm = np.zeros(length + WIN)
    w2 = win ** 2
    for i in range(frames.shape[0]):
        s = i * HOP
        out[s:s + WIN] += frames[i]
        norm[s:s + WIN] += w2
    norm[norm < 1e-8] = 1e-8
    return (out / norm)[:length]


def griffin_lim(S0, length):
    """Reconstruct a signal whose STFT magnitude matches |S0|, seeded by S0."""
    mag = np.abs(S0)
    S = S0.copy()
    for _ in range(GL_ITERS):
        x = istft(S, length)
        S = stft(x)
        S = mag * np.exp(1j * np.angle(S))
    return istft(S, length)


def frame_valid(valid_sample, nframes):
    """A frame is valid if its center sample is covered by the take."""
    centers = HOP * np.arange(nframes) + WIN // 2
    centers = np.clip(centers, 0, len(valid_sample) - 1)
    return valid_sample[centers]


def melodic_level(mag, bin_hi):
    """Robust melodic loudness of a magnitude spectrogram, in dB.

    Tonal (low-flatness) frames are the sustained musical content; a high
    percentile of THEIR energy tracks the melody's level and ignores both
    quiet gaps and loud broadband effects that would skew a plain average.
    """
    band = mag[:, :bin_hi] ** 2 + 1e-12
    energy = band.sum(1)
    flat = np.exp(np.mean(np.log(band), axis=1)) / np.mean(band, axis=1)
    tonal = flat <= np.percentile(flat, TONAL_PCT)
    e = energy[tonal] if tonal.any() else energy
    return 10.0 * np.log10(np.percentile(e, LEVEL_PCT))


def fuse_channel(specs, scale, fvalid, ref_i):
    """Correct the backbone take with the others; return a complex STFT.

    specs[t]: complex STFT [F, B]; scale[t]: level-match gain; fvalid[t]: [F].
    """
    mags = np.array([np.abs(specs[t]) * scale[t] for t in range(len(specs))])
    ref_mag = mags[ref_i]
    A = np.where(fvalid[:, :, None], mags, np.nan)
    with np.errstate(all="ignore"):
        target = np.nanmedian(A, axis=0)                 # consensus magnitude
    target = np.nan_to_num(target, nan=0.0)

    gain = np.clip(target / (ref_mag + 1e-9), 0.0, GAIN_CAP)
    out = specs[ref_i] * scale[ref_i] * gain             # keep backbone phase

    # Notch fill: the backbone is silent here but another take is not, so
    # take the loudest such take's magnitude and phase.
    fillable = (ref_mag < 1e-3 * target) & (target > 1e-6)
    best_mag = np.full_like(target, -1.0)
    best_phase = np.zeros_like(target)
    for t in range(len(specs)):
        if t == ref_i:
            continue
        m = np.where(fvalid[t][:, None], mags[t], -1.0)
        better = m > best_mag
        best_mag = np.where(better, m, best_mag)
        best_phase = np.where(better, np.angle(specs[t]), best_phase)
    out = np.where(fillable & (best_mag > 0),
                   target * np.exp(1j * best_phase), out)
    return out


def write_lof(path, wavs, valids):
    """Write a .lof list of each take with its offset on the output timeline.

    A take's offset is the time of its first sample valid on the reference
    timeline; the backbone (valid throughout) starts at 0.
    """
    with open(path, "w") as f:
        for w, v in zip(wavs, valids):
            offset = int(np.argmax(v)) / SR
            f.write(f'file "{os.path.abspath(w)}" offset {offset:.9f}\n')
    print(f"wrote {path}  ({len(wavs)} takes)")


def demucs_cleanup(fused_path, out_path):
    """Separate with Demucs and keep the instrumental stem.

    The takes are already voiceover-removed, so a residual stray effect or
    vocal-like transient lands in Demucs's 'vocals' stem; 'no_vocals' is the
    melodic content with it gone. Returns True if cleanup ran.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    demucs = os.path.join(here, ".venv", "bin", "demucs")
    if not os.path.exists(demucs):
        demucs = shutil.which("demucs")
    if not demucs:
        print("  demucs not found; output is fusion only")
        return False
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([demucs, "--two-stems", "vocals", "-o", td, fused_path],
                       check=True, capture_output=True)
        name = os.path.splitext(os.path.basename(fused_path))[0]
        stem = os.path.join(td, "htdemucs", name, "no_vocals.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", stem,
                        "-c:a", BITFMT, out_path], check=True)
    return True


def collect_wavs(paths):
    """Expand each arg: a dir yields its wavs (recursively), a file is kept."""
    wavs = []
    for path in paths:
        if os.path.isdir(path):
            found = sorted(glob.glob(os.path.join(path, "**", "*.wav"),
                                     recursive=True))
            if not found:
                raise SystemExit(f"no wav files found under {path}")
            wavs.extend(found)
        else:
            wavs.append(path)
    return wavs


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wavs", nargs="+", metavar="WAV",
                   help="takes to fuse; a directory is expanded to its wavs")
    p.add_argument("-o", "--output", default="combined.wav")
    args = p.parse_args()

    args.wavs = collect_wavs(args.wavs)
    takes = [decode(w, CHANNELS) for w in args.wavs]
    ref_i = int(np.argmax([len(t) for t in takes]))       # longest anchors time
    ref = takes[ref_i]
    ref_mono = ref.mean(1)
    N = len(ref)
    print(f"reference = {args.wavs[ref_i]} ({N / SR:.2f} s)")

    aligned, valids = [], []
    for i, t in enumerate(takes):
        if i == ref_i:
            aligned.append(ref.copy())
            valids.append(np.ones(N, dtype=bool))
        else:
            print(f"  aligning {args.wavs[i]}:")
            a, v = align_take(ref_mono, t)
            aligned.append(a)
            valids.append(v)

    nf = 1 + (N - WIN) // HOP
    fvalid = np.array([frame_valid(v, nf) for v in valids])   # [T, F]

    # Level-match every take to the backbone's melodic loudness (measured on
    # each take's own valid frames) so the correction gain sits around 1.
    bin_hi = int(BAND_HI_HZ / (SR / WIN)) + 1
    ref_lvl = melodic_level(np.abs(stft(ref.mean(1)))[fvalid[ref_i]], bin_hi)
    scale = np.ones(len(takes))
    for i in range(len(takes)):
        if i == ref_i:
            continue
        m = np.abs(stft(aligned[i].mean(1)))[fvalid[i]]
        lvl = melodic_level(m, bin_hi) if len(m) else ref_lvl
        scale[i] = 10.0 ** ((ref_lvl - lvl) / 20.0)
        print(f"  {args.wavs[i]}: melodic {lvl:.1f} dB -> gain {scale[i]:.3f}")

    out = np.zeros((N, CHANNELS))
    for ch in range(CHANNELS):
        specs = [stft(a[:, ch]) for a in aligned]
        fused = fuse_channel(specs, scale, fvalid, ref_i)
        out[:, ch] = griffin_lim(fused, N)
        print(f"  channel {ch}: reconstructed {N / SR:.2f} s")

    peak = np.max(np.abs(out))
    if peak > 0:
        out *= 0.99 / peak
    out = np.clip(out, -1.0, 1.0).astype("<f4")

    fused_path = os.path.splitext(args.output)[0] + ".fused.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR),
         "-ac", str(CHANNELS), "-i", "-", "-c:a", BITFMT, fused_path],
        input=out.tobytes(), check=True)
    print(f"fused {fused_path}  ({N / SR:.2f} s, {CHANNELS} ch)")

    write_lof(os.path.splitext(args.output)[0] + ".lof", args.wavs, valids)

    print("cleanup: demucs")
    if demucs_cleanup(fused_path, args.output):
        print(f"wrote {args.output}  (fusion + demucs cleanup)")
    else:
        shutil.copyfile(fused_path, args.output)
        print(f"wrote {args.output}  (fusion only)")


if __name__ == "__main__":
    main()
