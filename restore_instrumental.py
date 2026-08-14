#!/usr/bin/env python3
"""
Restore a background instrumental from many noisy, unaligned broadcast fragments.

The problem
-----------
A single instrumental was used as the bed under many broadcasts. Each captured
fragment holds the SAME music plus per-clip garbage: broadband noise, occasional
sfx, and voiceover residue. Fragments start at unknown offsets, overlap only
partially, and each broadcast applied its own EQ/compression.

The idea
--------
The music is the component that is *coherent* across fragments once they are
aligned; the garbage is *idiosyncratic* to each fragment. So we:

  1. decode everything to one sample-rate / channel layout,
  2. estimate each fragment's global offset on a shared timeline,
  3. normalize gain + polarity against a running estimate,
  4. combine per sample with a robust estimator (trimmed mean) that rejects the
     minority of clips carrying an sfx/voice spike at that instant while
     averaging down the uncorrelated noise in the rest.

Two things make step 2 hard and are the crux of this script:

  * The music repeats, and clips are heavily contaminated, so a single
    whole-clip cross-correlation is ambiguous. We instead slide short windows
    across a clip and take a *consensus*: clean windows all vote for the one
    true offset, contaminated windows scatter and are outvoted.
  * Correlation is done partially-whitened (GCC with a small regularizer) so it
    tolerates the differing EQ between broadcasts without the noise-fragility of
    pure PHAT, and on a decimated signal for speed, then refined at full rate to
    sub-sample precision so the coherent average doesn't comb-filter.

Only needs numpy + ffmpeg/ffprobe (no scipy/soundfile), so it runs anywhere.

Usage
-----
  python3 restore_instrumental.py --clips 'basic1/*.wav' --out restored.wav
  python3 restore_instrumental.py --clips 'basic1/*.wav' --out restored.wav \
      --reference basic1.wav          # optional: score against a known original
"""

import argparse
import glob
import subprocess
import sys
import warnings

import numpy as np

EPS = 1e-12


# ----------------------------------------------------------------------------
# I/O via ffmpeg (avoids soundfile/scipy)
# ----------------------------------------------------------------------------
def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True).stdout.split()
    return int(out[0]), int(out[1])


def read_audio(path, sr, ch):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path,
         "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(ch), "-ar", str(sr),
         "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, ch).astype(np.float64)


def write_audio(path, data, sr):
    data = np.clip(data, -1.0, 1.0).astype(np.float32)
    ch = data.shape[1]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "-",
         "-c:a", "pcm_s16le", path],
        input=data.tobytes(), check=True)


# ----------------------------------------------------------------------------
# Small DSP helpers
# ----------------------------------------------------------------------------
def next_fast_len(n):
    """Smallest >= n that is 5-smooth (fast for numpy FFT)."""
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def decimate(x, f):
    """Cheap anti-aliased downsample by integer f (boxcar mean then stride)."""
    if f <= 1:
        return x.astype(np.float64)
    n = (len(x) // f) * f
    return x[:n].reshape(-1, f).mean(axis=1)


def frac_shift(x, d):
    """Shift x by d samples (fractional ok) via FFT phase ramp. +d delays."""
    n = x.shape[0]
    phase = np.exp(-2j * np.pi * np.fft.rfftfreq(n) * d)
    X = np.fft.rfft(x, axis=0)
    if X.ndim == 2:
        phase = phase[:, None]
    return np.fft.irfft(X * phase, n, axis=0)


def fit_gain(ref_seg, frag_seg):
    denom = float(np.sum(frag_seg * frag_seg))
    if denom < EPS:
        return 1.0
    return float(np.sum(ref_seg * frag_seg)) / denom


# ----------------------------------------------------------------------------
# Correlation
# ----------------------------------------------------------------------------
def corr_curve(A_ref, ref_len, sig, n, alpha):
    """Partially-whitened cross-correlation of sig against a reference whose
    rfft `A_ref` (length n) is precomputed. Returns the linear-lag curve and the
    index of zero lag. Lag>0 means sig sits later than ref start."""
    B = np.fft.rfft(sig, n)
    R = A_ref * np.conj(B)
    if alpha > 0:
        w = np.abs(R)
        R = R / (w + alpha * w.max() + EPS)
    cc = np.fft.irfft(R, n)
    m = len(sig)
    # valid linear lags run from -(m-1) .. (ref_len-1)
    cc = np.concatenate((cc[n - (m - 1):], cc[:ref_len]))
    return cc, (m - 1)


def peak_and_psr(cc, excl=8):
    i = int(np.argmax(cc))
    peak = cc[i]
    masked = cc.copy()
    lo, hi = max(0, i - excl), min(len(cc), i + excl + 1)
    masked[lo:hi] = -np.inf
    return i, peak, peak / (abs(masked.max()) + EPS)


def consensus_offset(A_ref_low, ref_len_low, clip_low, n_low, sr_low,
                     alpha, win_s=3.0, hop_s=1.5, bin_s=0.01):
    """Robust global offset (in low-rate samples) of clip within reference.
    Slides windows across the clip; each votes for a clip-start; the highest
    scoring cluster of votes wins. Returns (clip_start, score, n_votes)."""
    w = int(win_s * sr_low)
    h = max(1, int(hop_s * sr_low))
    if len(clip_low) <= w:
        cc, zero = corr_curve(A_ref_low, ref_len_low, clip_low, n_low, alpha)
        i, _, psr = peak_and_psr(cc)
        return float(i - zero), psr, 1
    starts, scores = [], []
    for st in range(0, len(clip_low) - w + 1, h):
        cc, zero = corr_curve(A_ref_low, ref_len_low, clip_low[st:st + w],
                              n_low, alpha)
        i, _, psr = peak_and_psr(cc)
        starts.append((i - zero) - st)  # implied clip-start on ref timeline
        scores.append(psr)
    starts = np.array(starts, float)
    scores = np.array(scores, float)
    binw = max(1, int(bin_s * sr_low))
    keys = np.round(starts / binw).astype(int)
    best = (0.0, -1.0, 0)
    for k in np.unique(keys):
        mask = keys == k
        s = float(scores[mask].sum())
        if s > best[1]:
            best = (float(np.median(starts[mask])), s, int(mask.sum()))
    return best


def refine_offset(ref, clip, off, radius):
    """Sub-sample refine a full-rate offset by small-lag correlation over the
    overlap, then parabolic interpolation. `off` may be fractional/negative."""
    gi = int(round(off))
    a0, a1 = max(0, gi), min(len(ref), gi + len(clip))
    if a1 - a0 < len(ref) // 1000 + 1:
        return off
    r = ref[a0:a1]
    lags = np.arange(-radius, radius + 1)
    vals = []
    for lag in lags:
        c0, c1 = a0 - gi + lag, a1 - gi + lag
        if c0 < 0 or c1 > len(clip):
            vals.append(-np.inf)
            continue
        c = clip[c0:c1]
        vals.append(float(np.dot(r, c) / (np.linalg.norm(c) + EPS)))
    vals = np.array(vals)
    j = int(np.argmax(vals))
    d = lags[j]
    if 0 < j < len(vals) - 1 and np.isfinite(vals[j - 1]) and np.isfinite(vals[j + 1]):
        y0, y1, y2 = vals[j - 1], vals[j], vals[j + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > EPS:
            d = d + 0.5 * (y0 - y2) / den
    return float(gi + d)


# ----------------------------------------------------------------------------
# Robust combine (memory-bounded, per-sample across fragments)
# ----------------------------------------------------------------------------
def robust_combine(placed, total_len, ch, method, trim, block=1 << 19):
    out = np.zeros((total_len, ch))
    cov = np.zeros(total_len, dtype=np.int32)
    for s0 in range(0, total_len, block):
        s1 = min(s0 + block, total_len)
        stack = []
        for start, arr in placed:
            lo, hi = max(s0, start), min(s1, start + len(arr))
            if hi <= lo:
                continue
            buf = np.full((s1 - s0, ch), np.nan)
            buf[lo - s0:hi - s0] = arr[lo - start:hi - start]
            stack.append(buf)
            cov[lo:hi] += 1
        if not stack:
            continue
        out[s0:s1] = _reduce(np.stack(stack, 0), method, trim)
    return out, cov


def _reduce(st, method, trim):
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if method == "median":
            return np.nan_to_num(np.nanmedian(st, axis=0))
        if method == "mean":
            return np.nan_to_num(np.nanmean(st, axis=0))
        F = st.shape[0]
        srt = np.sort(st, axis=0)               # NaNs sort to the end
        valid = np.sum(~np.isnan(st), axis=0)   # [block, ch]
        out = np.zeros(st.shape[1:])
        for v in range(1, F + 1):
            mask = valid == v
            if not mask.any():
                continue
            k = int(np.floor(trim * v))
            lo, hi = (k, v - k) if v - k > k else (0, v)
            m = np.nanmean(srt[lo:hi], axis=0)
            out = np.where(mask, np.nan_to_num(m), out)
        return out


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def restore(paths, out_path, sr=None, ch=2, iters=1, ds=4, alpha=0.01,
            method="trimmed", trim=0.25, min_votes=2, reference=None):
    srs, chs = zip(*[probe(p) for p in paths])
    sr = sr or max(srs)
    ch = ch or max(chs)
    print(f"[i] {len(paths)} fragments -> sr={sr} ch={ch}, align ds={ds}")

    frags = [read_audio(p, sr, ch) for p in paths]
    monos = [f.mean(axis=1) for f in frags]
    lows = [decimate(m, ds) for m in monos]
    sr_low = sr // ds

    anchor = int(np.argmax([len(m) for m in monos]))
    print(f"[i] anchor = {paths[anchor]} ({len(monos[anchor])/sr:.1f}s)")

    # Offsets live in a global frame with the anchor's start at 0. A clip's
    # offset is LOCKED the first time it aligns confidently, so later passes
    # only place clips that didn't overlap the anchor -- without disturbing the
    # coherent core (re-aligning everything against the evolving estimate drifts
    # and degrades quality).
    est_mono = monos[anchor].copy()          # full-rate alignment reference
    ref_low = lows[anchor].copy()            # decimated reference
    ref_off = 0.0                            # global position of ref_mono[0]

    offsets = {anchor: 0.0}
    pending = set(range(len(frags))) - {anchor}
    est = frags[anchor].copy()
    cov = None
    for it in range(iters):
        n_low = next_fast_len(len(ref_low) + int(3.0 * sr_low) + 8)
        A_low = np.fft.rfft(ref_low, n_low)

        newly = []
        for i in sorted(pending):
            cs_low, score, votes = consensus_offset(
                A_low, len(ref_low), lows[i], n_low, sr_low, alpha)
            off = ref_off + cs_low * ds
            off = ref_off + refine_offset(est_mono, monos[i],
                                          off - ref_off, radius=2 * ds)
            accept = votes >= min_votes or (it == iters - 1)
            if accept:
                offsets[i] = off
                newly.append(i)
        pending -= set(newly)

        # rebuild estimate from all locked clips (offsets fixed)
        ref_i0 = int(round(ref_off))
        base = int(round(min(offsets.values())))
        placed = []
        for i, off in offsets.items():
            oi = off - base
            io = int(round(oi))
            arr = frags[i] if abs(oi - io) < 1e-4 else frac_shift(frags[i], oi - io)
            r0 = io + base - ref_i0
            lo, hi = max(0, -r0), min(len(arr), len(est_mono) - r0)
            if hi - lo > sr // 2:
                g = float(np.clip(
                    fit_gain(est_mono[r0 + lo:r0 + hi], arr[lo:hi].mean(axis=1)),
                    -4, 4))
            else:
                g = 1.0
            placed.append((io, arr * g))

        total = max(s + len(a) for s, a in placed)
        est, cov = robust_combine(placed, total, ch, method, trim)
        est_mono = est.mean(axis=1)
        ref_low = decimate(est_mono, ds)
        ref_off = float(base)
        depth = cov[cov > 0]
        print(f"[i] iter {it}: placed {len(offsets)}/{len(frags)} clips, "
              f"timeline {total/sr:.1f}s, covered {np.count_nonzero(cov)/sr:.1f}s "
              f"(overlap depth: median {int(np.median(depth))}, max {depth.max()}; "
              f"{np.count_nonzero(cov == 1)/sr:.1f}s from a single clip)")
        if not pending:
            break

    write_audio(out_path, est, sr)
    print(f"[✓] wrote {out_path}  ({total/sr:.1f}s, sr={sr}, ch={ch})")
    if reference:
        score_against(out_path, reference, sr, ch, alpha)
    return est, sr


def score_against(restored_path, reference_path, sr, ch, alpha, ds=4):
    """Robustly align the restoration to a known original (consensus + refine)
    and report waveform correlation over the overlap. NOTE: only the mono/mid
    component is recoverable if the fragments are mono, so we score on mid."""
    a = read_audio(reference_path, sr, ch).mean(axis=1)
    b = read_audio(restored_path, sr, ch).mean(axis=1)
    sr_low = sr // ds
    al = decimate(a, ds)
    n = next_fast_len(len(al) + int(3.0 * sr_low) + 8)
    A = np.fft.rfft(al, n)
    cs, _, _ = consensus_offset(A, len(al), decimate(b, ds), n, sr_low, alpha)
    off = refine_offset(a, b, cs * ds, radius=2 * ds)
    gi = int(round(off))
    a0, a1 = max(0, gi), min(len(a), gi + len(b))
    r, c = a[a0:a1], b[a0 - gi:a1 - gi]
    c = c * fit_gain(r, c)
    corr = float(np.corrcoef(r, c)[0, 1])
    snr = 10 * np.log10((np.sum(r ** 2) + EPS) / (np.sum((r - c) ** 2) + EPS))
    print(f"[score] vs {reference_path}: corr={corr:.4f}  SNR={snr:.2f} dB  "
          f"(overlap {(a1 - a0) / sr:.1f}s at +{off / sr:.3f}s)")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, help="glob, e.g. 'basic1/*.wav'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", help="optional original wav to score against")
    ap.add_argument("--sr", type=int, help="target sample rate (default max input)")
    ap.add_argument("--channels", type=int, default=2)
    ap.add_argument("--iters", type=int, default=1,
                    help="alignment passes; >1 tries to place fragments that "
                         "miss the anchor, but re-aligning to the noisy estimate "
                         "usually hurts -- leave at 1 unless coverage is poor")
    ap.add_argument("--ds", type=int, default=4, help="decimation for alignment")
    ap.add_argument("--alpha", type=float, default=0.01, help="whitening reg")
    ap.add_argument("--method", choices=["trimmed", "median", "mean"],
                    default="trimmed")
    ap.add_argument("--trim", type=float, default=0.25)
    ap.add_argument("--min-votes", type=int, default=2,
                    help="consensus votes needed to seed a clip on iter 0")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.clips))
    if not paths:
        sys.exit(f"no files matched {args.clips!r}")
    restore(paths, args.out, sr=args.sr, ch=args.channels, iters=args.iters,
            ds=args.ds, alpha=args.alpha, method=args.method, trim=args.trim,
            min_votes=args.min_votes, reference=args.reference)


if __name__ == "__main__":
    main()
