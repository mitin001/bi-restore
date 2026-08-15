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
import os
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


SPEC_WIN, SPEC_HOP = 1024, 256


def spec_features(x, sr, nbands=48):
    """Per-frame, EQ-normalized log-band spectral features. Removing each frame's
    mean band level makes the features invariant to the per-broadcast EQ/level
    that cripples waveform correlation, exposing the shared music."""
    if len(x) < SPEC_WIN:
        return np.zeros((0, nbands))
    Bmat = band_matrix(SPEC_WIN, sr, nbands)
    v = np.lib.stride_tricks.sliding_window_view(x, SPEC_WIN)[::SPEC_HOP]
    mag = np.abs(np.fft.rfft(v * np.hanning(SPEC_WIN), axis=1))
    L = np.log1p(mag @ Bmat.T)
    L -= L.mean(axis=1, keepdims=True)
    L /= np.linalg.norm(L, axis=1, keepdims=True) + EPS
    return L


def spec_align(Fr, clip, sr, cur_off):
    """EQ-robust gross offset of clip within a reference (given the reference's
    features Fr). Cross-correlates band features via FFT and returns
    (candidate_off, candidate_fit, current_fit) in full-rate-ish low samples,
    where fit is the mean per-frame cosine similarity over the overlap."""
    Fc = spec_features(clip, sr)
    Tr, Tc = len(Fr), len(Fc)
    if Tr == 0 or Tc == 0:
        return None, -1.0, -1.0
    L = 1
    while L < Tr + Tc:
        L <<= 1
    corr = np.zeros(Tr + Tc - 1)
    Fcr = Fc[::-1]
    for b in range(Fr.shape[1]):
        corr += np.fft.irfft(np.fft.rfft(Fr[:, b], L) *
                             np.fft.rfft(Fcr[:, b], L), L)[:Tr + Tc - 1]
    startframe = int(np.argmax(corr)) - (Tc - 1)

    def fit(off_low):
        sf = int(round(off_low / SPEC_HOP))
        a0, a1 = max(0, sf), min(Tr, sf + Tc)
        if a1 - a0 < 3:
            return -1.0
        return float(np.mean(np.sum(Fr[a0:a1] * Fc[a0 - sf:a1 - sf], axis=1)))

    cand = startframe * SPEC_HOP
    return cand, fit(cand), fit(cur_off)


def overlap_corr(ref, off, clip):
    """Normalized correlation of clip against ref over their overlap at offset
    `off` (clip-start relative to ref-start). Used to compare rival offsets: the
    true offset scores highest even though EQ/phase differences keep it modest."""
    gi = int(round(off))
    a0, a1 = max(0, gi), min(len(ref), gi + len(clip))
    if a1 - a0 < len(ref) // 1000 + 1:
        return -1.0
    r = ref[a0:a1]
    c = clip[a0 - gi:a1 - gi]
    rn, cn = np.linalg.norm(r), np.linalg.norm(c)
    if rn < EPS or cn < EPS:
        return -1.0
    return float(np.dot(r, c) / (rn * cn))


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
# Alignment: put every fragment on one timeline (anchor start = 0)
# ----------------------------------------------------------------------------
def align_fragments(monos, lows, sr, ds, alpha, iters, min_votes):
    sr_low = sr // ds
    anchor = int(np.argmax([len(m) for m in monos]))
    offsets = {anchor: 0.0}

    # --- Pass 1: star-align every fragment to the anchor -------------------
    ref_low = lows[anchor]
    n_low = next_fast_len(len(ref_low) + int(3.0 * sr_low) + 8)
    A_low = np.fft.rfft(ref_low, n_low)
    for i in range(len(monos)):
        if i == anchor:
            continue
        cs_low, _, _ = consensus_offset(A_low, len(ref_low), lows[i],
                                        n_low, sr_low, alpha)
        offsets[i] = refine_offset(monos[anchor], monos[i],
                                   cs_low * ds, radius=2 * ds)

    # --- Passes 2..: re-align against a LEAVE-ONE-OUT consensus -------------
    # The anchor is only ~2/3 of the track, so a clip overlapping it partially
    # can lock onto a repeated section of the music (a confident but wrong
    # offset). Re-correlating against the full consensus disambiguates the
    # repeat -- but only if the clip is EXCLUDED from that consensus: otherwise
    # a misplaced clip correlates with its own contribution and its wrong offset
    # is self-reinforcing. So for each clip we rebuild the consensus without it
    # (cheaply, at the decimated rate) and move it only if a different offset
    # fits the others strictly better. This corrects gross misplacements without
    # disturbing good ones.
    for _ in range(max(1, iters)):
        base = int(round(min(offsets.values())))
        changed = 0
        for i in range(len(monos)):
            if i == anchor:                       # anchor fixes the timeline
                continue
            loo = [(int(round((offsets[j] - base) / ds)), lows[j][:, None])
                   for j in offsets if j != i]
            tl = max(s + len(a) for s, a in loo)
            estL = robust_combine(loo, tl, 1, "trimmed", 0.25)[0][:, 0]
            Fr = spec_features(estL, sr_low)
            cur_low = (offsets[i] - base) / ds
            cand, cand_fit, cur_fit = spec_align(Fr, lows[i], sr_low, cur_low)
            # relocate only for a genuine move that fits the others clearly better
            if cand is not None and cand_fit > cur_fit + 0.02 \
                    and abs(cand - cur_low) > 0.3 * sr_low:
                offsets[i] = base + cand * ds
                changed += 1
        if not changed:
            break

    # --- Final full-rate sub-sample refine against the full consensus ------
    base = int(round(min(offsets.values())))
    placed = [(int(round(offsets[i] - base)), monos[i][:, None]) for i in offsets]
    total = max(s + len(a) for s, a in placed)
    est_mono = robust_combine(placed, total, 1, "trimmed", 0.25)[0][:, 0]
    for i in offsets:
        if i == anchor:
            continue
        offsets[i] = base + refine_offset(est_mono, monos[i],
                                          offsets[i] - base, radius=2 * ds)
    return offsets, anchor


def place_fragments(frags, offsets):
    """Put fragments on a common timeline with sub-sample shifts. Returns list of
    (start, stereo, mono) plus total length."""
    base = int(round(min(offsets.values())))
    placed = []
    for i, off in offsets.items():
        oi = off - base
        io = int(round(oi))
        st = frags[i] if abs(oi - io) < 1e-4 else frac_shift(frags[i], oi - io)
        placed.append([io, st, st.mean(axis=1), i])
    total = max(s + len(st) for s, st, _, _ in placed)
    return placed, total


def match_gains(placed, ref):
    """Scale each fragment (polarity + level) to a common loudness given by the
    reference, over its overlap. Modifies placed in-place."""
    for p in placed:
        s, st, mo, _ = p
        seg = ref[s:s + len(mo)]
        n = min(len(seg), len(mo))
        if n > len(ref) // 1000 + 1:
            g = float(np.clip(fit_gain(seg[:n], mo[:n]), -4, 4))
        else:
            g = 1.0
        p[1], p[2] = st * g, mo * g


def loudness_env(x, sr, win_s=0.4):
    """Slow RMS envelope (moving average of power). The window is long enough to
    track level/compression differences between broadcasts without following
    individual transients, so correcting to it fixes loudness drift, not punch."""
    w = max(1, int(win_s * sr))
    p = np.abs(x) ** 2
    c = np.concatenate([[0.0], np.cumsum(p)])
    ma = (c[w:] - c[:-w]) / w
    env = np.sqrt(np.maximum(ma, 0.0))
    if len(env) < len(x):                       # pad to length, edges held
        head = (len(x) - len(env)) // 2
        env = np.concatenate([np.full(head, env[0] if len(env) else 0.0), env,
                              np.full(len(x) - len(env) - head,
                                      env[-1] if len(env) else 0.0)])
    return env + EPS


def match_loudness(placed, total, sr, clip_db=6.0):
    """Give every fragment the same time-varying loudness as the cross-fragment
    consensus envelope. Since all fragments then track one shared loudness curve,
    each mosaic segment automatically starts and ends at the same loudness as its
    neighbors -- no jump at the seams -- while the music's real dynamics (the
    consensus) are preserved. Gain is slow and clipped to +-clip_db."""
    envs = [loudness_env(mo, sr) for _, _, mo, _ in placed]
    R_env = robust_combine([(s, e[:, None]) for (s, _, _, _), e
                            in zip(placed, envs)], total, 1, "median", 0.0)[0][:, 0]
    lo, hi = 10 ** (-clip_db / 20), 10 ** (clip_db / 20)
    for p, env in zip(placed, envs):
        s = p[0]
        g = np.clip((R_env[s:s + len(env)] + EPS) / env, lo, hi)
        p[1], p[2] = p[1] * g[:, None], p[2] * g


# ----------------------------------------------------------------------------
# Mosaic: pick the cleanest fragment per section and feather across seams
# ----------------------------------------------------------------------------
def onset_times(x, sr, win=1024, hop=512):
    """Onset sample positions via spectral flux -- used as seam-hiding cut points."""
    w = np.hanning(win)
    frames = [np.abs(np.fft.rfft(x[i:i + win] * w))
              for i in range(0, len(x) - win, hop)]
    if len(frames) < 3:
        return np.array([], dtype=int)
    M = np.array(frames)
    flux = np.maximum(0.0, M[1:] - M[:-1]).sum(axis=1)
    flux /= flux.max() + EPS
    thr = flux.mean() + 0.5 * flux.std()
    gap = int(0.10 * sr / hop)
    peaks, last = [], -gap
    for t in range(1, len(flux) - 1):
        if flux[t] > thr and flux[t] >= flux[t - 1] and flux[t] > flux[t + 1] \
           and t - last >= gap:
            peaks.append(t)
            last = t
    return (np.array(peaks) + 1) * hop


def band_matrix(win, sr, nbands):
    """Row-normalized matrix mapping rfft bins to log-spaced bands (averaging)."""
    freqs = np.fft.rfftfreq(win, 1 / sr)
    edges = np.logspace(np.log10(40), np.log10(sr / 2), nbands + 1)
    B = np.zeros((nbands, len(freqs)))
    for b in range(nbands):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if sel.any():
            B[b, sel] = 1.0 / sel.sum()
    return B


def stft_bands(x, start, total, H, win, Bmat):
    """Log-band magnitude spectrogram of x placed at global sample `start`, on the
    GLOBAL frame grid (so frames line up across fragments). Returns (f0, L)."""
    f0 = -(-max(start, 0) // H)                    # first global frame fully inside
    off = f0 * H - start
    if off < 0 or len(x) - off < win:
        return 0, np.zeros((0, Bmat.shape[0]))
    view = np.lib.stride_tricks.sliding_window_view(x, win)[off::H]
    nfr = min(len(view), (total - f0 * H) // H)
    if nfr <= 0:
        return 0, np.zeros((0, Bmat.shape[0]))
    frames = view[:nfr] * np.hanning(win)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    return f0, np.log1p(mag @ Bmat.T)


def read_regions(txt_path):
    """Parse a sidecar '.txt' of user-approved (HQ) regions: whitespace-separated
    'start_sec  end_sec  [comment]' per line. Missing file -> no HQ regions."""
    if not os.path.exists(txt_path):
        return []
    regs = []
    with open(txt_path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    a, b = float(parts[0]), float(parts[1])
                except ValueError:
                    continue
                if b > a:
                    regs.append((a, b))
    return regs


def hq_mask(placed, paths, sr, H, T, cost):
    """Boolean [F, T]: frame t of fragment f falls inside a user-approved (HQ)
    region for that fragment. Regions are given in fragment-local seconds; map
    them onto the global frame grid via the fragment's placement start."""
    mask = np.zeros((T,), dtype=bool)[None].repeat(len(placed), 0)
    for f, (s, _, _, i) in enumerate(placed):
        for a, b in read_regions(paths[i][:-4] + ".txt"):
            t0 = max(int(np.ceil((s + a * sr) / H)), 0)
            t1 = min(int((s + b * sr) // H), T)
            if t1 > t0:
                mask[f, t0:t1] = True
    mask &= np.isfinite(cost)          # can't use a frame the fragment can't cover
    return mask


def spectral_cost(placed, total, sr, H=1024, win=2048, nbands=64):
    """EQ-invariant per-fragment/per-frame contamination cost. Compares each
    fragment's band spectrum to the time-varying consensus across fragments after
    removing its own stationary EQ offset, so only idiosyncratic bursts (sfx,
    voice residue) are penalized -- not EQ differences or shared music."""
    Bmat = band_matrix(win, sr, nbands)
    T = (total + H - 1) // H
    F = len(placed)
    L = np.full((F, T, nbands), np.nan)
    for i, (s, _, mo, _) in enumerate(placed):
        f0, li = stft_bands(mo, s, total, H, win, Bmat)
        if len(li):
            L[i, f0:f0 + len(li)] = li
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        M = np.nanmedian(L, axis=0)                 # consensus spectrum [T, B]
        diff = L - M[None]
        offset = np.nanmedian(diff, axis=1)         # per-fragment EQ bias [F, B]
        excess = np.maximum(0.0, diff - offset[:, None, :])
        cost = np.nansum(excess, axis=2)            # [F, T]
    covered = ~np.isnan(L[:, :, 0])
    cost[~covered] = np.inf
    return cost, H


def viterbi_path(cost, penalty):
    """Cheapest fragment per frame with a fixed penalty per switch (few, clean
    switches instead of flip-flopping)."""
    F, T = cost.shape
    dp = cost[:, 0].copy()
    back = np.zeros((F, T), dtype=np.int32)
    idx = np.arange(F)
    for t in range(1, T):
        j = int(np.argmin(dp))
        switch = dp[j] + penalty
        stay = dp
        use_sw = switch < stay
        back[:, t] = np.where(use_sw, j, idx)
        dp = cost[:, t] + np.where(use_sw, switch, stay)
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmin(dp))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def assemble_mosaic(placed, path, total, ch, sr, H, onsets, fade):
    out = np.zeros((total, ch))
    # runs of constant fragment -> segments; boundaries snapped to onsets
    bounds = [0]
    for t in range(1, len(path)):
        if path[t] != path[t - 1]:
            bounds.append(t)
    bounds.append(len(path))
    segs = []
    for k in range(len(bounds) - 1):
        f = int(path[bounds[k]])
        s = bounds[k] * H
        e = min(bounds[k + 1] * H, total)
        segs.append([s, e, f])
    # snap interior boundaries to the nearest onset within +-100ms
    for k in range(1, len(segs)):
        b = segs[k][0]
        if len(onsets):
            j = int(np.argmin(np.abs(onsets - b)))
            if abs(onsets[j] - b) < 0.10 * sr:
                b = int(onsets[j])
        segs[k - 1][1] = b
        segs[k][0] = b
    # lay down each chosen fragment, then feather across each seam
    for s, e, f in segs:
        st_s, st = placed[f][0], placed[f][1]
        a0, a1 = max(s, st_s), min(e, st_s + len(st))
        if a1 > a0:
            out[a0:a1] = st[a0 - st_s:a1 - st_s]
    hl = int(fade * sr / 2)
    for k in range(1, len(segs)):
        b = segs[k][0]
        p, c = segs[k - 1][2], segs[k][2]
        if p == c:
            continue
        ps, pst = placed[p][0], placed[p][1]
        cs, cst = placed[c][0], placed[c][1]
        w0 = max(b - hl, ps, cs)
        w1 = min(b + hl, ps + len(pst), cs + len(cst))
        if w1 - w0 < 8:
            continue
        pa = pst[w0 - ps:w1 - ps]
        ca = cst[w0 - cs:w1 - cs]
        # local loudness match across the seam
        rp = np.sqrt(np.mean(pa ** 2)) + EPS
        rc = np.sqrt(np.mean(ca ** 2)) + EPS
        ca = ca * (rp / rc)
        t = np.linspace(0, 1, w1 - w0)[:, None]
        out[w0:w1] = np.cos(t * np.pi / 2) * pa + np.sin(t * np.pi / 2) * ca
    return out, segs


def write_mosaic_txt(txt_path, segs, placed, paths, sr, hq, H):
    """Sidecar describing the mosaic: one row per output segment as
    'out_start  out_end  <wav>[local_a-local_b s] POOL', where POOL is HQ if the
    segment came from a user-approved region, else LQ."""
    rows = []
    for s, e, f in segs:
        st_start, idx = placed[f][0], placed[f][3]
        name = os.path.basename(paths[idx])
        la, lb = (s - st_start) / sr, (e - st_start) / sr
        t0, t1 = max(0, s // H), min(hq.shape[1], -(-e // H))
        pool = "HQ" if t1 > t0 and hq[f, t0:t1].mean() >= 0.5 else "LQ"
        rows.append(f"{s / sr:.6f}\t{e / sr:.6f}\t"
                    f"{name}[{la:.3f}-{lb:.3f}s] {pool}")
    with open(txt_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    return rows


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def restore(paths, out_path, sr=None, ch=2, iters=2, ds=4, alpha=0.01,
            method="select", trim=0.25, min_votes=2, switch_penalty=1000.0,
            fade=0.04, reference=None):
    srs, chs = zip(*[probe(p) for p in paths])
    sr = sr or max(srs)
    ch = ch or max(chs)
    print(f"[i] {len(paths)} fragments -> sr={sr} ch={ch}, align ds={ds}, "
          f"method={method}")

    frags = [read_audio(p, sr, ch) for p in paths]
    monos = [f.mean(axis=1) for f in frags]
    lows = [decimate(m, ds) for m in monos]

    offsets, anchor = align_fragments(monos, lows, sr, ds, alpha, iters, min_votes)
    print(f"[i] anchor = {paths[anchor]} ({len(monos[anchor])/sr:.1f}s), "
          f"placed {len(offsets)}/{len(frags)} fragments")

    placed, total = place_fragments(frags, offsets)
    # consensus reference (for gain matching, costs, onsets); noisy but only used
    # to RANK fragments and find beats, never output directly
    ref0, cov = robust_combine([(s, mo[:, None]) for s, _, mo, _ in placed],
                               total, 1, "trimmed", trim)
    ref0 = ref0[:, 0]
    match_gains(placed, ref0)
    match_loudness(placed, total, sr)
    depth = cov[cov > 0]
    print(f"[i] timeline {total/sr:.1f}s, covered {np.count_nonzero(cov)/sr:.1f}s "
          f"(overlap depth: median {int(np.median(depth))}, max {int(depth.max())}; "
          f"{np.count_nonzero(cov == 1)/sr:.1f}s single-clip)")

    if method == "select":
        ref, _ = robust_combine([(s, mo[:, None]) for s, _, mo, _ in placed],
                                total, 1, "trimmed", trim)
        ref = ref[:, 0]
        cost, H = spectral_cost(placed, total, sr)
        # HQ-first: where a user-approved region covers a frame, forbid every
        # fragment that isn't approved there, so vetted audio always wins and we
        # only fall back to the LQ pool where no HQ fragment reaches.
        hq = hq_mask(placed, paths, sr, H, cost.shape[1], cost)
        any_hq = hq.any(axis=0)
        cost = np.where((~hq) & any_hq[None, :], np.inf, cost)
        finite = cost[np.isfinite(cost)]
        pen = switch_penalty * float(np.median(finite)) if finite.size else 1.0
        path = viterbi_path(cost, pen)
        onsets = onset_times(ref, sr)
        nsw = int(np.sum(path[1:] != path[:-1]))
        print(f"[i] mosaic: {nsw} seams across {len(set(path.tolist()))} fragments, "
              f"{len(onsets)} onsets, fade {int(fade*1000)}ms; "
              f"HQ-covered {np.count_nonzero(any_hq)*H/sr:.1f}s of {total/sr:.1f}s")
        est, segs = assemble_mosaic(placed, path, total, ch, sr, H, onsets, fade)
        txt_path = os.path.splitext(out_path)[0] + ".txt"
        rows = write_mosaic_txt(txt_path, segs, placed, paths, sr, hq, H)
        nhq = sum(1 for r in rows if r.endswith("HQ"))
        print(f"[✓] wrote {txt_path}  ({len(rows)} segments, {nhq} HQ / "
              f"{len(rows) - nhq} LQ)")
    else:
        est, _ = robust_combine([(s, st) for s, st, _, _ in placed],
                                total, ch, method, trim)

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

    def logspec(x, win=2048, hop=1024):
        w = np.hanning(win)
        fr = np.array([np.abs(np.fft.rfft(x[i:i + win] * w))
                       for i in range(0, len(x) - win, hop)])
        return np.log1p(fr)
    S1, S2 = logspec(r), logspec(c)
    m = min(len(S1), len(S2))
    spec = float(np.corrcoef(S1[:m].ravel(), S2[:m].ravel())[0, 1])
    print(f"[score] vs {reference_path}: spec-corr={spec:.3f} (EQ-robust, "
          f"perceptual)  wav-corr={corr:.3f}  SNR={snr:.2f} dB  "
          f"(overlap {(a1 - a0) / sr:.1f}s)")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, help="glob, e.g. 'basic1/*.wav'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", help="optional original wav to score against")
    ap.add_argument("--sr", type=int, help="target sample rate (default max input)")
    ap.add_argument("--channels", type=int, default=2)
    ap.add_argument("--iters", type=int, default=2,
                    help="leave-one-out re-alignment passes: after the star "
                         "align, each clip is re-checked against a consensus that "
                         "excludes it (EQ-robust spectral match) to correct clips "
                         "misplaced on repeats. Passes stop early once stable")
    ap.add_argument("--ds", type=int, default=4, help="decimation for alignment")
    ap.add_argument("--alpha", type=float, default=0.01, help="whitening reg")
    ap.add_argument("--method", choices=["select", "trimmed", "median", "mean"],
                    default="select",
                    help="select = best-fragment mosaic (cleanest per section, "
                         "feathered at beats); others average across fragments")
    ap.add_argument("--trim", type=float, default=0.25)
    ap.add_argument("--min-votes", type=int, default=2,
                    help="consensus votes needed to seed a clip on iter 0")
    ap.add_argument("--switch-penalty", type=float, default=1000.0,
                    help="mosaic: switch cost in units of median frame cost; "
                         "higher -> fewer, cleaner seams (a switch must save more "
                         "contamination than it costs). Each seam risks a small "
                         "tonal/phase jump, so few long clean fragments win")
    ap.add_argument("--fade", type=float, default=0.04,
                    help="mosaic: crossfade length in seconds")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.clips))
    if not paths:
        sys.exit(f"no files matched {args.clips!r}")
    restore(paths, args.out, sr=args.sr, ch=args.channels, iters=args.iters,
            ds=args.ds, alpha=args.alpha, method=args.method, trim=args.trim,
            min_votes=args.min_votes, switch_penalty=args.switch_penalty,
            fade=args.fade, reference=args.reference)


if __name__ == "__main__":
    main()
