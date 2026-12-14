"""
dsp_core.py - Single-channel speech enhancement, all core blocks written from scratch.

Core blocks (no numpy.fft / scipy.signal used inside the solution):
- fft / ifft            : iterative radix-2 Cooley-Tukey (vectorised over frames)
- hamming               : Hamming window
- stft / istft          : windowed-frame STFT, weighted overlap-add inverse
- noise estimation      : (a) static from initial frames, (b) minimum statistics (adaptive, tracks changing noise)
- gain rules            : spectral subtraction (Berouti over-subtraction + floor) and Wiener (decision-directed)
- metrics               : SNR, segmental SNR, blind SNR estimate
Only `wave` (std-lib) is used for WAV I/O, numpy only for array maths.

Team Discussion Structure (6 Members):
- TEAM MEMBER 1/6 — FFT AND IFFT
- TEAM MEMBER 2/6 — WINDOWING, STFT AND ISTFT
- TEAM MEMBER 3/6 — NOISE ESTIMATION
- TEAM MEMBER 4/6 — ENHANCEMENT ALGORITHMS
- TEAM MEMBER 5/6 — FULL PIPELINE AND EVALUATION
- TEAM MEMBER 6/6 — WAV HANDLING AND TEST SIGNALS
"""
import wave
import numpy as np

# =============================================================================
# TEAM MEMBER 1/6 — FFT AND IFFT
# =============================================================================
# Function: Bit Reversal, iterative radix-2 Cooley-Tukey FFT, and inverse FFT.
# Inputs / Outputs:
#   - _bitrev(N): integer N (power of 2) -> 1D index array of length N.
#   - fft(x): array-like with last axis N (power of 2) -> complex array of same shape.
#   - ifft(X): complex array with last axis N (power of 2) -> complex array of same shape.
# Execution Steps:
#   1. Validate N is a positive power of 2; compute bit-reversed indices once and cache.
#   2. Permute input along last axis using _bitrev(N).
#   3. Iterate butterfly stage size = 2, 4, ..., N; multiply odd half by twiddle factors [EQ-1]
#      and combine even/odd halves.
#   4. For IFFT [EQ-2], conjugate input, apply forward FFT, conjugate result, and divide by N.
# Viva / Committee Points:
#   - Why N must be a power of 2 in radix-2 decimation-in-time Cooley-Tukey.
#   - How conjugation + scaling by 1/N recovers exact inverse DFT.
#   - Why vectorising across leading frame dimensions avoids slow Python loops per frame.
# Links to Project:
#   - Used directly by stft(), istft(), and _lowpass_noise() for spectral analysis/synthesis.
# -----------------------------------------------------------------------------
_BR_CACHE = {}


def _bitrev(N):
    if N <= 0 or (N & (N - 1)):
        raise ValueError("FFT length must be a positive power of 2")
    if N not in _BR_CACHE:
        bits = int(np.log2(N))
        idx = np.arange(N)
        rev = np.zeros(N, dtype=int)
        for b in range(bits):
            rev |= ((idx >> b) & 1) << (bits - 1 - b)
        _BR_CACHE[N] = rev
    return _BR_CACHE[N]


def fft(x):
    """Radix-2 FFT along the last axis (length must be a power of two)."""
    x = np.asarray(x, dtype=complex)
    if x.ndim == 0:
        raise ValueError("Input must have at least 1 dimension for FFT")
    N = x.shape[-1]
    rev = _bitrev(N)
    lead = x.shape[:-1]
    X = x[..., rev]
    size = 2
    while size <= N:
        half = size // 2
        # [EQ-1] Radix-2 twiddle factor: W_size^k = exp(-j * 2 * pi * k / size), k = 0..half-1
        w = np.exp(-2j * np.pi * np.arange(half) / size)
        X = X.reshape(lead + (N // size, size))
        even = X[..., :half]
        odd = X[..., half:] * w
        X = np.concatenate([even + odd, even - odd], axis=-1)
        size *= 2
    return X.reshape(lead + (N,))


def ifft(X):
    X = np.asarray(X, dtype=complex)
    if X.ndim == 0:
        raise ValueError("Input must have at least 1 dimension for IFFT")
    N = X.shape[-1]
    _ = _bitrev(N)
    # [EQ-2] Inverse DFT via conjugation & forward FFT: x[n] = (1/N) * conj(FFT(conj(X[k])))
    return np.conj(fft(np.conj(X))) / N


# =============================================================================
# TEAM MEMBER 2/6 — WINDOWING, STFT AND ISTFT
# =============================================================================
# Function: Hamming window, frame index generation, STFT analysis, WOLA ISTFT synthesis,
#           and log-magnitude spectrogram helper.
# Inputs / Outputs:
#   - hamming(N): window length N -> 1D float window array of length N.
#   - stft(x, n_fft, hop): 1D signal x, n_fft, hop -> complex STFT matrix (frames, n_fft//2+1).
#   - istft(S, n_fft, hop, length): STFT matrix S, n_fft, hop, target length -> 1D real signal.
#   - spectrogram_db(x, fs, n_fft, floor_db): 1D signal, fs -> floored dB matrix (freq_bins, frames).
# Execution Steps:
#   1. Build Hamming window [EQ-3] and frame-index matrix via strided offsets.
#   2. In stft() [EQ-4], pad signal, slice overlapping frames, apply Hamming window, run fft(),
#      and keep non-negative frequencies (0 .. n_fft//2).
#   3. In istft() [EQ-5], restore conjugate symmetry, run ifft(), re-window, accumulate via
#      overlap-add, normalize by squared window sum w^2, and crop to original length.
# Viva / Committee Points:
#   - Why hop = n_fft // 4 (75% overlap) with Hamming window gives near-constant WOLA denominator.
#   - How conjugate symmetry reconstructs exact real time-domain frames from one-sided STFT.
#   - Exact sample alignment when zero-padding is applied at the start of x in stft().
# Links to Project:
#   - Converts time-domain WAV audio into time-frequency bins for noise/gain blocks and
#     reconstructs enhanced time-domain audio in enhance().
# -----------------------------------------------------------------------------
def hamming(N):
    if N <= 0:
        raise ValueError("Window length N must be positive")
    if N == 1:
        return np.ones(1, dtype=float)
    n = np.arange(N)
    # [EQ-3] Hamming window: w[n] = 0.54 - 0.46 * cos(2 * pi * n / (N - 1))
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))


def choose_nfft(fs):
    """FFT size giving ~32 ms frames, rounded to a power of two."""
    return int(2 ** np.round(np.log2(0.032 * fs)))


def _frame_index(n_samples, n_fft, hop):
    if n_samples < n_fft:
        raise ValueError("Signal length must be at least n_fft")
    n_frames = 1 + (n_samples - n_fft) // hop
    return np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]


def stft(x, n_fft, hop):
    """Returns complex array (frames, n_fft//2+1)."""
    x = np.asarray(x, dtype=float)
    pad = n_fft
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad + n_fft)])
    idx = _frame_index(len(xp), n_fft, hop)
    w = hamming(n_fft)
    frames = xp[idx] * w
    # [EQ-4] Short-Time Fourier Transform: X[m, k] = sum_{n=0}^{N-1} x[m*H + n] * w[n] * exp(-j*2*pi*k*n/N)
    return fft(frames)[:, : n_fft // 2 + 1]


def istft(S, n_fft, hop, length):
    S = np.asarray(S, dtype=complex)
    pad = n_fft
    full = np.concatenate([S, np.conj(S[:, -2:0:-1])], axis=1)  # conjugate symmetry
    w = hamming(n_fft)
    frames = ifft(full).real * w
    n_frames = S.shape[0]
    total = (n_frames - 1) * hop + n_fft
    idx = _frame_index(total, n_fft, hop)
    out = np.zeros(total)
    wsum = np.zeros(total)
    np.add.at(out, idx, frames)
    np.add.at(wsum, idx, np.tile(w ** 2, (n_frames, 1)))
    # [EQ-5] Weighted Overlap-Add (WOLA) ISTFT: x_hat[n] = sum_m x_m[n - m*H]*w[n - m*H] / sum_m w^2[n - m*H]
    out = out / np.maximum(wsum, 1e-8)
    return out[pad: pad + length]


def spectrogram_db(x, fs, n_fft=None, floor_db=80):
    n_fft = n_fft or choose_nfft(fs)
    S = stft(x, n_fft, n_fft // 4)
    d = 20 * np.log10(np.abs(S).T + 1e-9)
    return np.maximum(d, d.max() - floor_db)


# =============================================================================
# TEAM MEMBER 3/6 — NOISE ESTIMATION
# =============================================================================
# Function: Frequency smoothing helper, static initial-frame noise estimator, and
#           minimum-statistics noise tracker (with padding-aware initialization).
# Inputs / Outputs:
#   - noise_static(P, n_init): power matrix P (T, K), initial frame count -> (T, K) noise power.
#   - noise_minstats(P, fs, hop, ...): power matrix P (T, K), fs, hop -> (T, K) noise power.
# Execution Steps:
#   1. Compute how many leading STFT frames touch the leading zero-pad (pad = n_fft).
#   2. Smooth periodogram power over time via exponential smoothing [EQ-6] without letting
#      all-zero padded frames pull initial statistics toward zero.
#   3. Track sub-window minima across sliding windows of ~win_sec seconds (n_sub sub-windows)
#      and apply bias compensation so non-stationary and speech-from-frame-0 cases are tracked.
# Viva / Committee Points:
#   - Why speech starting at t = 0 breaks VAD/silence-first assumptions and why leading zero-pad
#     frames must not corrupt initial noise estimates.
#   - Trade-off between tracking rising noise quickly vs. keeping minimum estimate from sticking
#     too low or getting pulled up during speech bursts.
# Links to Project:
#   - Supplies noise power N (T, K) to spectral subtraction and Wiener gain rules in enhance().
# -----------------------------------------------------------------------------
def _smooth_freq(A, k=5):
    pad = k // 2
    Ap = np.pad(A, ((0, 0), (pad, pad)), mode="edge")
    return sum(Ap[:, i: i + A.shape[1]] for i in range(k)) / k


def _valid_start_frame(n_frames, n_fft, hop):
    """First frame index whose window starts at or after leading zero-padding (pad = n_fft)."""
    if n_frames <= 0 or hop <= 0:
        return 0
    first_clean_frame = int(np.ceil(n_fft / hop))
    return min(max(0, first_clean_frame), n_frames - 1)


def noise_static(P, n_init, n_fft=None, hop=None):
    """Average power of initial valid frames (skips leading zero-padded frames when n_fft/hop given)."""
    T = P.shape[0]
    if T == 0:
        return P.copy()
    start = _valid_start_frame(T, n_fft, hop) if (n_fft is not None and hop is not None) else 0
    avail = max(1, T - start)
    count = min(max(1, int(n_init)), avail)
    end = min(T, start + count)
    return np.tile(P[start:end].mean(axis=0), (T, 1))


def noise_minstats(P, fs, hop, a=0.85, win_sec=1.5, n_sub=6, bias=1.6, n_fft=None):
    """Minimum-statistics noise tracker (Martin-style, simplified).
    Avoids leading zero-padding artifacts when n_fft is provided, smooths |Y|^2 over time,
    tracks sub-window minima over ~win_sec (split in n_sub sub-windows), and compensates bias.
    """
    T, K = P.shape
    if T == 0:
        return P.copy()

    # Frames with index < start contain leading zero-padding (xp[:n_fft] == 0).
    start = _valid_start_frame(T, n_fft, hop) if n_fft is not None else 0

    Ps = np.empty_like(P)
    # Seed recursion from first non-padded frame (or frame 0 if signal is shorter than pad).
    Ps[start] = P[start]
    for t in range(start + 1, T):
        # [EQ-6] Exponential smoothing: P_s[t, k] = a * P_s[t-1, k] + (1 - a) * P[t, k]
        Ps[t] = a * Ps[t - 1] + (1 - a) * P[t]
    for t in range(start - 1, -1, -1):
        Ps[t] = Ps[t + 1]

    V = max(1, int(round(win_sec / n_sub * fs / hop)))
    n_sub_eff = max(1, int(n_sub))
    N = np.empty_like(P)
    mins, cur = [], Ps[start].copy()

    for t in range(start, T):
        rel_t = t - start
        if rel_t > 0 and rel_t % V == 0:
            mins = (mins + [cur])[-n_sub_eff:]
            cur = Ps[t].copy()
        else:
            cur = np.minimum(cur, Ps[t])
        m = cur.copy()
        for mm in mins:
            m = np.minimum(m, mm)
        N[t] = m * bias

    for t in range(start - 1, -1, -1):
        N[t] = N[start]

    return _smooth_freq(N, 5)


# =============================================================================
# TEAM MEMBER 4/6 — ENHANCEMENT ALGORITHMS
# =============================================================================
# Function: Spectral subtraction gain rule, decision-directed Wiener gain rule,
#           and time/frequency gain smoothing helpers.
# Inputs / Outputs:
#   - gain_spectral_subtraction(P, N, alpha=2.0, beta=0.1): noisy power P, noise power N -> gain G (T, K).
#   - gain_wiener_dd(P, N, beta=0.1, a=0.98): noisy power P, noise power N -> gain G (T, K).
# Execution Steps:
#   1. Spectral subtraction [EQ-7]: subtract alpha * N from P, clamp >= 0, take sqrt, apply
#      spectral floor beta, and smooth across frequency and time to suppress musical noise.
#   2. Decision-directed Wiener filter [EQ-8..EQ-10]: compute a-posteriori SNR gamma, update
#      a-priori SNR xi using previous frame's filtered SNR and current rectified excess SNR,
#      compute Wiener gain G = xi / (1 + xi) floored at beta, and update state.
# Viva / Committee Points:
#   - Effect of alpha (over-subtraction) and beta (floor) on musical noise vs. speech distortion.
#   - Why decision-directed Wiener (a ~ 0.98) reduces musical noise compared to raw ML SNR.
#   - Frame t = 0 initialization in gain_wiener_dd() so early speech isn't over-suppressed.
# Links to Project:
#   - Receives P and N from enhance() and returns gain mask G multiplied with STFT Y.
# -----------------------------------------------------------------------------
def _smooth_time(G):
    Gp = np.pad(G, ((1, 1), (0, 0)), mode="edge")
    return 0.25 * Gp[:-2] + 0.5 * Gp[1:-1] + 0.25 * Gp[2:]


def gain_spectral_subtraction(P, N, alpha=2.0, beta=0.1):
    """|X|^2 = |Y|^2 - alpha*N  ->  G = sqrt(1 - alpha*N/|Y|^2), floored at beta (limits musical noise)."""
    # [EQ-7] Spectral subtraction gain: G[t, k] = max(sqrt(max(1 - alpha * N[t, k] / P[t, k], 0)), beta)
    G = np.sqrt(np.maximum(1.0 - alpha * N / (P + 1e-12), 0.0))
    G = np.maximum(G, beta)
    return _smooth_time(_smooth_freq(G, 3))


def gain_wiener_dd(P, N, beta=0.1, a=0.98):
    """Wiener gain xi/(1+xi) with decision-directed a-priori SNR (Ephraim-Malah)."""
    T, K = P.shape
    G = np.empty_like(P)
    # [EQ-8] A-posteriori SNR: gamma[t, k] = P[t, k] / N[t, k]
    gamma = P / (N + 1e-12)
    # Seed initial state from first frame's excess SNR so t=0 has a non-trivial prior estimate.
    prev_xi = np.maximum(gamma[0] - 1.0, 0.0) if T > 0 else np.zeros(K)
    prev_post = np.zeros(K)
    for t in range(T):
        if t == 0:
            xi = prev_xi
        else:
            # [EQ-9] Decision-directed a-priori SNR: xi[t, k] = a * prev_post[k] + (1 - a) * max(gamma[t, k] - 1, 0)
            xi = a * prev_post + (1 - a) * np.maximum(gamma[t] - 1.0, 0.0)
        xi_safe = np.maximum(xi, 0.0)
        # [EQ-10] Wiener gain: G_raw[t, k] = xi[t, k] / (1 + xi[t, k]), clamped to [beta, 1.0]
        g_raw = xi_safe / (1.0 + xi_safe)
        G[t] = np.clip(g_raw, beta, 1.0)
        prev_post = (G[t] ** 2) * gamma[t]
    return G


# =============================================================================
# TEAM MEMBER 5/6 — FULL PIPELINE AND EVALUATION
# =============================================================================
# Function: End-to-end enhance() pipeline and evaluation metrics (SNR, Segmental SNR,
#           and reference-free Blind SNR Estimate).
# Inputs / Outputs:
#   - enhance(x, fs, ...): noisy signal x, sampling rate fs, options -> (y_enhanced, info_dict).
#   - snr_db(clean, test): reference clean signal, test signal -> scalar SNR in dB.
#   - seg_snr_db(clean, test, fs, frame_ms=20): clean, test, fs -> scalar segmental SNR in dB.
#   - blind_snr_estimate(P, N): noisy power P, estimated noise power N -> scalar blind SNR in dB.
# Execution Steps:
#   1. Run STFT on x and compute power spectrum P = |Y|^2.
#   2. Estimate noise N via static or minimum-statistics estimator (passing n_fft/hop context).
#   3. Compute gain matrix G via spectral_subtraction or wiener, reconstruct via ISTFT, and
#      return (y, info) preserving all keys ('P', 'N', 'G', 'n_fft', 'hop').
#   4. Evaluate objective quality using snr_db [EQ-11], seg_snr_db [EQ-12], or blind_snr_estimate.
# Viva / Committee Points:
#   - Difference between intrusive metrics (SNR, segSNR) requiring clean speech vs. blind SNR.
#   - Why segmental SNR over active frames correlates better with perceptual speech quality than global SNR.
# Links to Project:
#   - Main entry point called by the GUI/application layer and test suite.
# -----------------------------------------------------------------------------
def enhance(x, fs, method="spectral_subtraction", noise_est="minstats",
            alpha=2.0, beta=0.1, init_sec=0.3, bias=1.6, n_fft=None):
    n_fft = n_fft or choose_nfft(fs)
    hop = n_fft // 4
    Y = stft(x, n_fft, hop)
    P = np.abs(Y) ** 2
    if noise_est == "static":
        N = noise_static(P, max(2, int(init_sec * fs / hop)), n_fft=n_fft, hop=hop)
    else:
        N = noise_minstats(P, fs, hop, bias=bias, n_fft=n_fft)
    if method == "wiener":
        G = gain_wiener_dd(P, N, beta)
    else:
        G = gain_spectral_subtraction(P, N, alpha, beta)
    y = istft(Y * G, n_fft, hop, len(x))
    info = dict(P=P, N=N, G=G, n_fft=n_fft, hop=hop)
    return y, info


def snr_db(clean, test):
    n = min(len(clean), len(test))
    c, t = clean[:n], test[:n]
    # [EQ-11] Global SNR (dB): 10 * log10(sum(c^2) / sum((c - t)^2))
    return 10 * np.log10(np.sum(c ** 2) / (np.sum((c - t) ** 2) + 1e-12) + 1e-12)


def seg_snr_db(clean, test, fs, frame_ms=20):
    L = int(fs * frame_ms / 1000)
    n = min(len(clean), len(test)) // L * L
    c = clean[:n].reshape(-1, L)
    e = (clean[:n] - test[:n]).reshape(-1, L)
    pc, pe = (c ** 2).sum(1), (e ** 2).sum(1)
    keep = pc > 1e-8 * pc.max()  # skip digital silence
    if not np.any(keep):
        return 0.0
    # [EQ-12] Segmental SNR (dB): mean of clipped 10 * log10(P_c[m] / P_e[m]) over active frames
    s = 10 * np.log10(pc[keep] / (pe[keep] + 1e-12) + 1e-12)
    return float(np.clip(s, -10, 35).mean())


def blind_snr_estimate(P, N):
    """SNR estimate with NO reference: (noisy power - noise power) / noise power."""
    sp = np.maximum(P - N, 0).sum()
    return 10 * np.log10(sp / (N.sum() + 1e-12) + 1e-12)


# =============================================================================
# TEAM MEMBER 6/6 — WAV HANDLING AND TEST SIGNALS
# =============================================================================
# Function: PCM WAV reader/writer (8/16/24/32-bit, mono/stereo downmix, peak limiting)
#           and synthetic noise/speech generators for testing.
# Inputs / Outputs:
#   - read_wav(path): file path -> (float_mono_signal, sample_rate_fs).
#   - write_wav(path, x, fs): file path, float signal x, fs -> writes 16-bit mono WAV.
#   - make_noise(kind, n, fs, rng): noise kind ('white', 'fan', 'traffic', 'changing') -> 1D array.
#   - add_noise(clean, kind, snr, fs, seed=0): clean signal, kind, target SNR (dB) -> (noisy, noise).
#   - synth_speech(dur=8.0, fs=16000, seed=1): duration, fs, seed -> synthetic speech test array.
# Execution Steps:
#   1. Decode 8/16/24/32-bit PCM samples into normalized [-1, 1) float and average channels if stereo.
#   2. Peak-normalize signal above 0.99 to prevent clipping when writing 16-bit little-endian WAV.
#   3. Generate stationary ('white', 'fan') and non-stationary ('traffic', 'changing') noise and
#      scale noise power to achieve the target SNR [EQ-13].
# Viva / Committee Points:
#   - Sign-extension for 24-bit 3-byte samples and clipping prevention on write_wav().
#   - Difference between stationary (fan/white) and non-stationary/modulated (traffic/changing) noise.
# Links to Project:
#   - Provides WAV file I/O for real audio files and reproducible test signals for benchmarking.
# -----------------------------------------------------------------------------
def read_wav(path):
    with wave.open(path, "rb") as w:
        ch, sw, fs, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(float) - 128) / 128
    elif sw == 2:
        x = np.frombuffer(raw, "<i2").astype(float) / 32768
    elif sw == 3:
        a = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        x = v / 8388608.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(float) / 2147483648
    else:
        raise ValueError("Unsupported WAV format")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, fs


def write_wav(path, x, fs):
    x = np.asarray(x, float)
    peak = np.max(np.abs(x)) if len(x) else 1
    if peak > 0.99:
        x = x * (0.99 / peak)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def _lowpass_noise(n, fc, fs, rng):
    N2 = 1 << int(np.ceil(np.log2(n)))
    X = fft(rng.standard_normal(N2))
    k = np.arange(N2)
    f = np.minimum(k, N2 - k) * fs / N2
    x = ifft(X / (1 + (f / fc) ** 2)).real[:n]
    return x / (x.std() + 1e-12)


def make_noise(kind, n, fs, rng):
    t = np.arange(n) / fs
    if kind == "white":
        return rng.standard_normal(n)
    fan = sum((1.0 / h) * np.sin(2 * np.pi * 120 * h * t + rng.uniform(0, 6.28)) for h in range(1, 9))
    fan = fan / fan.std() * 0.7 + 0.7 * _lowpass_noise(n, 300, fs, rng)
    traffic = _lowpass_noise(n, 500, fs, rng) * np.maximum(1 + 0.5 * _lowpass_noise(n, 1.0, fs, rng), 0.2)
    if kind == "fan":
        return fan
    if kind == "traffic":
        return traffic
    if kind == "changing":  # fan -> traffic crossfade with rising level
        w = np.clip((t / t[-1] - 0.35) / 0.3, 0, 1)
        return ((1 - w) * fan + w * traffic) * np.linspace(0.5, 1.6, n)
    raise ValueError(kind)


def add_noise(clean, kind, snr, fs, seed=0):
    rng = np.random.default_rng(seed)
    nz = make_noise(kind, len(clean), fs, rng)
    # [EQ-13] Noise scaling for target SNR (dB): scale = sqrt(mean(clean^2) / (mean(nz^2) * 10^(SNR/10)))
    nz *= np.sqrt(np.mean(clean ** 2) / (np.mean(nz ** 2) * 10 ** (snr / 10)))
    return clean + nz, nz


def synth_speech(dur=8.0, fs=16000, seed=1):
    """Speech-like test signal (harmonic syllables with formant envelope + pauses). For testing only."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(dur * fs))
    t0 = 0.3
    while t0 < dur - 0.4:
        d = rng.uniform(0.15, 0.4)
        n = int(d * fs)
        tt = np.arange(n) / fs
        f0 = rng.uniform(100, 180) * (1 + 0.05 * np.sin(2 * np.pi * 5 * tt))
        ph = 2 * np.pi * np.cumsum(f0) / fs
        forms = rng.uniform(400, 900), rng.uniform(1200, 2000), rng.uniform(2300, 3000)
        s = np.zeros(n)
        for h in range(1, 30):
            fh = h * f0.mean()
            if fh > 3800:
                break
            amp = sum(np.exp(-0.5 * ((fh - f) / 200) ** 2) for f in forms)
            s += amp * np.sin(h * ph)
        s *= np.hanning(n)
        i = int(t0 * fs)
        x[i: i + n] += s[: len(x) - i]
        t0 += d + rng.uniform(0.05, 0.35)
    return 0.3 * x / np.max(np.abs(x))