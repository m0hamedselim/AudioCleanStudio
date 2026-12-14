# AudioClean Studio

A Python desktop application for **single-channel speech enhancement**: it takes one noisy WAV recording and produces a cleaner one using classic Digital Signal Processing (DSP) techniques. All core signal-processing blocks (FFT, STFT/ISTFT, noise estimation, gain rules, metrics) are implemented from scratch with NumPy array maths only.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Features](#features)
3. [Technologies Used](#technologies-used)
4. [Project Structure](#project-structure)
5. [Algorithms](#algorithms)
6. [Installation (Windows, from source)](#installation-windows-from-source)
7. [Usage](#usage)
8. [Running the Tests](#running-the-tests)
9. [Building a Windows EXE (PyInstaller)](#building-a-windows-exe-pyinstaller)
10. [Limitations and Evaluation](#limitations-and-evaluation)
11. [Repository and Author](#repository-and-author)

---

## Project Overview

Recording speech in a noisy place (a running fan, traffic, background activity) mixes the voice with unwanted noise. AudioClean Studio estimates the background noise from the **same single recording** (no separate noise reference is used) and attenuates it in the time-frequency domain while trying to preserve the speech.

The processing chain is:

```
WAV -> STFT (Hamming) -> noise power estimate -> gain rule -> ISTFT -> enhanced WAV
```

The application wraps this pipeline in a Tkinter GUI that lets you load a recording, choose the algorithm and its parameters, compare the signal before and after, listen to both versions, and save the result.

## Features

All features below are implemented in the source code of this repository.

- Load a noisy **WAV** file (8/16/24/32-bit PCM; multi-channel files are down-mixed to mono).
- Optionally load a **clean reference** recording to obtain true SNR measurements.
- **Test mode:** load a clean WAV and add synthetic noise (white, fan, traffic, or changing noise) at a chosen input SNR.
- Two gain rules: **Spectral Subtraction** and **Wiener filtering** (decision-directed).
- Two noise estimators: **Static** (from the start of the recording) and **Minimum Statistics** (adaptive).
- Adjustable parameters: over-subtraction (Alpha), spectral floor (Beta), minimum-statistics bias (Bias), and static initial noise duration (Init Sec).
- Plots: **waveform** (before/after), **average spectrum** (noisy, estimated noise, enhanced), and **spectrograms** (before/after).
- **Playback** of the original and the enhanced audio, with a Stop button.
- **Save** the enhanced audio as a 16-bit mono WAV file.
- Metrics: processing time and speed relative to real time; SNR and segmental SNR (when a clean reference is available); a reference-free approximate SNR estimate and total power reduction.
- Processing runs in a background thread with a progress indicator, so the window stays responsive.
- The GUI text is in Arabic.

## Technologies Used

| Component | Technology |
|---|---|
| Language | Python 3 |
| GUI | Tkinter (part of the Python standard library) |
| Plots | Matplotlib (TkAgg backend) |
| Numerical arrays | NumPy |
| WAV input/output | Python standard-library `wave` module |
| Packaging (development only) | PyInstaller |

NumPy is used for array operations only. The FFT, inverse FFT, window, STFT, ISTFT, noise estimators, gain rules, and metrics are written in `dsp_core.py`. `numpy.fft` appears only in `test_core.py`, to verify the project's own FFT.

## Project Structure

```
AudioCleanStudio/
├── main.py                 # Tkinter GUI application (entry point)
├── dsp_core.py             # DSP core: FFT, STFT/ISTFT, noise estimation, gains, metrics, WAV I/O, test-signal generators
├── test_core.py            # Verification script and sample generator
├── requirements.txt        # Runtime dependencies (numpy, matplotlib)
├── requirements-dev.txt    # Development dependencies (runtime + pyinstaller)
├── samples/                # Sample WAV files
└── .gitignore
```

### `dsp_core.py` at a glance

| Block | Functions |
|---|---|
| FFT | `fft`, `ifft` (iterative radix-2, vectorised over frames) |
| Windowing / STFT | `hamming`, `choose_nfft`, `stft`, `istft`, `spectrogram_db` |
| Noise estimation | `noise_static`, `noise_minstats` |
| Gain rules | `gain_spectral_subtraction`, `gain_wiener_dd` |
| Pipeline | `enhance` |
| Metrics | `snr_db`, `seg_snr_db`, `blind_snr_estimate` |
| WAV I/O | `read_wav`, `write_wav` |
| Test signals | `make_noise`, `add_noise`, `synth_speech` |

## Algorithms

Let `y[n]` be the noisy signal, `Y[m,k]` its STFT, `P = |Y|^2` the noisy power spectrum, and `N[m,k]` the estimated noise power.

### 1. FFT and IFFT
An iterative radix-2 decimation-in-time Cooley-Tukey FFT. The input length must be a power of two. Bit-reversal indices are cached and the butterflies are vectorised across frames. The inverse uses conjugation: `x = conj(FFT(conj(X))) / N`.

### 2. STFT and ISTFT
- Frame length: about 32 ms, rounded to a power of two (`choose_nfft`). Hop size = frame length / 4 (75 % overlap).
- Analysis window: Hamming, `w[n] = 0.54 - 0.46 cos(2*pi*n / (N-1))`.
- Synthesis: inverse FFT of the conjugate-symmetric spectrum, re-windowing, and weighted overlap-add normalised by the sum of squared windows.

### 3. Noise estimation
- **Static:** averages the power spectrum of the first `init_sec` seconds (leading zero-padded frames are skipped). It assumes the beginning of the recording contains noise only and that the noise is stationary.
- **Minimum Statistics (adaptive):** a simplified minimum-statistics tracker. The power is smoothed in time (`Ps[t] = a*Ps[t-1] + (1-a)*P[t]`, `a = 0.85`), the minimum is tracked per frequency bin over a sliding window of about 1.5 s split into 6 sub-windows, and the result is multiplied by a bias factor to compensate for minimum-tracking underestimation. The estimate is then smoothed across 5 frequency bins. It needs no speech/silence decision and can follow slowly changing noise.

### 4. Gain rules
- **Spectral Subtraction (Berouti-style over-subtraction):**
  `G = max( sqrt( max(1 - alpha * N / P, 0) ), beta )`
  followed by smoothing across 3 frequency bins and 3 frames to reduce musical noise. `alpha` controls the removal strength and `beta` is the gain floor.
- **Wiener filter with decision-directed a-priori SNR (Ephraim-Malah):**
  `gamma = P / N`, `xi[t] = a*G[t-1]^2*gamma[t-1] + (1-a)*max(gamma[t]-1, 0)` with `a = 0.98`, `G = clip(xi / (1 + xi), beta, 1)`.
  `alpha` is not used by this rule.

The enhanced spectrum is `G * Y`, converted back to the time domain with the ISTFT.

### 5. Metrics
- **SNR (needs a clean reference):** `10 log10( sum(c^2) / sum((c - t)^2) )`.
- **Segmental SNR (needs a clean reference):** mean over 20 ms frames of the per-frame SNR, clipped to [-10, 35] dB, skipping digitally silent frames.
- **Blind SNR estimate (no reference):** `10 log10( sum(max(P - N, 0)) / sum(N) )`. It is an approximation that depends on the noise estimate and is not a true SNR.

## Installation (Windows, from source)

**Requirements:** Python 3 for Windows from [python.org](https://www.python.org/downloads/) (the official installer includes Tkinter) and Git (optional, you can also download the repository as a ZIP).

```powershell
git clone https://github.com/m0hamedselim/AudioCleanStudio.git
cd AudioCleanStudio

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt` contains:

```
numpy
matplotlib
```

For development and building the executable, install `requirements-dev.txt` instead (it includes `requirements.txt` and adds `pyinstaller`):

```powershell
pip install -r requirements-dev.txt
```

Run the application:

```powershell
python main.py
```

## Usage

1. **Load audio.** Click the first button in the audio-files panel and choose a noisy WAV file. The file name, sampling rate, and duration are shown.
2. **(Optional) Load a clean reference.** Choose the clean version of the same recording. It must have the same sampling rate and be time-aligned with the noisy file. This enables SNR and segmental SNR.
   - *Alternative (test mode):* choose a noise type (white, fan, traffic, or changing) and an input SNR, then load a clean WAV. The program adds the noise and keeps the clean file as the reference.
3. **Choose the method.** Select the noise-removal method (Spectral Subtraction or Wiener) and the noise-estimation method (MinStats or Static).
4. **Tune the parameters** with the sliders. Defaults: Alpha 2.0, Beta 0.1, Bias 1.6, Init Sec 0.3.
   - Alpha: only for Spectral Subtraction.
   - Bias: only for MinStats.
   - Init Sec: only for Static. The first part of the recording used for it should contain noise without speech.
5. **Run.** Click the enhance button. A progress bar is shown while processing runs in the background.
6. **Inspect.** Compare the waveform, average spectrum, and spectrograms before and after, and read the results panel.
7. **Listen.** Play the original or the enhanced audio; use Stop to interrupt. Playback uses `winsound` on Windows.
8. **Save.** Click the save button to write the enhanced audio as a 16-bit mono WAV file.

## Running the Tests

`test_core.py` is a verification and demonstration script (plain Python, no test framework required). Run it from the project root:

```powershell
python test_core.py
```

It does the following:
1. Compares the project's `fft` with `numpy.fft.fft` and prints the maximum error.
2. Checks STFT to ISTFT reconstruction and prints the maximum error.
3. Generates a synthetic speech-like signal, adds white, fan, traffic, and changing noise at 10 dB and 5 dB SNR, runs every combination of gain rule and noise estimator, and prints a table of output SNR, segmental SNR before/after, and processing time.

Notes:
- The script does not use assertions; you judge the results from the printed values.
- It **writes files into `samples/`** (`clean_demo.wav`, `noisy_white.wav`, `noisy_fan.wav`, `noisy_traffic.wav`, `noisy_changing.wav`, and `enhanced_fan.wav`), so run it from the project root and expect those files to be overwritten.
- The test signals are synthetic. The printed numbers describe that synthetic data and should not be taken as a general performance claim for real recordings.

## Building a Windows EXE (PyInstaller)

Install the development requirements first (`pip install -r requirements-dev.txt`), then build in **onedir** mode:

```powershell
pyinstaller --noconsole --onedir --name AudioCleanStudio main.py
```

The output is the folder `dist\AudioCleanStudio\`, containing `AudioCleanStudio.exe` together with its supporting files.

> **Important:** with `--onedir`, you must distribute the **entire `dist\AudioCleanStudio\` folder** (for example, as a ZIP file). The EXE alone will not run, because it depends on the files beside it in that folder.

Optional: to make the sample files available inside the build, add `--add-data "samples;samples"` to the command.

Test the build on a machine without Python installed before distributing it.

## Limitations and Evaluation

- **SNR needs a clean reference.** True SNR and segmental SNR are computed only when a clean reference is available (a loaded clean file, or test mode). The reference must have the same sampling rate and be time-aligned with the noisy recording; the code compares the signals sample by sample and does not align them.
- **The blind estimate is approximate.** The reference-free input-SNR figure is derived from the program's own noise estimate, so it can be wrong when that estimate is wrong. The reported total power reduction measures how much power was removed, not how much of it was noise.
- **Subjective quality matters.** SNR does not capture speech intelligibility or naturalness. Listen to the output as well; aggressive settings (high Alpha, low Beta) can distort speech or cause musical noise.
- **Static estimation** assumes the beginning of the recording contains only noise and that the noise is stationary.
- **Minimum Statistics** is a simplified implementation. It can lag behind abrupt noise changes and is tuned by a fixed bias factor.
- **Input format:** the standard-library `wave` module reads PCM WAV files only (no floating-point WAV, MP3, or other formats). Output is always 16-bit mono.
- **Offline processing:** the whole file is processed at once; there is no real-time or streaming mode.
- **Single channel:** multi-channel input is averaged to mono.
- No perceptual metrics (such as PESQ or STOI) are implemented.
- The repository does not report benchmark results on real recordings.

## Repository and Author

- **GitHub Repository:** https://github.com/m0hamedselim/AudioCleanStudio
- **Author:** Mohamed Selim
