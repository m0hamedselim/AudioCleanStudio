"""Verification + sample generation. numpy.fft is used ONLY here to verify our own FFT."""
import time, numpy as np
import dsp_core as D

# 1) verify from-scratch blocks against numpy
x = np.random.randn(7, 512)
print("FFT max error vs numpy :", np.abs(D.fft(x) - np.fft.fft(x)).max())
sig = np.random.randn(16000)
S = D.stft(sig, 512, 128)
print("STFT->ISTFT recon error :", np.abs(D.istft(S, 512, 128, len(sig)) - sig).max())

# 2) enhancement tests
fs = 16000
clean = D.synth_speech(8, fs)
D.write_wav("samples/clean_demo.wav", clean, fs)
print(f"\n{'noise':9s} {'inSNR':>5s} {'method':20s} {'est':9s} {'outSNR':>7s} {'segIn':>6s} {'segOut':>6s} {'sec':>5s}")
for kind in ["white", "fan", "traffic", "changing"]:
    for snr in [10, 5]:
        noisy, _ = D.add_noise(clean, kind, snr, fs, seed=3)
        if snr == 5:
            D.write_wav(f"samples/noisy_{kind}.wav", noisy, fs)
        for m in ["spectral_subtraction", "wiener"]:
            for est in ["static", "minstats"]:
                if kind == "changing" and est == "static":
                    pass
                t = time.time()
                y, info = D.enhance(noisy, fs, m, est)
                el = time.time() - t
                print(f"{kind:9s} {snr:5d} {m:20s} {est:9s} {D.snr_db(clean,y):7.2f} "
                      f"{D.seg_snr_db(clean,noisy,fs):6.2f} {D.seg_snr_db(clean,y,fs):6.2f} {el:5.2f}   (in {D.snr_db(clean,noisy):.2f})")
y, _ = D.enhance(D.add_noise(clean, "fan", 5, fs, 3)[0], fs)
D.write_wav("samples/enhanced_fan.wav", y, fs)
