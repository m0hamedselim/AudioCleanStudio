"""Speech Enhancement Studio - Tkinter GUI for dsp_core.py"""
import os, sys, time, tempfile, subprocess, threading, queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import dsp_core as D

try:
    import winsound
except ImportError:
    winsound = None


def resource_dir():
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


class App:
    def __init__(self, root):
        self.root = root
        root.title("استوديو تنقية الصوت | Speech Enhancement Studio")
        root.geometry("1500x900")
        root.minsize(1150, 700)

        self.fs = 16000
        self.noisy = self.clean = self.enh = None
        self.info = None
        self._worker_queue = queue.Queue()
        self._busy = False

        style = ttk.Style()
        try:
            style.configure("TLabel", font=("Segoe UI", 10))
            style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"))
            style.configure("TButton", font=("Segoe UI", 10))
        except Exception:
            pass

        # القائمة الجانبية داخل Canvas قابل للتمرير؛ لا يتم إخفاء أي إعداد.
        side_shell = ttk.Frame(root)
        side_shell.pack(side=tk.LEFT, fill=tk.Y)

        side_canvas = tk.Canvas(side_shell, width=390, highlightthickness=0,
                                borderwidth=0)
        side_scrollbar = ttk.Scrollbar(side_shell, orient=tk.VERTICAL,
                                       command=side_canvas.yview)
        side_canvas.configure(yscrollcommand=side_scrollbar.set)
        side_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        side_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        side = ttk.Frame(side_canvas, padding=10)
        side_window = side_canvas.create_window((0, 0), window=side, anchor="nw")

        def update_scroll_region(_event=None):
            side_canvas.configure(scrollregion=side_canvas.bbox("all"))

        def fit_side_width(event):
            side_canvas.itemconfigure(side_window, width=event.width)

        side.bind("<Configure>", update_scroll_region)
        side_canvas.bind("<Configure>", fit_side_width)

        # عجلة الماوس تعمل عند الوقوف فوق القائمة الجانبية.
        def scroll_sidebar(event):
            if getattr(event, "delta", 0):
                side_canvas.yview_scroll(int(-event.delta / 120), "units")
            elif getattr(event, "num", None) == 4:
                side_canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                side_canvas.yview_scroll(1, "units")

        side_canvas.bind("<Enter>", lambda _e: side_canvas.bind_all("<MouseWheel>", scroll_sidebar))
        side_canvas.bind("<Leave>", lambda _e: side_canvas.unbind_all("<MouseWheel>"))
        side_canvas.bind("<Button-4>", scroll_sidebar)
        side_canvas.bind("<Button-5>", scroll_sidebar)

        main = ttk.Frame(root, padding=(4, 10, 10, 10))
        main.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        header = ttk.Label(side, text="استوديو تنقية الصوت",
                           font=("Segoe UI", 16, "bold"))
        header.pack(anchor="center", pady=(0, 3))
        ttk.Label(side, text="حمّل التسجيل، اختار الإعدادات، ثم ابدأ التنقية.",
                  wraplength=330, justify="center").pack(pady=(0, 3))
        ttk.Label(side, text="↕ مرّر لأسفل لرؤية باقي الإعدادات والنتائج",
                  foreground="#176b39", font=("Segoe UI", 9, "bold"),
                  justify="center").pack(pady=(0, 8))

        # 1) Input
        f = ttk.LabelFrame(side, text="١. ملفات الصوت", padding=8)
        f.pack(fill=tk.X, pady=4)
        ttk.Button(f, text="اختيار تسجيل فيه ضوضاء",
                   command=self.load_noisy).pack(fill=tk.X, pady=2)
        ttk.Button(f, text="اختيار النسخة النظيفة للمقارنة (اختياري)",
                   command=self.load_clean).pack(fill=tk.X, pady=2)
        self.lbl_file = ttk.Label(f, text="لم يتم اختيار ملف بعد",
                                  wraplength=300, justify="right")
        self.lbl_file.pack(fill=tk.X, pady=(5, 0))

        # Test mode
        f = ttk.LabelFrame(side, text="تجربة البرنامج بإضافة ضوضاء", padding=8)
        f.pack(fill=tk.X, pady=4)
        ttk.Label(f, text="نوع الضوضاء المضافة:").pack(anchor="w")
        self.noise_kind = tk.StringVar(value="مروحة")
        ttk.Combobox(
            f, textvariable=self.noise_kind, state="readonly",
            values=["ضوضاء بيضاء", "مروحة", "مرور", "ضوضاء متغيرة"]
        ).pack(fill=tk.X, pady=2)
        r = ttk.Frame(f)
        r.pack(fill=tk.X, pady=3)
        ttk.Label(r, text="مستوى الضوضاء (SNR بالديسيبل):").pack(side=tk.LEFT)
        self.in_snr = tk.DoubleVar(value=5)
        ttk.Spinbox(r, from_=-5, to=30, increment=1, width=6,
                    textvariable=self.in_snr).pack(side=tk.RIGHT)
        ttk.Button(f, text="اختيار ملف نظيف وإضافة الضوضاء",
                   command=self.make_noisy).pack(fill=tk.X, pady=(3, 0))
        ttk.Label(f, text="استخدم ده لو عايز تختبر البرنامج على تسجيل نظيف وتضيف له ضوضاء بنفسك.",
                  wraplength=300, foreground="#555", justify="right").pack(anchor="e", pady=(4, 0))

        # 2) Algorithm
        f = ttk.LabelFrame(side, text="٢. طريقة التنقية", padding=8)
        f.pack(fill=tk.X, pady=4)

        ttk.Label(f, text="طريقة إزالة الضوضاء:").pack(anchor="w")
        self.method = tk.StringVar(value="الطرح الطيفي (Spectral Subtraction)")
        ttk.Combobox(
            f, textvariable=self.method, state="readonly",
            values=[
                "الطرح الطيفي (Spectral Subtraction)",
                "مرشح وينر (Wiener)"
            ]
        ).pack(fill=tk.X, pady=2)
        ttk.Label(f, text="الطرح الطيفي: تحكم مباشر في قوة الإزالة. وينر: تنقية أكثر سلاسة.",
                  wraplength=300, foreground="#555", justify="right").pack(anchor="e", pady=(0, 5))

        ttk.Label(f, text="طريقة تقدير الضوضاء:").pack(anchor="w")
        self.est = tk.StringVar(value="تقدير متكيف (MinStats)")
        ttk.Combobox(
            f, textvariable=self.est, state="readonly",
            values=[
                "تقدير متكيف (MinStats)",
                "تقدير ثابت من بداية التسجيل (Static)"
            ]
        ).pack(fill=tk.X, pady=2)
        ttk.Label(f, text="MinStats يتابع تغير الضوضاء. Static يعتمد على أول جزء من التسجيل، ولازم يكون خاليًا من الكلام.",
                  wraplength=300, foreground="#555", justify="right").pack(anchor="e", pady=(0, 5))

        ttk.Separator(f).pack(fill=tk.X, pady=5)
        ttk.Label(f, text="٣. ضبط قوة التنقية", font=("Segoe UI", 10, "bold")).pack(anchor="w")

        self.alpha = self._slider(
            f, "قوة إزالة الضوضاء (Alpha)", 1.0, 4.0, 2.0,
            "أقل إزالة", "إزالة أقوى", "المقترح: 1.5 – 2.5",
            "يعمل مع الطرح الطيفي فقط. زوّده لو الضوضاء ما زالت واضحة، وقلّله لو الكلام اتشوّه."
        )
        self.beta = self._slider(
            f, "الحفاظ على الصوت الضعيف (Beta)", 0.0, 0.5, 0.1,
            "يسمح بمرور صوت أقل", "يحافظ على صوت أكثر", "المقترح: 0.08 – 0.15",
            "تقليله قد يزيل ضوضاء أكثر لكنه قد يحذف حروفًا هادئة. زيادته تحافظ على الكلام الضعيف وقد تمرر ضوضاء أكثر."
        )
        self.bias = self._slider(
            f, "حساسية تقدير الضوضاء (Bias)", 1.0, 3.0, 1.6,
            "تقدير أقل للضوضاء", "تقدير أعلى للضوضاء", "المقترح: 1.3 – 1.8",
            "يؤثر مع MinStats فقط. زيادته قد تقوي الإزالة، لكن المبالغة قد تؤثر على الكلام."
        )
        self.init_sec = self._slider(
            f, "مدة عينة الضوضاء الأولى (Init Sec)", 0.1, 1.5, 0.3,
            "مدة أقصر", "مدة أطول", "المقترح: 0.2 – 0.5 ثانية",
            "يؤثر مع Static فقط. لازم الجزء المختار من بداية التسجيل يكون ضوضاء من غير كلام."
        )

        # 4) Run and progress
        f = ttk.LabelFrame(side, text="٤. التنقية والاستماع والحفظ", padding=8)
        f.pack(fill=tk.X, pady=4)
        self.btn_enhance = ttk.Button(f, text="▶ ابدأ تنقية الصوت",
                                      command=self.process)
        self.btn_enhance.pack(fill=tk.X, pady=2)

        self.progress = ttk.Progressbar(f, mode="indeterminate", length=280)
        self.progress.pack(fill=tk.X, pady=(7, 2))
        self.status = tk.StringVar(value="جاهز لاستقبال ملف صوت")
        ttk.Label(f, textvariable=self.status, wraplength=300,
                  justify="right").pack(fill=tk.X)

        r = ttk.Frame(f)
        r.pack(fill=tk.X, pady=5)
        ttk.Button(r, text="استماع للأصل", command=lambda: self.play(self.noisy)).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(r, text="استماع للنتيجة", command=lambda: self.play(self.enh)).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(r, text="إيقاف", command=self.stop).pack(side=tk.LEFT, padx=1)
        ttk.Button(f, text="حفظ الصوت بعد التنقية",
                   command=self.save).pack(fill=tk.X, pady=(2, 0))

        f = ttk.LabelFrame(side, text="نتائج المعالجة", padding=8)
        f.pack(fill=tk.BOTH, expand=True, pady=4)
        self.res = tk.StringVar(value="ستظهر هنا مدة المعالجة ومؤشرات جودة الصوت.")
        ttk.Label(f, textvariable=self.res, justify=tk.LEFT,
                  font=("Consolas", 9), wraplength=300).pack(anchor="nw")

        self.fig = Figure(figsize=(9, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        NavigationToolbar2Tk(self.canvas, main).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.draw_all()

    def _slider(self, parent, text, lo, hi, val, left_hint, right_hint,
                recommended, explanation):
        var = tk.DoubleVar(value=val)
        lab = ttk.Label(parent, text=f"{text}: {val:.2f}",
                        font=("Segoe UI", 9, "bold"))
        lab.pack(anchor="w", pady=(5, 0))
        scale = ttk.Scale(
            parent, from_=lo, to=hi, variable=var,
            command=lambda v: lab.config(text=f"{text}: {float(v):.2f}")
        )
        scale.pack(fill=tk.X, pady=(0, 0))

        # Visual recommended interval directly under the slider.
        import re
        nums = [float(v) for v in re.findall(r"\d+(?:\.\d+)?", recommended)]
        marker = tk.Canvas(parent, height=13, highlightthickness=0, bg=parent.winfo_toplevel().cget("background"))
        marker.pack(fill=tk.X, pady=(0, 1))
        def draw_recommended_band(_event=None):
            marker.delete("all")
            width = max(marker.winfo_width(), 100)
            x0, x1, y = 7, width - 7, 6
            marker.create_line(x0, y, x1, y, fill="#b8b8b8", width=3)
            if len(nums) >= 2 and hi > lo:
                left = x0 + (max(lo, min(hi, nums[0])) - lo) / (hi - lo) * (x1 - x0)
                right = x0 + (max(lo, min(hi, nums[1])) - lo) / (hi - lo) * (x1 - x0)
                marker.create_line(left, y, right, y, fill="#23864b", width=6)
                marker.create_oval(left-3, y-3, left+3, y+3, fill="#176b39", outline="")
                marker.create_oval(right-3, y-3, right+3, y+3, fill="#176b39", outline="")
        marker.bind("<Configure>", draw_recommended_band)
        marker.after_idle(draw_recommended_band)

        hints = ttk.Frame(parent)
        hints.pack(fill=tk.X)
        ttk.Label(hints, text=f"← {left_hint}", foreground="#666",
                  font=("Segoe UI", 8)).pack(side=tk.LEFT)
        ttk.Label(hints, text=f"{right_hint} →", foreground="#666",
                  font=("Segoe UI", 8)).pack(side=tk.RIGHT)
        ttk.Label(parent, text=f"● {recommended}", foreground="#167545",
                  font=("Segoe UI", 8, "bold")).pack(anchor="e")
        ttk.Label(parent, text=explanation, wraplength=300,
                  foreground="#555", justify="right",
                  font=("Segoe UI", 8)).pack(anchor="e", pady=(0, 4))
        return var

    # ---------------------------------------------------------- file actions
    def load_noisy(self):
        p = filedialog.askopenfilename(filetypes=[("WAV", "*.wav")], initialdir=os.path.join(resource_dir(), "samples"))
        if not p: return
        try:
            self.noisy, self.fs = D.read_wav(p)
        except Exception as e:
            messagebox.showerror("Error", f"تعذر قراءة ملف الصوت: {e}"); return
        self.clean = self.enh = None
        self.lbl_file.config(text=f"{os.path.basename(p)}\n{self.fs} Hz, {len(self.noisy)/self.fs:.1f} s")
        self.res.set("-"); self.draw_all()

    def load_clean(self):
        p = filedialog.askopenfilename(filetypes=[("WAV", "*.wav")], initialdir=os.path.join(resource_dir(), "samples"))
        if not p: return
        c, fs = D.read_wav(p)
        if fs != self.fs: messagebox.showerror("Error", "معدل العينة مختلف عن التسجيل الذي يحتوي على الضوضاء."); return
        self.clean = c
        messagebox.showinfo("OK", "تم تحميل النسخة المرجعية؛ ستظهر مؤشرات المقارنة.")

    def make_noisy(self):
        p = filedialog.askopenfilename(filetypes=[("WAV", "*.wav")], initialdir=os.path.join(resource_dir(), "samples"))
        if not p: return
        self.clean, self.fs = D.read_wav(p)
        noise_map = {
            "ضوضاء بيضاء": "white",
            "مروحة": "fan",
            "مرور": "traffic",
            "ضوضاء متغيرة": "changing"
        }
        self.noisy, _ = D.add_noise(
            self.clean, noise_map[self.noise_kind.get()], self.in_snr.get(), self.fs
        )
        self.enh = None
        self.lbl_file.config(text=f"{os.path.basename(p)} + {self.noise_kind.get()} noise @ {self.in_snr.get():.0f} dB")
        self.res.set("-"); self.draw_all()

    def save(self):
        if self.enh is None: messagebox.showwarning("لا يوجد صوت لحفظه", "ابدأ التنقية أولًا."); return
        p = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")])
        if p: D.write_wav(p, self.enh, self.fs)

    # ---------------------------------------------------------- audio
    def play(self, x):
        if x is None: return
        self.stop()
        path = os.path.join(tempfile.gettempdir(), "se_play.wav")
        D.write_wav(path, x, self.fs)
        if winsound:
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            for cmd in ("afplay", "aplay"):
                try: self._proc = subprocess.Popen([cmd, path]); return
                except OSError: continue

    def stop(self):
        if winsound: winsound.PlaySound(None, winsound.SND_PURGE)
        elif getattr(self, "_proc", None): self._proc.terminate()

    # ---------------------------------------------------------- processing
    def process(self):
        if self.noisy is None:
            messagebox.showwarning("لا يوجد تسجيل", "اختار ملفًا يحتوي على ضوضاء أولًا.")
            return
        if self._busy:
            return

        self._busy = True
        self.btn_enhance.config(state="disabled")
        self.root.config(cursor="watch")
        self.status.set("جاري تنقية الصوت... انتظر حتى تكتمل المعالجة.")
        self.progress.start(12)

        # Snapshot the current inputs/settings before starting the worker.
        noisy = self.noisy.copy()
        clean = None if self.clean is None else self.clean.copy()
        fs = self.fs
        method = "wiener" if self.method.get().startswith("مرشح وينر") else "spectral_subtraction"
        estimator = "static" if self.est.get().startswith("تقدير ثابت") else "minstats"
        alpha = self.alpha.get()
        beta = self.beta.get()
        init_sec = self.init_sec.get()
        bias = self.bias.get()

        def worker():
            try:
                t0 = time.time()
                enhanced, info = D.enhance(
                    noisy, fs, method, estimator,
                    alpha=alpha, beta=beta,
                    init_sec=init_sec, bias=bias
                )
                elapsed = max(time.time() - t0, 1e-9)
                duration = len(noisy) / fs
                lines = [
                    f"زمن المعالجة: {elapsed:.2f} ثانية",
                    f"سرعة المعالجة: {duration / elapsed:.1f}x من الزمن الحقيقي",
                    ""
                ]
                if clean is not None:
                    lines += [
                        "مقارنة بالنسخة النظيفة:",
                        f"SNR قبل: {D.snr_db(clean, noisy):.2f} dB",
                        f"SNR بعد: {D.snr_db(clean, enhanced):.2f} dB",
                        f"التحسن: {D.snr_db(clean, enhanced) - D.snr_db(clean, noisy):+.2f} dB",
                        f"SegSNR قبل: {D.seg_snr_db(clean, noisy, fs):.2f} dB",
                        f"SegSNR بعد: {D.seg_snr_db(clean, enhanced, fs):.2f} dB",
                        ""
                    ]
                lines += [
                    "تقدير تقريبي بدون مرجع نظيف:",
                    f"Input SNR التقريبي: {D.blind_snr_estimate(info['P'], info['N']):.1f} dB",
                    f"خفض القدرة الكلية: {10*np.log10(np.sum(info['P']) / np.sum(info['P']*info['G']**2)):.1f} dB"
                ]
                self._worker_queue.put(("done", (enhanced, info, "\n".join(lines))))
            except Exception as exc:
                self._worker_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, self._check_worker)

    def _check_worker(self):
        try:
            kind, payload = self._worker_queue.get_nowait()
        except queue.Empty:
            if self._busy:
                self.root.after(100, self._check_worker)
            return

        self.progress.stop()
        self.root.config(cursor="")
        self._busy = False
        self.btn_enhance.config(state="normal")

        if kind == "error":
            self.status.set("حصل خطأ أثناء التنقية.")
            messagebox.showerror("خطأ أثناء المعالجة", payload)
            return

        self.enh, self.info, result_text = payload
        self.res.set(result_text)
        self.status.set("اكتملت التنقية. تقدر تسمع النتيجة أو تحفظها.")
        self.draw_all()

    # ---------------------------------------------------------- plots
    def draw_all(self):
        self.fig.clear()
        axs = self.fig.subplots(2, 2)
        a1, a2, a3, a4 = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
        if self.noisy is None:
            for a in (a1, a2, a3, a4): a.axis("off")
            a1.text(0.5, 0.5, "اختار ملف صوت للبدء", ha="center", transform=a1.transAxes)
        else:
            t = np.arange(len(self.noisy)) / self.fs
            a1.plot(t, self.noisy, lw=0.5, label="قبل التنقية", color="tab:red", alpha=0.7)
            if self.enh is not None: a1.plot(t, self.enh, lw=0.5, label="بعد التنقية", color="tab:blue")
            a1.set_title("شكل الموجة قبل وبعد"); a1.set_xlabel("الزمن (ثانية)"); a1.legend(loc="upper right")
            if self.enh is not None:
                P, N, G = self.info["P"], self.info["N"], self.info["G"]
                f = np.arange(P.shape[1]) * self.fs / self.info["n_fft"]
                a2.plot(f, 10*np.log10(P.mean(0)+1e-12), label="قبل التنقية", color="tab:red")
                a2.plot(f, 10*np.log10(N.mean(0)+1e-12), label="الضوضاء المقدرة", color="k")
                a2.plot(f, 10*np.log10((P*G**2).mean(0)+1e-12), label="بعد التنقية", color="tab:blue")
                a2.set_title("متوسط طاقة الترددات"); a2.set_xlabel("التردد (Hz)"); a2.set_ylabel("القوة (dB)"); a2.legend()
            else:
                a2.axis("off")
            for ax, x, ttl in ((a3, self.noisy, "خريطة الترددات - قبل التنقية"), (a4, self.enh, "خريطة الترددات - بعد التنقية")):
                if x is None: ax.axis("off"); continue
                ax.imshow(D.spectrogram_db(x, self.fs), origin="lower", aspect="auto", cmap="magma",
                          extent=[0, len(x)/self.fs, 0, self.fs/2])
                ax.set_title(ttl); ax.set_xlabel("الزمن (ثانية)"); ax.set_ylabel("التردد (Hz)")
        self.fig.tight_layout(); self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
