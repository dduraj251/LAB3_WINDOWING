import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import hann, hamming, blackman

f1, f2, f3 = 600, 600.25, 599.75
A1, A2, A3 = 2, 0.2, 0.02
fs, N = 500, 2000
k = np.arange(N)
x = (A1*np.sin(2*np.pi*f1/fs*k)
     + A2*np.sin(2*np.pi*f2/fs*k)
     + A3*np.sin(2*np.pi*f3/fs*k))

windows = {
    "Rectangular": np.ones(N),
    "Hann": hann(N, sym=False),
    "Hamming": hamming(N, sym=False),
    "Blackman": blackman(N, sym=False)
}

plt.figure()
plt.plot(k[:100], x[:100])
plt.title("Sygnał – pierwsze 100 próbek")
plt.xlabel("k"); plt.ylabel("x[k]"); plt.grid(); plt.show()

plt.figure()
for name, w in windows.items():
    plt.plot(k, w, label=name)
plt.title("Funkcje okien"); plt.xlabel("k"); plt.ylabel("w[k]")
plt.legend(); plt.grid(); plt.show()

freq = np.fft.rfftfreq(N, d=1/fs)
fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
for ax, (name, w) in zip(axes, windows.items()):
    X = np.fft.rfft(x*w)
    amplitude = 2*np.abs(X)/np.sum(w)
    amplitude[0] /= 2
    db = 20*np.log10(np.maximum(amplitude, 1e-12))
    ax.plot(freq, db); ax.set_title(name)
    ax.set_xlim(96, 104); ax.set_ylim(-100, 10); ax.set_ylabel("dB")
axes[-1].set_xlabel("f [Hz]")
plt.tight_layout(); plt.show()

Nz = 100*N
omega = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(Nz))
for name, w in windows.items():
    W = np.abs(np.fft.fftshift(np.fft.fft(w, n=Nz)))
    W /= W.max()
    Wdb = 20*np.log10(np.maximum(W, 1e-12))
    plt.plot(omega, Wdb, label=name)
plt.xlim(-np.pi, np.pi); plt.ylim(-120, 5)
plt.xlabel("Omega [rad/próbkę]"); plt.ylabel("dB")
plt.title("Widma DTFT okien"); plt.legend(); plt.grid(); plt.show()
