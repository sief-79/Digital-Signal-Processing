"""
Member 2 - Lab 2: NumPy, Matplotlib & Sound Waves (Loudness / RMS)
==================================================================
Covers:
1. NumPy array arithmetic & broadcasting (brightness adjustment on images)
2. Matplotlib histograms for uploaded images (RGB & Grayscale intensity)
3. Sound wave sine generation x(t) = A sin(2*pi*f*t), RMS computation,
   waveform plotting, and optional Windows WAV playback.
"""

import io
import threading
import wave
import numpy as np
from matplotlib.figure import Figure

try:
    import winsound
except ImportError:  # Non-Windows fallback
    winsound = None


def adjust_brightness_numpy(img: np.ndarray, delta: int) -> np.ndarray:
    """
    Use NumPy broadcasting & clipping to brighten or darken an image.
    Demonstrates Lab 2 scalar-array arithmetic safely in uint8.
    """
    shifted = img.astype(np.int16) + int(delta)
    return np.clip(shifted, 0, 255).astype(np.uint8)


def compute_image_histogram_figure(img: np.ndarray, title: str = "Pixel Intensity Histogram") -> Figure:
    """
    Create a Matplotlib Figure plotting the histogram of the image.
    Supports Grayscale (2D), RGB/HSV/CMY (3ch), and CMYK (4ch).
    """
    fig = Figure(figsize=(5.5, 3.6), dpi=100)
    ax = fig.add_subplot(111)

    if img.ndim == 2:
        ax.hist(img.ravel(), bins=256, range=(0, 256), color="#475569", alpha=0.85,
                label="Intensity")
    elif img.shape[2] == 3:
        colors = ("#ef4444", "#22c55e", "#3b82f6")
        labels = ("Channel 1 (R)", "Channel 2 (G)", "Channel 3 (B)")
        for idx, (col, lbl) in enumerate(zip(colors, labels)):
            ax.hist(img[:, :, idx].ravel(), bins=64, range=(0, 256), color=col, alpha=0.45, label=lbl)
    elif img.shape[2] == 4:
        colors = ("#06b6d4", "#ec4899", "#eab308", "#1e293b")
        labels = ("Cyan", "Magenta", "Yellow", "Key (Black)")
        for idx, (col, lbl) in enumerate(zip(colors, labels)):
            ax.hist(img[:, :, idx].ravel(), bins=64, range=(0, 256), color=col, alpha=0.45, label=lbl)

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Pixel Value (0 - 255)")
    ax.set_ylabel("Pixel Count")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def generate_sine_wave(amplitude: float = 0.5, frequency: float = 440.0, duration: float = 1.0, fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """Generate time vector t and sine-wave audio samples x(t) = A * sin(2*pi*f*t)."""
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    sound = amplitude * np.sin(2 * np.pi * frequency * t)
    return t, sound


def compute_rms(signal: np.ndarray) -> float:
    """Compute Root Mean Square (RMS) = sqrt(mean(x^2)) as taught in Lab 2."""
    return float(np.sqrt(np.mean(signal ** 2)))


def create_loudness_plot_figure(frequency: float = 440.0, amplitudes: list[float] | None = None, fs: int = 44100) -> tuple[Figure, list[tuple[float, float]]]:
    """
    Plot the first 500 samples for multiple amplitudes and return (Figure, [(A, rms), ...]).
    Matches Lab 2 Loudness.ipynb.
    """
    if amplitudes is None:
        amplitudes = [0.1, 0.5, 1.0]

    fig = Figure(figsize=(6.0, 3.8), dpi=100)
    ax = fig.add_subplot(111)
    t = np.linspace(0, 1, fs, endpoint=False)
    rms_results: list[tuple[float, float]] = []

    for amp in amplitudes:
        sound = amp * np.sin(2 * np.pi * frequency * t)
        rms = compute_rms(sound)
        rms_results.append((amp, rms))
        ax.plot(t[:500], sound[:500], label=f"A={amp:.2f} (RMS={rms:.3f})")

    ax.set_title(f"Effect of Amplitude on Sound Wave ({frequency:.0f} Hz)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig, rms_results


def play_sine_wave_async(amplitude: float = 0.5, frequency: float = 440.0, duration: float = 0.8, fs: int = 44100) -> bool:
    """Play a generated sine wave asynchronously on Windows using standard-library wave + winsound."""
    if winsound is None:
        return False

    _, sound = generate_sine_wave(amplitude=amplitude, frequency=frequency, duration=duration, fs=fs)
    pcm = np.clip(sound * 32767, -32767, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm.tobytes())

    wav_bytes = buf.getvalue()
    threading.Thread(
        target=lambda: winsound.PlaySound(wav_bytes, winsound.SND_MEMORY),
        daemon=True,
    ).start()
    return True
