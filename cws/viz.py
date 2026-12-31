"""Matplotlib figures (no Streamlit dependency)."""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy import signal


FIG_DPI = 120                                   # screen-optimised; fig_png() encodes at this dpi
BG, PANEL, FG = "#0E1116", "#151921", "#F4F5F7"
CALL_COLORS = {"CF": "#E65100", "FM": "#4A7C96", "QCF": "#D99B26"}     # signal orange, steel blue, ochre
# graphite -> steel blue -> ochre -> stone: a spectrogram colormap with no purple (matplotlib's magma has it) and no green
CMAP = LinearSegmentedColormap.from_list("cws_field", ["#14171A", "#243845", "#4A7C96", "#D99B26", "#F4F5F7"])


def fig_png(fig, dpi: int = None) -> bytes:
    """Render a figure to PNG bytes (savefig happens here, not inside st.pyplot, which deprecates savefig keyword arguments) and
    close it. A closed Figure can still be saved, so the same figure can be re-encoded on a later Streamlit rerun."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi or FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _dark(fig, axes):
    """Match the app's dark emerald/slate theme."""
    fig.patch.set_facecolor(BG)
    for a in np.atleast_1d(axes):
        a.set_facecolor(PANEL)
        a.tick_params(colors=FG)
        for sp in a.spines.values():
            sp.set_color("#2A303B")
        a.xaxis.label.set_color(FG); a.yaxis.label.set_color(FG); a.title.set_color(FG)
    return fig


def _spec(x, sr, fmax_hz, nperseg, max_cols=2500):
    f, t, S = signal.spectrogram(x, sr, nperseg=nperseg, noverlap=nperseg // 2)
    sel = f <= fmax_hz
    S = 10 * np.log10(S[sel] + 1e-14)
    k = max(1, S.shape[1] // max_cols)                       # average in time so long files stay light
    n = S.shape[1] // k * k
    return f[sel] / 1000.0, S[:, :n].reshape(S.shape[0], -1, k).mean(axis=2)


def gated_signal(gate, n):
    out = np.zeros(n, dtype=np.float32)
    for s0, clip in gate.clips:
        i = int(s0 * gate.sr)
        out[i:i + len(clip)] = clip[: max(0, n - i)]
    return out


def before_after_figure(samples, sr, gate, mode, max_seconds=120.0):
    """Raw spectrogram on top, the same spectrogram after the noise gate below."""
    n = min(len(samples), int(max_seconds * sr))
    fmax = min(0.5 * sr, 100_000.0 if mode == "bat" else 12_000.0)
    nperseg = 1024 if mode == "bat" else 512
    raw, gated = np.asarray(samples[:n]), gated_signal(gate, len(samples))[:n]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True, dpi=FIG_DPI)
    vmin = vmax = None
    for a, sig, title in ((ax[0], raw, "Before: raw recording"),
                          (ax[1], gated, "After noise gate: " + gate.summary["banner"].split("->", 1)[1].strip())):
        f, S = _spec(sig, sr, fmax, nperseg)
        if vmin is None:
            vmin, vmax = np.percentile(S, 5), np.percentile(S, 99.9)
        a.imshow(S, origin="lower", aspect="auto", extent=[0, n / sr, f[0], f[-1]], vmin=vmin, vmax=vmax, cmap=CMAP)
        a.set_ylabel("kHz"); a.set_title(title, fontsize=9)
    ax[1].set_xlabel("time (s)")
    fig = _dark(fig, ax)
    plt.close(fig)                       # leave pyplot's registry: the Figure object still renders, and nothing piles up across runs
    return fig


def pulse_figure(pulses):
    fig, ax = plt.subplots(figsize=(10, 2.8), constrained_layout=True, dpi=FIG_DPI)
    for ct, g in pulses.groupby("call_type"):
        ax.scatter(g.t_start_s, g.fmaxe_khz, s=12, c=CALL_COLORS.get(ct, "#B4BAC3"), label=f"{ct} ({len(g)})")
    ax.set_xlabel("time (s)"); ax.set_ylabel("FMAXE (kHz)")
    leg = ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#2A303B")
    for t in leg.get_texts():
        t.set_color(FG)
    fig = _dark(fig, ax)
    plt.close(fig)
    return fig
