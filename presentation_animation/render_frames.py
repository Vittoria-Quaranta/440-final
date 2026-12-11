"""
Render click-through slideshow frames explaining the two VC3 codecs.

    uv run presentation_animation/render_frames.py
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).with_name("frames")
FIGSIZE, DPI = (16, 9), 120

INK, MUTED, FAINT = "#1a202c", "#718096", "#e2e8f0"
BLUE, PURPLE, ORANGE, WIN = "#2b6cb0", "#805ad5", "#dd6b20", "#fbd38d"
RED, GREEN, GREY = "#c53030", "#2f855a", "#a0aec0"

plt.rcParams.update({
    "font.size": 14, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "axes.titlesize": 15, "axes.titlecolor": MUTED, "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED,
})


def n(v, fmt="{}"):
    """Number with a real minus sign."""
    return fmt.format(v).replace("-", "\u2212")


class Deck:
    def __init__(self, name, title):
        self.name = name
        self.title = title
        self.count = 0

    def fig(self, subtitle):
        fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
        fig.text(0.04, 0.955, self.title, fontsize=24, weight="bold", color=INK, va="top")
        fig.text(0.04, 0.905, subtitle, fontsize=17, color=MUTED, va="top")
        return fig

    def save(self, fig):
        fig.savefig(OUT / f"{self.name}_{self.count:03d}.png", dpi=DPI)
        plt.close(fig)
        self.count += 1


def panel(fig, lines, rect=(0.72, 0.08, 0.26, 0.76)):
    ax = fig.add_axes(rect)
    ax.axis("off")
    ax.text(0, 1, "\n".join(lines), family="DejaVu Sans Mono", fontsize=15,
            va="top", color=INK, linespacing=1.65, transform=ax.transAxes)


def stems(ax, xs, ys, color, labels=True, hollow=False, alpha=1.0, size=9, fmt="{}"):
    for x, y in zip(xs, ys):
        ax.plot([x, x], [0, y], color=color, lw=2, alpha=alpha, zorder=2)
        ax.plot(x, y, "o", ms=size, mfc="white" if hollow else color, mec=color,
                mew=2, alpha=alpha, zorder=4)
        if labels:
            up = y >= 0
            ax.annotate(n(y, fmt), (x, y), xytext=(0, 10 if up else -10),
                        textcoords="offset points", ha="center",
                        va="bottom" if up else "top", fontsize=12, color=color)


# ======================================================================
# Lossless
# ======================================================================

def fivepoint_endpoint(f0, f1, f2, f3, f4):
    return (25 * f4 - 48 * f3 + 36 * f2 - 16 * f1 + 3 * f0) // 12


LL_N = 16
LL_T = np.arange(LL_N)
LL_SIG = np.round(40 * np.sin(2 * np.pi * LL_T / 16)
                  + 6 * np.sin(2 * np.pi * LL_T / 6)).astype(np.int64)


def ll_predict(seq, i):
    f = [int(v) for v in seq[i - 5:i]]
    d = fivepoint_endpoint(*f)
    return f, d, f[4] + d


LL_RES = {i: ll_predict(LL_SIG, i)[2] - int(LL_SIG[i]) for i in range(5, LL_N)}
LL_LIM = np.abs(LL_SIG).max() * 1.4


def ll_frame(deck, subtitle, known, lines, window=None, pred=None,
             residuals=(), hi=None, unknown_marks=False, new=None, seeds=True):
    fig = deck.fig(subtitle)
    gs = fig.add_gridspec(2, 1, left=0.06, right=0.68, top=0.83, bottom=0.07,
                          height_ratios=[3, 2], hspace=0.35)
    top, bot = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for ax, lim, title in ((top, LL_LIM, "samples"),
                           (bot, LL_LIM, "stored (seed in purple, residuals in red)")):
        ax.set_xlim(-0.7, LL_N - 0.3)
        ax.set_ylim(-lim, lim)
        ax.set_xticks(LL_T)
        ax.axhline(0, color=FAINT, lw=1, zorder=0)
        ax.set_title(title)

    if window is not None:
        top.axvspan(window - 5.45, window - 0.55, color=WIN, alpha=0.45, zorder=0)
        top.text(window - 3, LL_LIM * 0.92, "last five", ha="center", color=ORANGE, va="top")

    for i in range(LL_N):
        if known[i]:
            color = GREEN if i == new else (PURPLE if i < 5 else BLUE)
            stems(top, [i], [int(LL_SIG[i])], color)
        elif unknown_marks:
            top.text(i, 0, "?", ha="center", va="center", color=GREY, fontsize=18)
        else:
            stems(top, [i], [int(LL_SIG[i])], GREY, labels=False, alpha=0.18)

    if pred is not None:
        i, p = pred
        f4 = int(LL_SIG[i - 1])
        top.plot([i - 1, i], [f4, p], "--", color=ORANGE, lw=2, zorder=3)
        top.plot(i, p, "D", ms=11, mfc="white", mec=ORANGE, mew=2.5, zorder=5)
        top.annotate(f"pred {n(p)}", (i, p), xytext=(14, 0), textcoords="offset points",
                     va="center", color=ORANGE, fontsize=12)
        if known[i]:
            top.plot([i + 0.25] * 2, [p, int(LL_SIG[i])], color=RED, lw=3, zorder=5)

    for i in residuals:
        big = i == hi
        stems(bot, [i], [LL_RES[i]], RED, size=11 if big else 8, alpha=1 if big or hi is None else 0.55)
    if seeds:
        stems(bot, range(5), [int(v) for v in LL_SIG[:5]], PURPLE)
    panel(fig, lines)
    deck.save(fig)


def lossless_encode():
    deck = Deck("1_lossless_encode", "Lossless encode: predict each sample, store the error")
    all_known = np.ones(LL_N, bool)
    ll_frame(deck, "a small signal (PCM audio)", all_known,
             ["16 samples", "", "values range", f"  {n(LL_SIG.min())} … {n(LL_SIG.max())}"],
             seeds=False)
    ll_frame(deck, "the first five samples (the seed) are stored as-is", all_known,
             ["seed =", "  [" + ", ".join(n(int(v)) for v in LL_SIG[:5]) + "]",
              "", "no prediction possible yet:", "the formula needs 5 points", "",
              "copied straight into", "the stored data"])

    for i in range(5, LL_N):
        f, d, p = ll_predict(LL_SIG, i)
        x = int(LL_SIG[i])
        known_before = LL_T < i
        known_after = LL_T <= i
        done = [j for j in LL_RES if j < i]
        flines = ["f0 f1 f2 f3 f4 =", "  " + "  ".join(n(v) for v in f)]
        dlines = ["slope at f4 (five-point endpoint):",
                  "d = (25·f4 − 48·f3 + 36·f2",
                  "      − 16·f1 + 3·f0) // 12",
                  f"  = {n(25 * f[4] - 48 * f[3] + 36 * f[2] - 16 * f[1] + 3 * f[0])} // 12 = {n(d)}",
                  "", f"pred = f4 + d = {n(p)}"]
        rlines = [f"actual    = {n(x)}", f"pred      = {n(p)}",
                  f"residual  = pred − actual = {n(p - x)}",
                  "", "(code: d − (actual − f4)", f"       = {n(d)} − ({n(x)} − {n(f[4])}) = {n(p - x)})"]
        if i < 8:  # walk through slowly
            ll_frame(deck, f"sample {i}: look at the window of the previous five",
                     known_before, flines, window=i, residuals=done)
            ll_frame(deck, f"sample {i}: extrapolate one step with the estimated slope",
                     known_before, flines + [""] + dlines, window=i, pred=(i, p), residuals=done)
            ll_frame(deck, f"sample {i}: the residual is how far off the prediction was",
                     known_after, rlines, window=i, pred=(i, p), residuals=done + [i], hi=i)
        else:
            ll_frame(deck, f"sample {i}: slide the window, predict, store the error",
                     known_after, flines + [f"pred = {n(f[4])} + {n(d)} = {n(p)}", ""] + rlines[:3],
                     window=i, pred=(i, p), residuals=done + [i], hi=i)

    res = list(LL_RES.values())
    ll_frame(deck, "residuals are near zero and less varied, which DEFLATE handles well",
             all_known,
             [f"samples   {n(LL_SIG.min())} … {n(LL_SIG.max())}",
              f"residuals {n(min(res))} … {n(max(res))}", "",
              "stored per channel:", "  seed: 5 × int32", f"  residuals: {len(res)} ints",
              "  → compress()"],
             residuals=list(LL_RES))


def _wrap(vals, per=6):
    rows = [", ".join(n(v) for v in vals[i:i + per]) for i in range(0, len(vals), per)]
    return ["  [" + ",\n   ".join(rows) + "]"]


def lossless_decode():
    deck = Deck("2_lossless_decode", "Lossless decode: same prediction; we add the error to recover the original")
    known = LL_T < 5
    ll_frame(deck, "we start with only the seed and the residuals", known,
             ["seed =", "  [" + ", ".join(n(int(v)) for v in LL_SIG[:5]) + "]", "",
              "residuals ="] + _wrap(list(LL_RES.values())),
             residuals=list(LL_RES), unknown_marks=True)

    for i in range(5, LL_N):
        f, d, p = ll_predict(LL_SIG, i)
        x, r = int(LL_SIG[i]), LL_RES[i]
        before, after = LL_T < i, LL_T <= i
        flines = ["f0 f1 f2 f3 f4 =", "  " + "  ".join(n(v) for v in f)]
        xlines = [f"pred     = f4 + d = {n(p)}", f"residual = {n(r)}", "",
                   "sample   = pred − residual", f"         = {n(p)} − ({n(r)}) = {n(x)}"]
        if i < 7:
            ll_frame(deck, f"sample {i}: the window holds samples we already decoded",
                     before, flines, window=i, residuals=list(LL_RES), hi=i, unknown_marks=True)
            ll_frame(deck, f"sample {i}: identical integer maths gives the identical prediction",
                     before, flines + ["", f"d = {n(d)}", f"pred = f4 + d = {n(p)}"],
                     window=i, pred=(i, p), residuals=list(LL_RES), hi=i, unknown_marks=True)
            ll_frame(deck, f"sample {i}: subtract the stored residual to recover the sample",
                     after, xlines, window=i, pred=(i, p), residuals=list(LL_RES), hi=i,
                     unknown_marks=True, new=i)
        else:
            ll_frame(deck, f"sample {i}: slide, predict, correct",
                     after, flines + [""] + xlines, window=i, pred=(i, p),
                     residuals=list(LL_RES), hi=i, unknown_marks=True, new=i)

    ll_frame(deck, "every sample recovered exactly: the output is identical to the input",
             np.ones(LL_N, bool), ["decoded == original  ✓", "",
                                   "works because the decoder", "predicts from the same",
                                   "samples the encoder saw,", "using only integer maths"],
             residuals=list(LL_RES))


# ======================================================================
# Lossy (MDCT + quantization)
# ======================================================================

N = 16           # hop_length
Q = 40           # quant_step
L = 64
SHOW_B = 2       # block used for the close-ups
LY_T = np.arange(L)
LY_SIG = np.round(60 * np.sin(2 * np.pi * LY_T / 32 + 0.3)
                  + 25 * np.sin(2 * np.pi * LY_T * 5 / 32)).astype(np.int64)

N2, KK = np.arange(2 * N), np.arange(N)
BASIS = np.cos(np.pi / N * (N2[None, :] + 0.5 + N / 2) * (KK[:, None] + 0.5))  # (N, 2N)
WINDOW = np.sin(np.pi * (N2 + 0.5) / (2 * N))
PAD_BACK = N + (-L) % N
XP = np.concatenate([np.zeros(N), LY_SIG, np.zeros(PAD_BACK)])
XPOS = np.arange(len(XP)) - N
NB = len(XP) // N - 1
WBLOCKS = np.stack([XP[b * N:b * N + 2 * N] for b in range(NB)]) * WINDOW
COEF = WBLOCKS @ BASIS.T
QCOEF = np.round(COEF / Q).astype(int)
DEQ = QCOEF * Q
YSEG = (2 / N) * (DEQ @ BASIS) * WINDOW            # windowed IMDCT of each block
RECON_P = np.zeros(len(XP))
for _b in range(NB):
    RECON_P[_b * N:_b * N + 2 * N] += YSEG[_b]
RECON = np.round(RECON_P[N:N + L]).astype(np.int64)

LY_LIM = np.abs(LY_SIG).max() * 1.3
C_LIM = np.abs(COEF).max() * 1.25


def block_x(b):
    return XPOS[b * N:b * N + 2 * N]


def sig_axis(ax, padded=True):
    ax.set_xlim(XPOS[0] - 1, XPOS[-1] + 1) if padded else ax.set_xlim(-1, L)
    ax.set_ylim(-LY_LIM, LY_LIM)
    ax.axhline(0, color=FAINT, lw=1, zorder=0)
    if padded:
        ax.axvspan(XPOS[0] - 1, -0.5, color=FAINT, alpha=0.5, zorder=0)
        ax.axvspan(L - 0.5, XPOS[-1] + 1, color=FAINT, alpha=0.5, zorder=0)


def plot_sig(ax, padded=True, color=BLUE, alpha=1.0):
    ax.plot(LY_T, LY_SIG, "-o", color=color, ms=4, lw=1.5, alpha=alpha, zorder=3)
    if padded:
        ax.plot(XPOS[:N], XP[:N], "o", color=GREY, ms=4)
        ax.plot(XPOS[N + L:], XP[N + L:], "o", color=GREY, ms=4)


# ---------- part 1: lapping ----------

def lap_frame(deck, subtitle, upto, padded=True, lines=None, windows_only=False):
    fig = deck.fig(subtitle)
    top = fig.add_axes([0.06, 0.47, 0.64 if lines else 0.9, 0.36])
    if windows_only:
        top.set_xlim(XPOS[0] - 1, XPOS[-1] + 1)
        top.set_ylim(0, 1.25)
        total = np.zeros(len(XP))
        for b in range(NB):
            c = ORANGE if b % 2 == 0 else PURPLE
            top.plot(block_x(b), WINDOW ** 2, color=c, lw=2)
            total[b * N:b * N + 2 * N] += WINDOW ** 2
        top.plot(XPOS[N:N + L], total[N:N + L], color=INK, lw=3)
        top.text(L / 2, 1.08, "sum = 1 everywhere inside the signal", ha="center", color=INK)
        top.set_title("window² of each block")
    else:
        sig_axis(top, padded)
        plot_sig(top, padded)
        top.set_title("signal" + (" (grey = zero padding)" if padded else ""))
        for b in range(upto + 1):
            xs = block_x(b)
            current = b == upto
            top.axvspan(xs[0] - 0.5, xs[-1] + 0.5, ymin=0.02 + 0.03 * (b % 2), ymax=0.98 - 0.03 * (b % 2),
                        color=WIN if current else FAINT, alpha=0.5 if current else 0.6, zorder=0)
            if current:
                top.plot(xs, WINDOW * LY_LIM * 0.85, "--", color=ORANGE, lw=2)
                top.text(xs.mean(), LY_LIM * 0.9, f"block {b}: 2N = {2 * N} samples",
                         ha="center", va="bottom", color=ORANGE, fontsize=13)

    w = 0.9 / NB
    for b in range(NB):
        ax = fig.add_axes([0.06 + b * w, 0.07, w - 0.02, 0.27])
        ax.set_ylim(-LY_LIM, LY_LIM)
        ax.set_xticks([])
        ax.axhline(0, color=FAINT, lw=1)
        ax.set_title(f"block {b}")
        if b <= upto:
            ax.plot(N2, WBLOCKS[b], "-o", color=ORANGE if b == upto else BLUE, ms=3, lw=1.5)
            ax.plot(N2, WINDOW * LY_LIM * 0.85, ":", color=GREY, lw=1)
    if lines:
        panel(fig, lines, rect=(0.73, 0.47, 0.25, 0.36))
    deck.save(fig)


def lossy_encode_lapping():
    deck = Deck("3_lossy_encode_1_lapping", "Lossy encode, step 1: overlapping blocks")
    lap_frame(deck, f"{L} samples; hop_length N = {N}", -1, padded=False,
              lines=[f"hop_length N = {N}", f"block length = 2N = {2 * N}"])
    lap_frame(deck, "pad N zeros at the front (and enough at the back) so every sample sits in two blocks", -1,
              lines=[f"padded length = {len(XP)}", f"blocks = {NB}"])
    for b in range(NB):
        lap_frame(deck, f"block {b} starts {b}·N = {b * N} samples in and is tapered by a sine window", b,
                  lines=[f"block {b} covers", f"  x = {n(block_x(b)[0])} … {n(block_x(b)[-1])}",
                         "", "block · window", "  → fades to 0", "    at both ends"])
    lap_frame(deck, "neighbouring windows overlap by half; their squares add to exactly 1", NB - 1,
              windows_only=True, lines=["w[n]² + w[n+N]² = 1", "",
                                        "this is what lets the", "decoder undo the overlap"])


# ---------- part 2: MDCT ----------

def mdct_frame(deck, subtitle, k=None, done=-1, lines=(), labels=False):
    fig = deck.fig(subtitle)
    gs = fig.add_gridspec(3, 1, left=0.06, right=0.68, top=0.83, bottom=0.07, hspace=0.55)
    a_blk, a_cos, a_bar = (fig.add_subplot(gs[i]) for i in range(3))
    seg = WBLOCKS[SHOW_B]
    a_blk.set_ylim(-LY_LIM, LY_LIM)
    a_blk.axhline(0, color=FAINT, lw=1)
    a_blk.plot(N2, seg, "-o", color=BLUE, ms=4)
    a_blk.set_title(f"block {SHOW_B} (windowed), n = 0 … {2 * N - 1}")
    a_cos.set_ylim(-1.3, 1.3)
    a_cos.axhline(0, color=FAINT, lw=1)
    a_cos.set_title("cosine k" if k is None else f"cosine k = {k}:  {k + 0.5} cycles across the block")
    if k is not None:
        fine = np.linspace(0, 2 * N - 1, 400)
        a_cos.plot(fine, np.cos(np.pi / N * (fine + 0.5 + N / 2) * (k + 0.5)), color=ORANGE, lw=2)
        a_cos.plot(N2, BASIS[k], "o", color=ORANGE, ms=4)
        prod = seg * BASIS[k] / np.abs(seg).max()
        a_cos.bar(N2, prod, color=[GREEN if v >= 0 else RED for v in prod], alpha=0.4, width=0.8)
    for a in (a_blk, a_cos):
        a.set_xlim(-1, 2 * N)
    a_bar.set_xlim(-0.7, N - 0.3)
    a_bar.set_ylim(-C_LIM, C_LIM)
    a_bar.set_xticks(KK)
    a_bar.axhline(0, color=FAINT, lw=1)
    a_bar.set_title("coefficients X[k]")
    c = COEF[SHOW_B]
    upto = N - 1 if done == "all" else done
    colors = [ORANGE if j == k else BLUE for j in KK]
    a_bar.bar(KK[:upto + 1], c[:upto + 1], color=colors[:upto + 1], width=0.7)
    if labels:
        for j in KK:
            a_bar.annotate(n(round(c[j])), (j, c[j]), xytext=(0, 4 if c[j] >= 0 else -4),
                           textcoords="offset points", ha="center",
                           va="bottom" if c[j] >= 0 else "top", fontsize=11, color=INK)
    panel(fig, list(lines))
    deck.save(fig)


def lossy_encode_mdct():
    deck = Deck("4_lossy_encode_2_mdct", "Lossy encode, step 2: MDCT, a block as a sum of cosines")
    mdct_frame(deck, f"take one windowed block of {2 * N} samples",
               lines=["question:", "how much of each", "cosine is in here?"])
    for k in range(4):
        x = COEF[SHOW_B, k]
        mdct_frame(deck, f"multiply sample-by-sample with cosine {k} and add it all up",
                   k=k, done=k,
                   lines=[f"X[{k}] = Σ block[n]·cos_{k}[n]", f"     = {n(x, '{:.1f}')}", "",
                          "shaded: block × cosine", "green +, red −", "", "sum of the shading = X[k]"])
    mdct_frame(deck, "repeat for every k: the block becomes N coefficients", done="all", labels=True,
               lines=[f"{2 * N} samples in", f"{N} coefficients out", "",
                      "big |X[k]| = lots of", "that cosine", "",
                      "the half-overlap", "supplies the rest"])


# ---------- part 3: quantization ----------

def bars_with_grid(ax, values, color=BLUE, grid=True, title="coefficients X[k]", alpha=1.0):
    ax.set_xlim(-0.7, N - 0.3)
    ax.set_ylim(-C_LIM, C_LIM)
    ax.set_xticks(KK)
    ax.axhline(0, color=FAINT, lw=1)
    ax.set_title(title)
    if grid:
        for m in range(-int(C_LIM // Q) - 1, int(C_LIM // Q) + 2):
            ax.axhline(m * Q, color=GREY, lw=0.8, ls=":", zorder=0)
    ax.bar(KK, values, color=color, width=0.7, alpha=alpha)


def q_table(ax, title):
    lim = np.abs(QCOEF).max()
    ax.imshow(QCOEF, cmap="RdBu_r", vmin=-lim * 1.6, vmax=lim * 1.6, aspect="auto")
    for b in range(NB):
        for k in KK:
            v = QCOEF[b, k]
            ax.text(k, b, n(v), ha="center", va="center", fontsize=13,
                    color=GREY if v == 0 else INK, weight="normal" if v == 0 else "bold")
    ax.set_xticks(KK)
    ax.set_yticks(range(NB), [f"block {b}" for b in range(NB)])
    ax.set_xlabel("k")
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)


def lossy_encode_quant():
    deck = Deck("5_lossy_encode_3_quantize", "Lossy encode, step 3: quantization")
    c = COEF[SHOW_B]
    big = int(np.argmax(np.abs(c)))
    small = 2

    def two_axes(fig):
        gs = fig.add_gridspec(2, 1, left=0.06, right=0.66, top=0.83, bottom=0.07, hspace=0.4)
        return fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    fig = deck.fig(f"block {SHOW_B}'s coefficients are real numbers")
    a, _b = two_axes(fig)
    _b.remove()
    bars_with_grid(a, c, grid=False)
    panel(fig, [f"X[{big}] = {n(c[big], '{:.1f}')}", f"X[{small}] = {n(c[small], '{:.1f}')}", "",
                "floats are expensive", "and over-precise"])
    deck.save(fig)

    fig = deck.fig(f"quant_step Q = {Q}: only multiples of Q are allowed")
    a, _b = two_axes(fig)
    _b.remove()
    bars_with_grid(a, c)
    panel(fig, [f"quant_step Q = {Q}", "", "bigger Q →", "  coarser grid", "  smaller file", "  more error"])
    deck.save(fig)

    fig = deck.fig("divide by Q and round: each coefficient snaps to a small integer")
    a, b2 = two_axes(fig)
    bars_with_grid(a, c, alpha=0.35)
    a.plot(KK, QCOEF[SHOW_B] * Q, "D", color=ORANGE, ms=8, mfc="white", mew=2)
    b2.set_xlim(-0.7, N - 0.3)
    b2.set_xticks(KK)
    qs = QCOEF[SHOW_B]
    qlim = max(3, np.abs(qs).max()) * 1.5
    b2.set_ylim(-qlim, qlim)
    b2.axhline(0, color=FAINT, lw=1)
    b2.set_title("q[k] = round(X[k] / Q)   (stored)")
    stems(b2, KK, qs, ORANGE)
    panel(fig, [f"X[{big}] / Q = {n(c[big], '{:.1f}')} / {Q}", f"       = {n(c[big] / Q, '{:.2f}')}",
                f"       → {n(qs[big])}", "",
                f"X[{small}] / Q = {n(c[small] / Q, '{:.2f}')}", f"       → {n(qs[small])}", "",
                f"zeros: {int((qs == 0).sum())} of {N}"])
    deck.save(fig)

    fig = deck.fig("every block quantized is mostly zeros, which DEFLATE shrinks to almost nothing")
    ax = fig.add_axes([0.08, 0.1, 0.6, 0.7])
    q_table(ax, "q, all blocks")
    panel(fig, [f"zeros: {int((QCOEF == 0).sum())} of {QCOEF.size}", "",
                "stored:", f"  prefix: hop={N}, Q={Q}", "  q as int32", "  → compress()"])
    deck.save(fig)


# ---------- decode: dequantize ----------

def lossy_decode_dequant():
    deck = Deck("6_lossy_decode_1_dequantize", "Lossy decode, step 1: dequantize")
    fig = deck.fig("start from the stored integers")
    ax = fig.add_axes([0.08, 0.1, 0.6, 0.7])
    q_table(ax, "q, all blocks")
    panel(fig, ["read prefix:", f"  hop_length = {N}", f"  quant_step = {Q}"])
    deck.save(fig)

    c, d = COEF[SHOW_B], DEQ[SHOW_B]
    err = d - c
    fig = deck.fig("multiply by Q: we get the grid values back, not the originals")
    gs = fig.add_gridspec(2, 1, left=0.06, right=0.66, top=0.83, bottom=0.07, hspace=0.4)
    a, e = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    bars_with_grid(a, d, color=ORANGE, title="X̂[k] = q[k]·Q   (outline: original X[k])")
    a.bar(KK, c, width=0.7, fill=False, edgecolor=INK, lw=1.5)
    e.set_xlim(-0.7, N - 0.3)
    e.set_xticks(KK)
    e.set_ylim(-Q * 0.75, Q * 0.75)
    e.axhline(0, color=FAINT, lw=1)
    for s in (Q / 2, -Q / 2):
        e.axhline(s, color=GREY, ls=":", lw=1)
    e.set_title("error X̂ − X   (always within ±Q/2)")
    e.bar(KK, err, color=RED, width=0.7)
    panel(fig, [f"max |error| = {n(np.abs(err).max(), '{:.1f}')}", f"limit Q/2   = {Q / 2:g}", "",
                "this rounding is the", "only lossy step"])
    deck.save(fig)


# ---------- decode: IMDCT as a sum of cosines ----------

def lossy_decode_imdct():
    deck = Deck("7_lossy_decode_2_imdct", "Lossy decode, step 2: inverse MDCT, add up the cosines")
    d = DEQ[SHOW_B]
    order = [int(k) for k in np.argsort(-np.abs(d)) if d[k] != 0]
    target = YSEG[SHOW_B]
    lim = max(np.abs(target).max(), LY_LIM) * 1.15

    def frame(subtitle, terms, cur=None, lines=(), compare=False):
        fig = deck.fig(subtitle)
        gs = fig.add_gridspec(2, 1, left=0.06, right=0.68, top=0.83, bottom=0.07, hspace=0.4)
        a, s = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        for ax in (a, s):
            ax.set_xlim(-1, 2 * N)
            ax.set_ylim(-lim, lim)
            ax.axhline(0, color=FAINT, lw=1)
        a.set_title("current term: X̂[k] · cos_k · window · 2/N")
        if cur is not None:
            term = (2 / N) * d[cur] * BASIS[cur] * WINDOW
            a.plot(N2, term, "-o", color=ORANGE, ms=4)
        total = sum(((2 / N) * d[k] * BASIS[k] * WINDOW for k in terms), np.zeros(2 * N))
        s.set_title(f"running sum ({len(terms)} of {len(order)} non-zero terms)")
        s.plot(N2, target, color=GREY, lw=6, alpha=0.4, label="full IMDCT")
        if compare:
            s.plot(N2, WBLOCKS[SHOW_B] * WINDOW, "--", color=INK, lw=1.5, label="original block · window")
        s.plot(N2, total, "-o", color=GREEN, ms=4, label="sum so far")
        s.legend(loc="lower right", fontsize=11, frameon=False)
        panel(fig, list(lines))
        deck.save(fig)

    frame(f"block {SHOW_B}: each coefficient says how much of one cosine to draw", [],
          lines=["zeros contribute nothing:", f"{len(order)} terms to add"])
    for j, k in enumerate(order):
        frame(f"add cosine k = {k}, scaled by X̂[{k}] = {n(int(d[k]))}", order[:j + 1], cur=k,
              lines=[f"k = {k}", f"q = {n(QCOEF[SHOW_B, k])}", f"X̂ = {n(int(d[k]))}", "",
                     "largest terms first:", "the shape appears fast"])
    frame("the sum is close to the block, but not equal: the halves carry a mirrored 'alias'",
          order, compare=True,
          lines=["IMDCT ≠ original block", "", "time-domain aliasing:", "a flipped copy folded",
                 "into each half", "", "the overlap cancels it", "→ next step"])


# ---------- decode: overlap-add ----------

def lossy_decode_ola():
    deck = Deck("8_lossy_decode_3_overlap_add", "Lossy decode, step 3: overlap-add the blocks")

    def frame(subtitle, upto, lines=(), final=False):
        fig = deck.fig(subtitle)
        gs = fig.add_gridspec(2, 1, left=0.06, right=0.68, top=0.83, bottom=0.07, hspace=0.4)
        a, s = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        sig_axis(a)
        sig_axis(s)
        a.set_title("each block's IMDCT output, placed at its offset")
        for b in range(upto + 1):
            a.plot(block_x(b), YSEG[b], "-", color=ORANGE if b == upto and not final else
                   (PURPLE if b % 2 else BLUE), lw=2, alpha=1 if b == upto else 0.5)
        total = np.zeros(len(XP))
        for b in range(upto + 1):
            total[b * N:b * N + 2 * N] += YSEG[b]
        plot_sig(s, padded=False, color=GREY, alpha=0.45)
        good_end = (upto + 1) * N - N  # samples finished once both overlapping blocks are in
        s.plot(XPOS[:good_end + N], total[:good_end + N], "-", color=GREEN, lw=2)
        if 0 < good_end and not final:
            s.axvspan(XPOS[0] - 1, XPOS[good_end] - 0.5, color="#c6f6d5", alpha=0.5, zorder=0)
        s.set_title("running sum (grey: original; green band: both blocks present, alias cancelled)")
        panel(fig, list(lines))
        deck.save(fig)

    for b in range(NB):
        frame(f"add block {b}" + ("" if b == 0 else f": it cancels block {b - 1}'s alias where they overlap"),
              b, lines=[f"block {b} spans", f"  x = {n(block_x(b)[0])} … {n(block_x(b)[-1])}", "",
                        "each sample = sum of", "two block halves"])
    err = RECON - LY_SIG
    frame("drop the padding and round to integers: close, but not identical", NB - 1, final=True,
          lines=[f"max |error| = {n(int(np.abs(err).max()))}",
                 f"rms error   = {np.sqrt(np.mean(err ** 2)):.1f}", f"signal peak = {int(np.abs(LY_SIG).max())}",
                 "", "all error comes from", "quantization; MDCT +", "overlap-add alone is exact"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    for make in (lossless_encode, lossless_decode, lossy_encode_lapping, lossy_encode_mdct,
                 lossy_encode_quant, lossy_decode_dequant, lossy_decode_imdct, lossy_decode_ola):
        make()
    print(f"frames written to {OUT}")
