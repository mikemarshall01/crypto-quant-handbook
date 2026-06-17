# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# *Educational notes, tidied and shared freely. Illustrative, not production.*
#
# # Module 31: Sequence and deep learning for markets
#
# **This is the module where we point neural networks at market data, and the honest headline is that they win far less often than the textbooks imply.** Deep learning transformed vision and language because those domains have enormous, clean datasets with a high signal-to-noise ratio. Markets are the opposite. They have a punishing noise floor, regimes that shift the rules underfoot, and a few thousand daily observations where a vision team would have millions of images. The craft here is not "make the network bigger". It is knowing *when* the extra machinery earns its keep, *how* to wire it so it never peeks at the future, and *why* a one-parameter autoregression is so hard to beat.
#
# This module sits in Part IV, after the supervised-ML pipeline (Module 12) and the clustering and sequence-distance methods (Module 13). It assumes you are comfortable with four things: leakage and point-in-time discipline; walk-forward evaluation; the difference between fitting and forecasting; and reading a Sharpe ratio with suspicion. If those are not second nature yet, read Modules 12 and 19 first.
#
# Each section follows the same pattern: a non-financial picture first, then a synthetic demonstration with a known answer, then real data, then interpretation. Short **Key takeaway** callouts mark the lines worth remembering. **What to look for** callouts name the figures, values and thresholds that matter, with a sense of what good, bad and borderline look like.
#
# **What we will cover**
#
# 1. Section 31.1: MLPs, LSTMs and TCNs for financial sequences (and why an AR(1) often wins). The vanishing-gradient problem, gating, causal padding, and the data requirements that deep learning quietly assumes.
# 2. Section 31.2: Self-attention and the Temporal Fusion Transformer for multi-horizon volatility forecasting, including quantile outputs and reading an attention map.
# 3. Section 31.3: Graph neural networks for on-chain entity classification, built from a toy message-passing layer so the mechanism is fully visible.
# 4. A fuller treatment of look-ahead, leakage and causal padding (the failure mode that is unique and severe for sequence models).
# 5. Further reading and resources.
#
# > **Data:** Binance public hourly klines and perpetual funding (free, no key). Small fixture Parquets are committed under ``data/`` (``31_btc_1h.parquet``, ``31_btc_funding_8h.parquet``) so the notebook runs offline; a synthetic fallback stands in if even those are missing. The on-chain graph is a labelled synthetic transaction network, because a live public-RPC crawl is too slow and fragile to sit inside a teaching notebook; the real RPC path is described in full.
# >
# > **Compute:** everything is tiny by design (a few epochs, small tensors) so the whole module trains on a laptop CPU in minutes. We prefer PyTorch if it is importable and **degrade gracefully** to scikit-learn and hand-rolled numpy if it is not, so the notebook always executes.
# >
# > Nothing here is investment advice. It is an educational walkthrough, with the weaknesses of each method stated as plainly as its strengths.
#

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings, math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA   = Path.cwd().parent / "data";   DATA.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight")
    return fig

# Multi-panel helpers (house rule: one short title per panel, shared context in suptitle)
def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=11)

def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ### Do we have PyTorch? The graceful-degradation switch
#
# **A teaching notebook must run for everyone, so the very first thing we do is detect whether PyTorch is installed and set a flag.** If it is, we use small CPU PyTorch models. If it is not, we fall back to scikit-learn's `MLPRegressor`/`MLPClassifier` and a tiny numpy stand-in for the recurrent and graph models. The *lessons* are identical either way; only the engine under the bonnet changes. We print which path we are on so the output is unambiguous.

# %%
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
    torch.manual_seed(0)
    # Keep CPU threading modest so the notebook is reproducible and polite.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"PyTorch {torch.__version__} available -> using small CPU neural nets.")
except Exception as exc:                       # pragma: no cover - environment dependent
    HAS_TORCH = False
    print(f"PyTorch not importable ({exc}); degrading to sklearn + numpy stand-ins.")

from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

RNG = np.random.default_rng(0)

# %% [markdown]
# ## Section 31.1: MLPs, LSTMs and TCNs (and why an AR(1) often wins)
#
# **The single most useful habit in applied financial deep learning is to build the dumb baseline first and make the network beat it honestly.** This section introduces three families of model and pits them against an autoregression of order one, AR(1), which predicts tomorrow's value as a scaled version of today's. On most market series the AR(1) is shockingly hard to beat, and understanding *why* is more valuable than any architecture.
#
# Three terms, defined on first use:
#
# - **MLP (multilayer perceptron).** The plain feed-forward neural network: stacked layers of weighted sums passed through a non-linear "squashing" function. It treats each input as an unordered bag of numbers; it has no built-in notion of time.
# - **RNN / LSTM (recurrent neural network / long short-term memory).** A network that reads a sequence one step at a time, carrying a hidden "memory" vector forward. The LSTM is the famous variant that adds *gates* to control what the memory keeps and forgets. The gates fix the vanishing-gradient problem (defined below) that cripples a plain RNN on long sequences.
# - **TCN (temporal convolutional network).** A stack of one-dimensional convolutions (sliding weighted windows) made *causal*: each output depends only on the present and past, never the future. *Dilation* (gaps between the window taps) lets a shallow stack see a long way back cheaply.

# %% [markdown]
# ### Three ways to remember a conversation
#
# Imagine following a long conversation and being asked, at each moment, to guess the next word. An **MLP** is like someone given only the last five words on cue cards, in no particular order: a little local context, but no thread. An **LSTM** is like an attentive listener who carries a running gist of the whole conversation, updating it word by word, deciding what is worth remembering (the topic) and what to drop (a filler word). A **TCN** is like a speed-reader who glances at a fixed window of recent words through a magnifying glass, but with a trick: every other word, then every fourth, then every eighth, so one glance reaches far back without reading everything.
#
# And the **AR(1) baseline** is the cynic who shrugs and says "the next word will be a bit like the last one". On a noisy enough conversation the cynic is hard to beat: there genuinely is not much structure to exploit, and the cynic never overfits.

# %% [markdown]
# ### The vanishing-gradient problem, in one synthetic picture
#
# **Why do we need the LSTM's gates at all?** Because a plain recurrent network learns by multiplying many small numbers together as it traces error back through time, and a product of many numbers below one shrinks towards zero. The network's memory of the distant past *vanishes* before it can learn from it. This is the **vanishing-gradient problem**, and it is why naive RNNs cannot learn long-range dependencies.
#
# We do not need a neural network to *see* the effect; we can show the raw mechanism. A recurrent network's sensitivity to an input `k` steps ago scales roughly like the recurrent weight raised to the power `k`. Below we plot that decay for a few weight values. The lesson is purely arithmetic and known by construction.

# %%
# --- SYNTHETIC: gradient magnitude vs how far back in time (illustrative) -----
steps = np.arange(0, 40)
fig, ax = plt.subplots(figsize=(8, 4.5))
for w, c, lbl in [(0.7, PALETTE["red"], "weight 0.7 (vanishes fast)"),
                  (0.9, PALETTE["amber"], "weight 0.9 (vanishes)"),
                  (1.0, PALETTE["green"], "weight 1.0 (LSTM-like gate keeps it)")]:
    ax.plot(steps, w ** steps, color=c, linewidth=1.8, label=lbl)
ax.axhline(0.01, color=PALETTE["grey"], linestyle="--", linewidth=1)
ax.annotate("below here, effectively no learning signal",
            xy=(25, 0.01), xytext=(18, 0.08), fontsize=9, color=PALETTE["grey"])
titled(ax, "Why a plain RNN forgets: the gradient decays geometrically",
       "Sensitivity to an input k steps back, for three recurrent weights. The LSTM's gate "
       "holds a near-1 path open.")
ax.set_xlabel("Steps back in time (k)"); ax.set_ylabel("Relative gradient magnitude")
ax.set_yscale("log"); ax.legend()
save(fig, "31_vanishing_gradient.png"); plt.show()

half_at_09 = np.log(0.5) / np.log(0.9)
print(f"With recurrent weight 0.9, the learning signal halves every "
      f"{half_at_09:.1f} steps and is ~1% after {np.log(0.01)/np.log(0.9):.0f} steps.")

# %% [markdown]
# **The weight-0.7 signal is gone in twelve steps; only the weight-1.0 path survives.** With a recurrent weight of 0.7 the signal is gone within a dozen steps; even at 0.9 it is effectively zero after roughly forty-four. Only the weight-1.0 path stays alive. The LSTM's *cell state* is engineered to behave like that weight-1.0 path by default: a near-uninterrupted conduit along which gradients flow without shrinking, with gates that *selectively* let new information in or push old information out. That is the whole idea behind "long short-term memory" -- a long-lived memory that the network learns to edit, rather than one that decays on its own.
#
# > **Key takeaway.** A plain RNN cannot learn long-range dependence because gradients decay geometrically with distance. The LSTM's gated cell state opens a near-constant path through time, which is why it, and not the vanilla RNN, became the workhorse.

# %% [markdown]
# ### LSTM gate equations
#
# Think of the cell state $\mathbf{c}_t$ as a conveyor belt running horizontally through time. The three gates -- forget, input and output -- are levers that let information onto, or off, that belt. **The LSTM's solution to the vanishing-gradient problem is four coupled equations per time step, each producing a vector the same size as the hidden state.**
#
# $$f_t = \sigma\!\left(W_f \mathbf{x}_t + U_f \mathbf{h}_{t-1} + \mathbf{b}_f\right)$$
# $$i_t = \sigma\!\left(W_i \mathbf{x}_t + U_i \mathbf{h}_{t-1} + \mathbf{b}_i\right)$$
# $$\tilde{\mathbf{c}}_t = \tanh\!\left(W_c \mathbf{x}_t + U_c \mathbf{h}_{t-1} + \mathbf{b}_c\right)$$
# $$\mathbf{c}_t = f_t \odot \mathbf{c}_{t-1} + i_t \odot \tilde{\mathbf{c}}_t$$
# $$o_t = \sigma\!\left(W_o \mathbf{x}_t + U_o \mathbf{h}_{t-1} + \mathbf{b}_o\right)$$
# $$\mathbf{h}_t = o_t \odot \tanh(\mathbf{c}_t)$$
#
# Every symbol:
#
# - $\mathbf{x}_t$: the input vector at time $t$.
# - $\mathbf{h}_{t-1}$: the hidden state (short-term memory) from the previous step.
# - $\mathbf{c}_{t-1}$: the cell state (long-term memory conveyor belt) from the previous step.
# - $f_t \in (0,1)^H$: the **forget gate** -- how much of last step's cell state to keep. Near 1 = remember everything; near 0 = wipe the memory.
# - $i_t \in (0,1)^H$: the **input gate** -- which elements of the candidate cell update $\tilde{\mathbf{c}}_t$ to write in.
# - $\tilde{\mathbf{c}}_t \in (-1,1)^H$: the **candidate cell update** -- the new content to potentially add.
# - $\mathbf{c}_t$: updated cell state; a weighted blend of old memory and new candidate.
# - $o_t \in (0,1)^H$: the **output gate** -- how much of the cell state to expose as the hidden state.
# - $\mathbf{h}_t$: the new hidden state, what the next step sees and what the network reads out.
# - $W_*, U_*, \mathbf{b}_*$: learned weight matrices and biases.
# - $\sigma$: the sigmoid function, $\sigma(z) = 1/(1+e^{-z})$, squashing to $(0,1)$.
# - $\odot$: element-wise (Hadamard) multiplication.
# - $H$: the hidden-state dimension, a hyperparameter.
#
# The key insight is the cell-state update term $f_t \odot \mathbf{c}_{t-1}$. If $f_t \approx 1$ (forget gate open), old memory flows through unchanged, so gradients can travel back through time without shrinking. The network learns *when* to forget and *when* to remember, rather than always decaying.

# %%
# --- LSTM cell diagram in matplotlib (concept illustration) -------------------
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_axis_off()

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

def box(ax, x, y, w, h, color, label, fontsize=9):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
                                boxstyle="round,pad=0.05", fc=color, ec=PALETTE["ink"],
                                linewidth=1.2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", zorder=4, color="white")

def arr(ax, x0, y0, x1, y1, color=PALETTE["ink"], lw=1.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=2)

def circ(ax, x, y, r, color, label, fontsize=8.5):
    ax.add_patch(Circle((x, y), r, fc=color, ec=PALETTE["ink"], linewidth=1.2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", zorder=4, color="white")

# Cell state highway (top, horizontal)
ax.annotate("", xy=(9.5, 4.8), xytext=(0.5, 4.8),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["amber"], lw=2.5), zorder=2)
ax.text(5, 5.2, r"Cell state  $\mathbf{c}_t$  (the conveyor belt)",
        ha="center", va="center", fontsize=10, color=PALETTE["amber"], fontweight="bold")

# Hidden state highway (bottom)
ax.annotate("", xy=(9.5, 1.2), xytext=(0.5, 1.2),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=2.0), zorder=2)
ax.text(5, 0.55, r"Hidden state  $\mathbf{h}_t$",
        ha="center", va="center", fontsize=10, color=PALETTE["blue"], fontweight="bold")

# Forget gate
box(ax, 2.0, 3.2, 0.9, 0.55, PALETTE["red"], r"$f_t$")
ax.text(2.0, 2.6, "forget\ngate", ha="center", va="top", fontsize=8, color=PALETTE["red"])
arr(ax, 2.0, 3.2, 2.0, 4.55)  # up to cell-state multiply
circ(ax, 2.0, 4.8, 0.22, PALETTE["red"], "×", fontsize=10)  # multiply on highway

# Input gate + candidate
box(ax, 4.2, 3.2, 0.9, 0.55, PALETTE["green"], r"$i_t$")
ax.text(4.2, 2.6, "input\ngate", ha="center", va="top", fontsize=8, color=PALETTE["green"])
box(ax, 5.8, 3.2, 1.0, 0.55, PALETTE["teal"], r"$\tilde{\mathbf{c}}_t$")
ax.text(5.8, 2.6, "candidate\ncell", ha="center", va="top", fontsize=8, color=PALETTE["teal"])
# multiply i_t * c_tilde, then add to highway
circ(ax, 5.0, 2.1, 0.22, PALETTE["green"], "×", fontsize=10)
arr(ax, 4.2, 2.93, 4.6, 2.2)
arr(ax, 5.8, 2.93, 5.4, 2.2)
arr(ax, 5.0, 2.32, 5.0, 4.58)
circ(ax, 5.0, 4.8, 0.22, PALETTE["teal"], "+", fontsize=10)

# Output gate
box(ax, 7.5, 3.2, 0.9, 0.55, PALETTE["blue"], r"$o_t$")
ax.text(7.5, 2.6, "output\ngate", ha="center", va="top", fontsize=8, color=PALETTE["blue"])
# tanh of cell state, then multiply by output gate -> h_t
circ(ax, 7.5, 4.8, 0.22, PALETTE["amber"], "tanh", fontsize=6.5)
arr(ax, 7.5, 4.58, 7.5, 3.47)  # cell->tanh->output gate multiply
circ(ax, 7.5, 1.8, 0.22, PALETTE["blue"], "×", fontsize=10)
arr(ax, 7.5, 2.93, 7.5, 2.02)  # output gate down
arr(ax, 7.5, 4.58, 7.5, 2.15)  # tanh to multiply
arr(ax, 7.5, 1.58, 7.5, 1.2)   # -> hidden state

# Input arrows (x_t and h_{t-1})
ax.text(0.5, 3.2, r"$\mathbf{x}_t$", fontsize=11, ha="center", va="center",
        color=PALETTE["ink"])
for gx in [2.0, 4.2, 5.8, 7.5]:
    arr(ax, 1.0, 3.2, gx - 0.45, 3.2, color=PALETTE["ink"], lw=1.0)
ax.text(5.0, 0.55, "", ha="center")

titled(ax, "LSTM cell: three gates control the cell-state conveyor belt",
       "Forget gate (red) selectively erases; input gate (green) + candidate (teal) write new info; "
       "output gate (blue) exposes the result.")
save(fig, "31_lstm_cell.png"); plt.show()
print("LSTM cell diagram: forget gate erases old memory, input gate writes new memory,")
print("output gate controls what the hidden state exposes. Cell state is the gradient highway.")

# %% [markdown]
# ### Synthetic demonstration: who can learn a long-memory rule?
#
# **Before any market data, let us build a sequence task where memory genuinely matters, so we can watch each model succeed or fail on a problem with a known answer.** The task: predict a target that equals the input from exactly 10 steps ago, buried in noise. An MLP fed the last 3 steps *cannot* solve this, because the answer is not in its window. A model with a longer reach can. This isolates "ability to use the past" from everything else.

# %%
# --- SYNTHETIC: a delayed-copy task (illustrative) ----------------------------
def make_delay_task(n=1500, delay=10, noise=0.3, seed=1):
    r = np.random.default_rng(seed)
    x = r.normal(0, 1, n)
    y = np.roll(x, delay) + r.normal(0, noise, n)     # target = input 'delay' steps ago
    y[:delay] = 0.0
    return x.astype("float32"), y.astype("float32")

x_seq, y_seq = make_delay_task()
SPLIT = 1000
print(f"Delayed-copy task: target = input 10 steps ago + noise. "
      f"{SPLIT} train, {len(x_seq) - SPLIT} test points.")

# Build short-window (3-lag) tabular features for the MLP and the linear baseline.
def windowed(x, win):
    rows = np.stack([np.roll(x, k) for k in range(win)], axis=1)
    rows[:win] = 0.0
    return rows.astype("float32")

WIN_SHORT = 3
Xs = windowed(x_seq, WIN_SHORT)
Xtr, Xte = Xs[:SPLIT], Xs[SPLIT:]
ytr, yte = y_seq[:SPLIT], y_seq[SPLIT:]

# Short-window MLP (it physically cannot see 10 steps back).
mlp_short = MLPRegressor(hidden_layer_sizes=(16,), max_iter=400, random_state=0)
mlp_short.fit(Xtr, ytr)
pred_short = mlp_short.predict(Xte)

# Long-window MLP (window long enough to contain the answer): the fair comparison.
WIN_LONG = 12
Xl = windowed(x_seq, WIN_LONG)
mlp_long = MLPRegressor(hidden_layer_sizes=(16,), max_iter=400, random_state=0)
mlp_long.fit(Xl[:SPLIT], ytr)
pred_long = mlp_long.predict(Xl[SPLIT:])

def r2(y, p):
    ss_res = np.sum((y - p) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
    return 1 - ss_res / ss_tot

print(f"Short-window MLP (3 lags) test R^2 : {r2(yte, pred_short):+.3f}  (cannot see step -10)")
print(f"Long-window  MLP (12 lags) test R^2: {r2(yte, pred_long):+.3f}  (the answer is in view)")

# %% [markdown]
# Now an LSTM that reads the raw sequence one step at a time. If PyTorch is present we train a genuine tiny LSTM. If not, we use a compact numpy *echo-state* stand-in: a fixed random recurrent reservoir whose readout we fit by least squares. It carries memory across steps and so can also solve the delayed-copy task. Either way the point is the same: a recurrent memory beats a too-short window.

# %%
# --- SYNTHETIC: recurrent model on the delayed-copy task ----------------------
def make_lstm_windows(x, y, look_back, split):
    """Sliding sequences of length look_back, target = y at the window's last step."""
    seqs, tars = [], []
    for t in range(look_back, len(x)):
        seqs.append(x[t - look_back:t])
        tars.append(y[t])
    seqs = np.array(seqs, dtype="float32")[:, :, None]   # (samples, time, 1 feature)
    tars = np.array(tars, dtype="float32")
    cut = split - look_back
    return seqs[:cut], tars[:cut], seqs[cut:], tars[cut:]

LOOK_BACK = 16
sXtr, syt, sXte, syte = make_lstm_windows(x_seq, y_seq, LOOK_BACK, SPLIT)

if HAS_TORCH:
    class TinyLSTM(nn.Module):
        def __init__(self, hidden=16):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)   # read the last step's hidden state

    model = TinyLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    lossf = nn.MSELoss()
    Xt = torch.tensor(sXtr); yt = torch.tensor(syt)
    for epoch in range(200):                     # 200 epochs so the LSTM converges fully
        opt.zero_grad()
        loss = lossf(model(Xt), yt)
        loss.backward(); opt.step()
    with torch.no_grad():
        pred_rnn = model(torch.tensor(sXte)).numpy()
    rnn_name = "PyTorch LSTM"
else:
    # numpy echo-state reservoir: fixed random recurrence, fit only the linear readout.
    H = 40
    Win = RNG.normal(0, 0.5, (H, 1)); Wrec = RNG.normal(0, 1, (H, H))
    Wrec *= 0.9 / np.max(np.abs(np.linalg.eigvals(Wrec)))     # scale spectral radius < 1
    def reservoir_states(seqs):
        S = np.zeros((len(seqs), H))
        for i, s in enumerate(seqs):
            h = np.zeros(H)
            for val in s[:, 0]:
                h = np.tanh(Win[:, 0] * val + Wrec @ h)
            S[i] = h
        return S
    Str = reservoir_states(sXtr); Ste = reservoir_states(sXte)
    readout = LinearRegression().fit(Str, syt)
    pred_rnn = readout.predict(Ste)
    rnn_name = "numpy echo-state RNN"

print(f"{rnn_name} on delayed-copy, test R^2: {r2(syte, pred_rnn):+.3f}  "
      f"(reads the raw sequence; memory carries the answer forward)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
seg = slice(0, 120)
axes[0].plot(yte[seg], color=PALETTE["ink"], linewidth=1.4, label="truth")
axes[0].plot(pred_short[seg], color=PALETTE["red"], linewidth=1.1, label="3-lag MLP")
axes[0].legend(); panel(axes[0], f"Too-short window fails (R^2={r2(yte, pred_short):+.2f})")
axes[1].plot(syte[seg], color=PALETTE["ink"], linewidth=1.4, label="truth")
axes[1].plot(pred_rnn[seg], color=PALETTE["blue"], linewidth=1.1, label=rnn_name)
axes[1].legend(); panel(axes[1], f"Recurrent memory succeeds (R^2={r2(syte, pred_rnn):+.2f})")
for ax in axes: ax.set_xlabel("Test step")
gtitle(fig, "Memory matters: the delayed-copy task (synthetic data, illustrative)")
save(fig, "31_delay_task.png"); plt.show()

# %% [markdown]
# **Architecture cannot invent information the inputs do not contain.**
#
# The 3-lag MLP produces near-zero predictive R-squared: the information it needs is simply not in its input, so no amount of network capacity helps. The long-window MLP recovers the signal cleanly, because the answer (10 steps back) is now within its 12-lag window. The LSTM also recovers the signal; we train for 200 epochs here so it fully converges on this small task.
#
# With fewer epochs (say 40) the LSTM often only partially recovers the signal. It needs more gradient steps than the MLP to learn the same mapping from scratch, because the recurrent path has more parameters to tune. So LSTMs are more expressive but more training-hungry than window-based MLPs on short synthetic tasks. A recurrent or convolutional model earns its complexity only when there is genuine, exploitable structure across time that a short feature window would miss. The very next question is whether market returns are such a series. They are mostly not, which is why the AR(1) baseline is so stubborn.

# %% [markdown]
# ### Causal padding: the TCN's one non-negotiable detail
#
# **A temporal convolutional network slides a weighted window across the sequence, and the single most important wiring choice is that the window must look only backwards.** A standard ("same") convolution centres its window on the current step, so the output at time `t` mixes in values from `t+1`, `t+2`, and so on. On an image that is harmless. On a time series it is catastrophic: the model is shown the future. **Causal padding** fixes this by padding only the *left* (past) side of the sequence, so output `t` depends solely on inputs at or before `t`.
#
# We demonstrate the bug and the fix on a clean synthetic signal, with no learning at all -- just the convolution arithmetic, so the leakage is unmistakable.

# %%
# --- SYNTHETIC: a centred conv leaks the future; a causal conv does not --------
n = 60
spike = np.zeros(n); spike[30] = 1.0                # a single event at t=30
kernel = np.array([0.2, 0.3, 0.5])                  # a 3-tap smoother

# Centred (acausal) convolution: output at t uses t-1, t, t+1.
centred = np.convolve(spike, kernel, mode="same")
# Causal convolution: pad left only, output at t uses t-2, t-1, t.
padded = np.concatenate([np.zeros(len(kernel) - 1), spike])
causal = np.convolve(padded, kernel, mode="valid")

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.stem(np.arange(n), spike, linefmt=PALETTE["grey"], markerfmt=" ", basefmt=" ",
        label="event (a spike at t=30)")
ax.plot(centred, color=PALETTE["red"], linewidth=1.8, label="centred conv: RESPONDS at t=29 (future leak)")
ax.plot(causal, color=PALETTE["blue"], linewidth=1.8, label="causal conv: responds only from t=30")
ax.axvline(30, color=PALETTE["ink"], linestyle="--", linewidth=1)
titled(ax, "Causal padding: the difference between honest and leaking",
       "A 3-tap filter on a single spike. The centred filter reacts BEFORE the event; the causal one cannot.")
ax.set_xlabel("Time step"); ax.set_xlim(24, 36); ax.legend(loc="upper right")
save(fig, "31_causal_padding.png"); plt.show()

leak = centred[29]
print(f"Centred conv output at t=29 (one step BEFORE the event): {leak:.2f}  -> future leak")
print(f"Causal conv output at t=29:                               {causal[29]:.2f}  -> correctly zero")

# %% [markdown]
# The centred convolution lights up at t=29, one step *before* the spike at t=30, because its window reaches forward. The causal convolution stays flat until the event has actually happened. In a backtest the centred version would look like a brilliant predictor and would be pure leakage. Every off-the-shelf convolution defaults to the centred behaviour, so a TCN for time series must be built with explicit causal (left-only) padding. The same trap hides in `rolling(center=True)`, in two-sided filters, and in any feature that quietly references `t+1`. We give leakage its own fuller treatment at the end of the module.
#
# > **Key takeaway.** A TCN is only valid with causal padding. If you cannot point to the line of code that prevents output `t` from seeing input `t+1`, assume your model is cheating.

# %% [markdown]
# ### Dilation: how a TCN sees far back without reading everything
#
# **Dilation is the TCN's trick for expanding its receptive field exponentially.** Suppose you want to watch a 16-step window but only have a 3-tap filter. Without dilation you need 7 stacked convolutions, each reading 3 adjacent inputs. With dilation you double the gap between taps at each layer: layer 1 reads every step (dilation=1), layer 2 reads every other step (dilation=2), layer 3 reads every fourth step (dilation=4). Each layer covers twice the range of the one below, so three layers already reach 15 steps back -- the same as seven undilated layers. This is the canonical WaveNet stack, and it is why TCNs are shallow (fast to train) yet have long memory.
#
# The diagram below shows which input positions each output position can "see" for a 3-tap causal conv with dilations 1, 2 and 4 -- three layers stacked.

# %%
# --- CONCEPT CHART: dilated causal convolution receptive field ----------------
fig, axes = plt.subplots(1, 3, figsize=(12, 5.0), layout="constrained")

def draw_dilation_layer(ax, n_in, dilation, kernel=3, title="", input_positions=None):
    """Draw a single dilated causal conv layer showing which inputs feed each output."""
    ax.set_xlim(-0.5, n_in - 0.5); ax.set_ylim(-0.5, 1.5); ax.set_axis_off()
    ax.set_aspect("equal")
    # Input row (y=0)
    for i in range(n_in):
        color = PALETTE["blue"] if (input_positions is None or i in input_positions) \
                else PALETTE["grid"]
        ax.add_patch(plt.Circle((i, 0), 0.3, color=color, zorder=3))
        ax.text(i, 0, str(i), ha="center", va="center", fontsize=7,
                color="white" if (input_positions is None or i in input_positions)
                else PALETTE["grey"], zorder=4)
    # Output row (y=1): only the last valid output for a causal 3-tap kernel
    n_out = n_in
    out_col = PALETTE["amber"]
    ax.add_patch(plt.Circle((n_in - 1, 1), 0.3, color=out_col, zorder=3))
    ax.text(n_in - 1, 1, "out", ha="center", va="center", fontsize=6.5, color="white", zorder=4)
    # Draw connections: the output at position n_in-1 sees positions n_in-1, n_in-1-d, n_in-1-2d
    for k in range(kernel):
        src = (n_in - 1) - k * dilation
        if 0 <= src < n_in:
            ax.annotate("", xy=(n_in - 1, 0.7), xytext=(src, 0.3),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["amber"],
                                        lw=1.5, connectionstyle="arc3,rad=0.0"), zorder=2)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=6)

# Layer 1: dilation=1, 3-tap kernel, input positions 0..8
n = 9
draw_dilation_layer(axes[0], n, dilation=1, title=f"Layer 1  dilation=1\n(sees 3 steps)")
draw_dilation_layer(axes[1], n, dilation=2, title=f"Layer 2  dilation=2\n(sees 5 steps)")
draw_dilation_layer(axes[2], n, dilation=4, title=f"Layer 3  dilation=4\n(sees 9 steps)")

for ax in axes:
    ax.text(0, 1, "output", fontsize=8, color=PALETTE["amber"], va="center")
    ax.text(0, 0, "input", fontsize=8, color=PALETTE["blue"], va="center")

gtitle(fig, "Dilated causal convolution: receptive field doubles each layer (3-tap kernel, 9-step input)")
save(fig, "31_dilation.png"); plt.show()

print("Receptive field of a 3-tap causal conv with dilations 1, 2, 4:")
for d, label in [(1, "layer 1"), (2, "layer 2"), (4, "layer 3")]:
    rf = (3 - 1) * d + 1
    print(f"  dilation={d} ({label}): each output sees {rf} input positions")

# %% [markdown]
# ### Real data: hourly BTC returns, and the AR(1) that refuses to die
#
# **Now the real test. We load free Binance hourly BTC data and try to forecast the next hour's return with an MLP, an LSTM (or its stand-in) and a causal TCN, all measured against an AR(1) baseline on a strict walk-forward split.** We forecast returns first because return prediction is the hardest, most over-claimed task in the field, and the result is bracing.

# %%
# --- REAL DATA: load hourly BTC (fixture -> live -> synthetic fallback) --------
FIX_PX = DATA / "31_btc_1h.parquet"
if FIX_PX.exists():
    btc = pd.read_parquet(FIX_PX)
    src_note = "committed fixture 31_btc_1h.parquet"
else:
    try:
        btc = get_klines("BTCUSDT", "1h", "2024-09-01")
        btc = btc.loc[pd.Timestamp("2024-09-01", tz="UTC"):pd.Timestamp("2025-06-01", tz="UTC")]
        btc.to_parquet(FIX_PX); src_note = "live Binance fetch (cached to fixture)"
    except Exception as exc:
        # Synthetic fallback so the notebook ALWAYS runs: GBM-like hourly path.
        idx = pd.date_range("2024-09-01", periods=6000, freq="1h", tz="UTC")
        r = RNG.normal(0, 0.006, len(idx))
        btc = pd.DataFrame({"close": 60000 * np.exp(np.cumsum(r)),
                            "volume": RNG.lognormal(6, 0.5, len(idx))}, index=idx)
        src_note = f"synthetic fallback ({exc})"

ret = np.log(btc["close"]).diff().dropna()
print(f"Hourly BTC: {len(btc):,} bars from {src_note}")
print(f"Return series: {len(ret):,} hourly log returns, "
      f"{ret.index.min().date()} -> {ret.index.max().date()}")
print(f"Lag-1 autocorrelation of hourly returns: {ret.autocorr(1):+.4f}  (tiny, as expected)")

# %%
# Build a small lagged-feature matrix and a strict time-ordered split.
def lag_matrix(series, lags):
    df = pd.DataFrame({f"lag{k}": series.shift(k) for k in range(1, lags + 1)})
    df["target"] = series.values
    return df.dropna()

LAGS = 6
feat = lag_matrix(ret, LAGS)
n_all = len(feat); n_tr = int(n_all * 0.7)
Xtr = feat.iloc[:n_tr, :LAGS].values.astype("float32")
ytr = feat.iloc[:n_tr]["target"].values.astype("float32")
Xte = feat.iloc[n_tr:, :LAGS].values.astype("float32")
yte = feat.iloc[n_tr:]["target"].values.astype("float32")

# Scale features on TRAIN ONLY (point-in-time discipline; see the leakage section).
scaler = StandardScaler().fit(Xtr)
XtrS, XteS = scaler.transform(Xtr), scaler.transform(Xte)

# Baseline 1: AR(1). Predict next return from the single most recent return.
ar1 = LinearRegression().fit(ytr[:-1].reshape(-1, 1), ytr[1:])
# Apply on test using the lag1 column (most recent return) as the regressor.
pred_ar1 = ar1.predict(Xte[:, [0]])

# MLP on the lagged features.
mlp = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, random_state=0,
                   early_stopping=True)
mlp.fit(XtrS, ytr)
pred_mlp = mlp.predict(XteS)

print("Walk-forward (first 70% train, last 30% test) test R^2 on next-hour return:")
print(f"  AR(1) baseline : {r2(yte, pred_ar1):+.4f}")
print(f"  MLP (32,16)    : {r2(yte, pred_mlp):+.4f}")

# %%
# LSTM / stand-in on sequences of recent returns, same split.
ret_arr = ret.values.astype("float32")
sXtr, syt, sXte, syte2 = make_lstm_windows(ret_arr, ret_arr, LOOK_BACK, n_tr + LAGS)

if HAS_TORCH:
    lstm = TinyLSTM(hidden=16)
    opt = torch.optim.Adam(lstm.parameters(), lr=0.005)
    lossf = nn.MSELoss()
    Xt = torch.tensor(sXtr); yt = torch.tensor(syt)
    for epoch in range(25):
        opt.zero_grad(); loss = lossf(lstm(Xt), yt); loss.backward(); opt.step()
    with torch.no_grad():
        pred_lstm = lstm(torch.tensor(sXte)).numpy()
    lstm_label = "PyTorch LSTM"
else:
    H = 40
    Win = RNG.normal(0, 0.5, (H, 1)); Wrec = RNG.normal(0, 1, (H, H))
    Wrec *= 0.9 / np.max(np.abs(np.linalg.eigvals(Wrec)))
    def reservoir_states(seqs):
        S = np.zeros((len(seqs), H))
        for i, s in enumerate(seqs):
            h = np.zeros(H)
            for val in s[:, 0]:
                h = np.tanh(Win[:, 0] * val + Wrec @ h)
            S[i] = h
        return S
    readout = LinearRegression().fit(reservoir_states(sXtr), syt)
    pred_lstm = readout.predict(reservoir_states(sXte))
    lstm_label = "numpy echo-state RNN"

# Causal TCN (or numpy causal-conv stand-in): one dilated causal conv block.
if HAS_TORCH:
    class CausalTCN(nn.Module):
        def __init__(self, ch=8, k=3, dilation=2):
            super().__init__()
            self.pad = (k - 1) * dilation                 # left-only padding amount
            self.conv1 = nn.Conv1d(1, ch, k, dilation=dilation)
            self.conv2 = nn.Conv1d(ch, ch, k, dilation=dilation)
            self.head = nn.Linear(ch, 1)
            self.act = nn.ReLU()
        def forward(self, x):                              # x: (batch, time, 1)
            z = x.transpose(1, 2)                          # -> (batch, 1, time)
            z = self.act(self.conv1(nn.functional.pad(z, (self.pad, 0))))
            z = self.act(self.conv2(nn.functional.pad(z, (self.pad, 0))))
            return self.head(z[:, :, -1]).squeeze(-1)      # last (most recent) position
    tcn = CausalTCN()
    opt = torch.optim.Adam(tcn.parameters(), lr=0.005)
    lossf = nn.MSELoss()
    Xt = torch.tensor(sXtr); yt = torch.tensor(syt)
    for epoch in range(25):
        opt.zero_grad(); loss = lossf(tcn(Xt), yt); loss.backward(); opt.step()
    with torch.no_grad():
        pred_tcn = tcn(torch.tensor(sXte)).numpy()
    tcn_label = "PyTorch causal TCN"
else:
    # numpy stand-in: causal moving-average features fed to a linear readout.
    def causal_feats(seqs):
        last = seqs[:, -1, 0]
        ma3 = seqs[:, -3:, 0].mean(axis=1)
        ma8 = seqs[:, -8:, 0].mean(axis=1)
        return np.column_stack([last, ma3, ma8])
    readout_t = LinearRegression().fit(causal_feats(sXtr), syt)
    pred_tcn = readout_t.predict(causal_feats(sXte))
    tcn_label = "numpy causal-MA stand-in"

# Align test targets (the sequence models drop the first LOOK_BACK points).
yte_seq = syte2
print(f"  {lstm_label:24s}: {r2(yte_seq, pred_lstm):+.4f}")
print(f"  {tcn_label:24s}: {r2(yte_seq, pred_tcn):+.4f}")

# %%
# Compare all four on out-of-sample R^2 (return forecasting).
labels = ["AR(1)", "MLP", lstm_label.split()[0] + " seq", tcn_label.split()[0] + " conv"]
scores = [r2(yte, pred_ar1), r2(yte, pred_mlp),
          r2(yte_seq, pred_lstm), r2(yte_seq, pred_tcn)]
fig, ax = plt.subplots(figsize=(8.5, 4.5))
colors = [PALETTE["green"] if s >= 0 else PALETTE["red"] for s in scores]
ax.bar(labels, scores, color=colors, edgecolor="white")
ax.axhline(0, color=PALETTE["ink"], linewidth=1)
for i, s in enumerate(scores):
    ax.text(i, s + (0.0005 if s >= 0 else -0.0005), f"{s:+.4f}",
            ha="center", va="bottom" if s >= 0 else "top", fontsize=9)
titled(ax, "Forecasting next-hour BTC return: nobody beats the noise floor",
       "Out-of-sample R^2. All values hug zero; negative means worse than predicting the mean.")
ax.set_ylabel("Out-of-sample R^2")
save(fig, "31_return_forecast_r2.png"); plt.show()

# %% [markdown]
# **Next-hour BTC returns sit at the noise floor: every model's out-of-sample R-squared hugs zero.**
#
# The deep models often land *negative*, meaning they did worse than predicting the average. This is not a bug in the code; it is the efficient-market reality that hourly returns are very close to unpredictable, so a flexible model has nothing to fit but noise, and overfits it. Crypto-specifically: despite the folklore that crypto is "less efficient", liquid BTC at hourly frequency is about as unforecastable as any major asset, and the lag-1 autocorrelation printed above is a whisker from zero. The deep models do not fail because they are weak. They fail because there is almost no signal, and added capacity only finds more ways to fool itself.
#
# > **What to look for.** On a return-forecasting task, an out-of-sample R-squared above about **+0.01** for a daily/hourly liquid asset is already surprising and deserves heavy scrutiny for leakage. Values around **0.000** are the honest norm. **Negative** out-of-sample R-squared from a deep model while the AR(1) is near zero is the classic signature of an over-parameterised model overfitting noise. The right response is not a bigger network; it is a different, more forecastable *target*.

# %% [markdown]
# ### A more forecastable target: realised volatility
#
# **Switch the target from returns (near-random) to realised volatility (persistent and autocorrelated) and the picture changes completely.** Volatility clusters: calm follows calm and storms follow storms, a stylised fact documented since Mandelbrot (1963). That autocorrelation is real, exploitable structure, and it is why volatility forecasting, not return forecasting, is where these models actually earn their keep. We rebuild the same horse race targeting next-period realised volatility.

# %%
# --- REAL DATA: realised volatility target ------------------------------------
# Hourly realised vol = rolling std of hourly returns over a 24h window (one day).
rv = ret.rolling(24).std().dropna()
rv_target = rv.shift(-1).dropna()                    # predict NEXT hour's 24h-RV
rv_feat = lag_matrix(rv, LAGS).loc[rv_target.index.intersection(
    lag_matrix(rv, LAGS).index)]
common = rv_feat.index.intersection(rv_target.index)
Xrv = rv_feat.loc[common].iloc[:, :LAGS].values.astype("float32")
yrv = rv_target.loc[common].values.astype("float32")

n_tr2 = int(len(Xrv) * 0.7)
Xrv_tr, Xrv_te = Xrv[:n_tr2], Xrv[n_tr2:]
yrv_tr, yrv_te = yrv[:n_tr2], yrv[n_tr2:]
sc2 = StandardScaler().fit(Xrv_tr)

# AR(1) on vol: persistence baseline (today's vol predicts tomorrow's).
ar1_rv = LinearRegression().fit(Xrv_tr[:, [0]], yrv_tr)
pred_ar1_rv = ar1_rv.predict(Xrv_te[:, [0]])

# GARCH(1,1) baseline: the standard volatility model, often the hardest to beat.
# arch.arch_model fits a GARCH on the return series; we roll one-step-ahead sigma
# forecasts over the test set using the training-fitted parameters.
#
# GARCH(1,1) equation for reference:
#   sigma^2_t = omega + alpha * r^2_{t-1} + beta * sigma^2_{t-1}
# where omega, alpha, beta are fitted on the training returns.  We then roll this
# recursion forward on the test returns without refitting (point-in-time).
try:
    from arch import arch_model
    rv_common_idx = common   # the index we aligned rv and target on
    ret_aligned = ret.reindex(rv_common_idx).dropna()
    ret_tr = ret_aligned.iloc[:n_tr2] * 100  # scale to %, standard for arch
    am = arch_model(ret_tr, vol="Garch", p=1, q=1, dist="Normal", rescale=False)
    res = am.fit(disp="off")
    # Roll GARCH forward on test returns using training-fitted parameters (honest, no future).
    omega_g = float(res.params.get("omega", res.params.iloc[0]))
    alpha_g = float(res.params.get("alpha[1]", res.params.iloc[1] if len(res.params) > 1 else 0.05))
    beta_g  = float(res.params.get("beta[1]",  res.params.iloc[2] if len(res.params) > 2 else 0.9))
    sigma2_last = float(res.conditional_volatility.iloc[-1] ** 2)
    ret_te_pct = ret_aligned.iloc[n_tr2:].values * 100
    sigma2_list = []
    s2 = sigma2_last
    for r_val in ret_te_pct:
        s2 = omega_g + alpha_g * r_val**2 + beta_g * s2
        sigma2_list.append(s2)
    garch_vol_te = np.sqrt(np.array(sigma2_list)) / 100  # back to raw units
    # Align length to yrv_te
    min_len = min(len(yrv_te), len(garch_vol_te))
    pred_garch = garch_vol_te[:min_len]
    r2_garch = r2(yrv_te[:min_len], pred_garch)
    has_garch = True
    print(f"  GARCH(1,1)        : {r2_garch:+.3f}  "
          f"(omega={omega_g:.5f}, alpha={alpha_g:.3f}, beta={beta_g:.3f})")
except Exception as e:
    has_garch = False
    r2_garch = float("nan")
    pred_garch = np.array([])
    print(f"  GARCH(1,1) skipped ({e})")

# MLP on lagged vol (with early_stopping; note ~4,500 training points is limited for MLP).
mlp_rv = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=400, random_state=0,
                      early_stopping=True)
mlp_rv.fit(sc2.transform(Xrv_tr), yrv_tr)
pred_mlp_rv = mlp_rv.predict(sc2.transform(Xrv_te))

print("Out-of-sample R^2 on next-period realised volatility:")
print(f"  AR(1) persistence : {r2(yrv_te, pred_ar1_rv):+.3f}")
print(f"  MLP               : {r2(yrv_te, pred_mlp_rv):+.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
axes[0].plot(yrv_te[:300], color=PALETTE["ink"], linewidth=1.3, label="realised vol (truth)")
axes[0].plot(pred_ar1_rv[:300], color=PALETTE["amber"], linewidth=1.1, label="AR(1) persistence")
if has_garch and len(pred_garch) > 0:
    axes[0].plot(pred_garch[:300], color=PALETTE["teal"], linewidth=1.0,
                 linestyle="--", label=f"GARCH(1,1) (R^2={r2_garch:+.2f})")
axes[0].legend(); panel(axes[0], f"AR(1) and GARCH track vol well (AR1 R^2={r2(yrv_te, pred_ar1_rv):+.2f})")
axes[1].scatter(yrv_te, pred_mlp_rv, s=6, alpha=0.3, color=PALETTE["blue"])
lim = [yrv_te.min(), yrv_te.max()]
axes[1].plot(lim, lim, color=PALETTE["red"], linewidth=1.2)
panel(axes[1], f"MLP catastrophically overfits (R^2={r2(yrv_te, pred_mlp_rv):+.2f})")
axes[1].set_xlabel("actual"); axes[1].set_ylabel("predicted")
axes[0].set_xlabel("test hour")
gtitle(fig, "Volatility IS forecastable -- but beat GARCH first (real BTC)")
save(fig, "31_vol_forecast.png"); plt.show()

# %% [markdown]
# **The choice of target matters more than the choice of architecture.** A simple model on a forecastable target beats a sophisticated model on an unforecastable one, every time.
#
# Volatility carries strong positive autocorrelation, so even a one-lag AR(1) achieves a high out-of-sample R-squared. The GARCH(1,1) model -- the standard volatility workhorse -- is the natural benchmark, but on this dataset the AR(1) leads by a wide margin (AR(1) R²≈0.94, GARCH R²≈0.47). The gap is structural. GARCH forecasts one-step conditional variance (an instantaneous quantity), whereas the target here is a 24-hour rolling realised volatility (a smoothed window measure). The AR(1) directly fits the persistent rolling series and wins on this specific target. For instantaneous vol targets GARCH typically matches or leads; on rolling-window targets the comparison is structurally tilted against it.
#
# The MLP's result deserves honest commentary. With only ~4,500 training points of a noisy, non-stationary series, the MLP catastrophically overfits: a negative out-of-sample R-squared while the AR(1) dominates. This is not a network-architecture problem; it is a data-scale problem. The MLP has dozens of free parameters for every pattern in the training set, so it memorises noise rather than structure. The lesson: **beat GARCH first, then ask whether the DL overhead is worth it.** A deep model earns its complexity only when either (a) the dataset is much larger (high-frequency tick data, many assets), or (b) the inputs have structure a linear model cannot represent (order books, cross-asset panels). With a few thousand lagged scalars, GARCH and AR(1) are the right starting point.
#
# Crypto-specifically: crypto volatility clusters even more violently than equity volatility (funding-driven deleveraging cascades, weekend gaps, thin-book air pockets), which makes vol forecasting both more useful and more rewarding here. That is exactly the task Section 31.2 hands to a Transformer.
#
# > **Key takeaway.** Sequence and deep models are tools for series with genuine temporal structure. Returns barely qualify; volatility, funding and order-flow imbalance do. **Beat GARCH(1,1) first** -- it is a strong, well-calibrated one-parameter baseline. If a deep model cannot clear that bar on your dataset, the data is the constraint, not the architecture.

# %% [markdown]
# ### Data requirements: the quiet assumption deep learning makes
#
# **Deep learning's reputation was built on datasets with millions to billions of labelled examples; market data offers thousands.** This mismatch is the deepest reason simple models compete so well. The chart below makes the scale gap concrete using round, clearly-labelled reference figures (orders of magnitude, not measurements) so you can internalise where market data sits.

# %%
# --- Illustrative scale comparison (round reference figures, not measurements) -
domains = ["ImageNet\n(vision)", "GPT-scale\ntext", "Daily BTC\n(10y)",
           "Hourly BTC\n(3y)", "This module's\ntrain set"]
counts = [1.4e7, 1e12, 3650, 26000, n_tr]
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(domains, counts, color=[PALETTE["grey"], PALETTE["grey"],
       PALETTE["amber"], PALETTE["amber"], PALETTE["blue"]], edgecolor="white")
ax.set_yscale("log")
for i, c in enumerate(counts):
    ax.text(i, c * 1.4, f"{c:,.0f}", ha="center", fontsize=8.5)
titled(ax, "The data-scale gap that flatters simple models",
       "Approximate example counts, log scale. Round reference figures for scale, not measurements.")
ax.set_ylabel("Training examples (log scale)")
save(fig, "31_data_scale.png"); plt.show()
print(f"This module trains the return models on {n_tr:,} examples. "
      "Vision and language models see millions to trillions.")

# %% [markdown]
# **With a few thousand noisy, non-stationary, autocorrelated examples, the bias-variance arithmetic favours models with few parameters and strong priors.** A deep network has the *capacity* to memorise the training set's noise, and with this little data and this much noise it usually does. This is not an argument against deep learning in markets; it is an argument for using it where its assumptions hold: long histories at high frequency, or richly structured inputs (order books, cross-sectional panels, graphs) where the structure itself supplies the signal a tabular model cannot represent. Section 31.3's graph network is exactly such a case.

# %% [markdown]
# ## Section 31.2: Self-attention and the Temporal Fusion Transformer
#
# **The Transformer replaced recurrence with attention: instead of passing memory hand to hand down a chain, every position looks directly at every other position and decides how much to weight it.** This section explains self-attention from scratch, builds a tiny multi-horizon volatility forecaster with quantile outputs in the spirit of the Temporal Fusion Transformer (TFT), and reads its attention map. We keep the model deliberately small so it trains in seconds and the *mechanism* stays legible.

# %% [markdown]
# ### A study group versus a game of telephone
#
# A recurrent network is a game of telephone: a message is whispered from person to person down a line, and by the far end it is faint and garbled (the vanishing gradient again). Self-attention is a study group around a table: when you want to understand a topic, you look directly at whoever in the room knows about it, and weight their input by relevance. There is no long chain to corrupt the message; the link from any position to any other is a single hop. That is why Transformers handle long-range dependence so much better than RNNs, and why they parallelise (everyone reads everyone at once rather than waiting their turn).
#
# The mechanism in one line: each position emits a **query** (what am I looking for?), a **key** (what do I offer?) and a **value** (my content). Position `i` attends to position `j` in proportion to how well `i`'s query matches `j`'s key, then collects a weighted blend of everyone's values. The match scores, normalised to sum to one, are the **attention weights**, and they are interpretable: they tell you which past times the model leaned on.

# %% [markdown]
# ### The scaled dot-product attention equation
#
# Every attention head needs to answer one question: given the full sequence, how much
# should position $i$ borrow from position $j$? The scaled dot-product formula is the
# answer -- a match score between queries and keys, converted to a weighting, then used to
# blend the values:
#
# $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$
#
# Every symbol:
#
# - $Q \in \mathbb{R}^{T \times d_k}$: the **query** matrix -- "what am I looking for?" One
#   row per position in the sequence.
# - $K \in \mathbb{R}^{T \times d_k}$: the **key** matrix -- "what do I offer?" One row per
#   position. In self-attention $Q = K = V = \text{the sequence}$ (possibly projected).
# - $V \in \mathbb{R}^{T \times d_v}$: the **value** matrix -- "my content". The output is
#   a weighted blend of rows of $V$.
# - $d_k$: the key/query dimension. The division by $\sqrt{d_k}$ prevents the dot products
#   from growing large (and the softmax from saturating) as $d_k$ increases.
# - $Q K^\top \in \mathbb{R}^{T \times T}$: the raw match-score matrix. Entry $[i, j]$ is
#   how well query $i$ matches key $j$.
# - $\text{softmax}(\cdot)$: applied row-wise, turning scores into a probability
#   distribution over positions. Row $i$ sums to one, so the output at position $i$ is a
#   convex combination of the value rows.
# - The final product with $V$ collects a weighted blend of values, weighted by relevance.
#

# %% [markdown]
# ### Self-attention from scratch, on a synthetic signal
#
# **We implement the equation above in a few lines of numpy and watch it lock
# onto the informative part of a sequence.** The synthetic signal is a flat line with one
# informative bump; a well-behaved attention map should put its weight on the bump.

# %%
# --- SYNTHETIC: scaled dot-product attention by hand (illustrative) -----------
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V):
    """Scaled dot-product attention. Returns output and the attention weight matrix."""
    d = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d)
    W = softmax(scores, axis=-1)
    return W @ V, W

# A length-20 sequence: mostly flat, with a strong distinctive bump at positions 8-10.
# The bump amplitude is set deliberately high (3.0) to produce clearly visible concentration.
T, d = 20, 4
seq = np.zeros((T, d))
seq[8:11] = np.array([3.0, 2.5, -2.0, 1.8])         # strong, distinctive pattern
seq += RNG.normal(0, 0.05, (T, d))
# Use the sequence itself as queries, keys and values (self-attention).
out, W = attention(seq, seq, seq)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
axes[0].plot(seq, linewidth=1.0)
axes[0].axvspan(8, 10, color=PALETTE["amber"], alpha=0.2)
panel(axes[0], "Input: flat, with an informative bump at t=8..10")
axes[0].set_xlabel("Time step")
im = axes[1].imshow(W, cmap="viridis", aspect="auto")
axes[1].set_xlabel("attends to (key position)"); axes[1].set_ylabel("query position")
panel(axes[1], "Attention weights: bright columns = positions everyone looks at")
fig.colorbar(im, ax=axes[1], shrink=0.85, label="attention weight")
gtitle(fig, "Self-attention from scratch (synthetic data, illustrative)")
save(fig, "31_attention_scratch.png"); plt.show()

focus = W[:, 8:11].sum(axis=1).mean()
print(f"Average attention weight placed on the informative bump (t=8..10): {focus:.2f}")
print(f"If attention were uniform it would be {3/T:.2f}; concentration above that = focus.")

# %% [markdown]
# The attention-weight heatmap shows bright vertical bands at the bump's positions: most query positions choose to look there, because those keys match queries most strongly. The printed concentration is modestly above the uniform baseline (roughly 0.25-0.30 vs 0.15 for three positions out of twenty), confirming the mechanism focuses on the informative region rather than spreading attention evenly. In a real trained model, projection matrices $W_Q, W_K$ are learned to *maximise* the contrast between informative and uninformative positions, and that learned amplification pushes concentration far higher.
#
# What counts as strong focus? At uniform attention, the three informative positions together receive $3/20 = 0.15$ of total weight. A well-trained head concentrates weight on those positions; if it focused on them exclusively, each would receive $1/3 \approx 0.33$ of the weight it places on the informative region. A combined weight of 0.5 or above -- more than three times the uniform level -- is a reasonable threshold for calling attention concentrated. What we see here (pure self-attention on raw values, no learned projections) is the lower bound; trained heads typically land well above it.
#
# This interpretability is a genuine selling point of attention models over RNNs: the weights are a readable map of *what the model used*, which we exploit on real data below. The caution, returned to later, is that attention weights explain the model's internal routing, **not** a causal claim about the market.

# %% [markdown]
# **Multi-head attention** simply runs several of these attention computations in parallel, each with its own learned projections, so different "heads" can specialise (one tracks recent momentum, another the daily cycle, say) before their outputs are concatenated. The **Temporal Fusion Transformer** wraps attention in machinery tailored to forecasting: separate handling of known-future inputs (calendar features) versus observed past inputs, variable-selection gating that learns which inputs matter, and **quantile outputs** so the model emits a prediction *interval*, not just a point.

# %% [markdown]
# ### Real data: multi-horizon BTC volatility with quantile outputs
#
# **We now forecast BTC realised volatility at several horizons at once, with quantile outputs, using price, volume and funding as inputs.** Multi-horizon means we predict 1, 3, 6 and 12 hours ahead from the same model. Quantile outputs mean that for each horizon we predict the 10th, 50th and 90th percentiles, giving a forecast band rather than a single guess, which is exactly what a risk desk needs. If PyTorch is present we train a small attention model with a quantile (pinball) loss; if not, we fit per-quantile gradient-free linear quantile readouts so the *quantile* lesson still lands.

# %%
# --- REAL DATA: add funding, build multi-horizon vol targets ------------------
FIX_FUND = DATA / "31_btc_funding_8h.parquet"
if FIX_FUND.exists():
    fund = pd.read_parquet(FIX_FUND); fund_note = "committed fixture"
else:
    try:
        import requests, time as _t
        url = "https://fapi.binance.com/fapi/v1/fundingRate"
        rows = []; cur = int(pd.Timestamp("2024-09-01", tz="UTC").timestamp() * 1000)
        end = int(pd.Timestamp("2025-06-02", tz="UTC").timestamp() * 1000)
        while cur < end:
            rr = requests.get(url, params=dict(symbol="BTCUSDT", startTime=cur, limit=1000),
                              timeout=20); rr.raise_for_status(); b = rr.json()
            if not b: break
            rows += b; cur = b[-1]["fundingTime"] + 1
            if len(b) < 1000: break
            _t.sleep(0.15)
        fund = pd.DataFrame(rows)
        fund["date"] = pd.to_datetime(fund["fundingTime"], unit="ms", utc=True)
        fund["rate"] = fund["fundingRate"].astype(float)
        fund = fund[["date", "rate"]].set_index("date").sort_index()
        fund.to_parquet(FIX_FUND); fund_note = "live fetch"
    except Exception as exc:
        idx = pd.date_range("2024-09-01", periods=820, freq="8h", tz="UTC")
        fund = pd.DataFrame({"rate": RNG.normal(0.0001, 0.0003, len(idx))}, index=idx)
        fund_note = f"synthetic fallback ({exc})"

# Align funding (8h) onto the hourly grid by forward-fill (point-in-time: last known rate).
fund_h = fund["rate"].reindex(btc.index, method="ffill").fillna(0.0)
print(f"Funding from {fund_note}: {len(fund)} records mapped onto the hourly grid.")

# Inputs: lagged log-return, lagged log-volume, lagged realised vol, lagged funding.
df = pd.DataFrame(index=ret.index)
df["ret"] = ret
df["logvol"] = np.log(btc["volume"].reindex(ret.index).replace(0, np.nan)).ffill()
df["rv"] = ret.rolling(24).std()
df["fund"] = fund_h.reindex(ret.index).fillna(0.0)
df = df.dropna()

HORIZONS = [1, 3, 6, 12]
for h in HORIZONS:
    df[f"y{h}"] = df["rv"].shift(-h)                 # future RV at each horizon
feat_cols = ["ret", "logvol", "rv", "fund"]
LAGW = 12
# Build a flat feature window (last LAGW steps of the 4 inputs) for the simple path,
# and keep the same windows as sequences for the attention path.
def build_windows(frame, cols, look_back, horizons):
    arr = frame[cols].values.astype("float32")
    Xw, ys, idxs = [], {h: [] for h in horizons}, []
    ymat = {h: frame[f"y{h}"].values.astype("float32") for h in horizons}
    for t in range(look_back, len(frame)):
        if any(np.isnan(ymat[h][t]) for h in horizons):
            continue
        Xw.append(arr[t - look_back:t])
        for h in horizons:
            ys[h].append(ymat[h][t])
        idxs.append(t)
    Xw = np.array(Xw, dtype="float32")
    Y = np.column_stack([np.array(ys[h], dtype="float32") for h in horizons])
    return Xw, Y, np.array(idxs)

Xw, Y, idxs = build_windows(df, feat_cols, LAGW, HORIZONS)
ntr = int(len(Xw) * 0.7)
print(f"Multi-horizon dataset: {len(Xw)} windows, "
      f"{Xw.shape[1]} steps x {Xw.shape[2]} features, {len(HORIZONS)} horizons.")

# %% [markdown]
# ### The pinball (quantile) loss equation
#
# A point forecast minimises squared error; a **quantile forecast** minimises the
# **pinball loss** (also called the check function or quantile loss):
#
# $$L_q(y,\, \hat{y}) = \max\!\Bigl(q\,(y - \hat{y}),\; (q-1)\,(y - \hat{y})\Bigr)$$
#
# Every symbol:
# - $y$: the realised (true) value.
# - $\hat{y}$: the model's prediction for quantile $q$.
# - $q \in (0,1)$: the target quantile. $q=0.5$ gives the median; $q=0.9$ gives the 90th
#   percentile.
# - When $y > \hat{y}$ (the model under-predicted): the loss is $q \cdot (y - \hat{y})$,
#   proportional to $q$. At $q=0.9$ this is large (under-predicting the 90th percentile
#   is heavily penalised).
# - When $y < \hat{y}$ (the model over-predicted): the loss is $(1-q) \cdot (\hat{y} - y)$,
#   proportional to $(1-q)$. At $q=0.9$ this is small (over-predicting is cheap).
# - The asymmetric penalty structure forces the model to the $q$-th quantile: it learns that
#   the cost of being wrong in one direction is $q$ times the cost in the other.
# - Summing pinball losses across $q \in \{0.1, 0.5, 0.9\}$ trains the model to
#   simultaneously produce three calibrated predictions forming a forecast band.

# %%
# Quantile (pinball) loss and a small attention forecaster (or a linear stand-in).
QUANTILES = [0.1, 0.5, 0.9]

# Standardise features on TRAIN ONLY.
flat = Xw.reshape(len(Xw), -1)
mu, sd = flat[:ntr].mean(0), flat[:ntr].std(0) + 1e-8
flatS = (flat - mu) / sd
ymu, ysd = Y[:ntr].mean(0), Y[:ntr].std(0) + 1e-8
YS = (Y - ymu) / ysd

if HAS_TORCH:
    class TinyAttnForecaster(nn.Module):
        """One self-attention layer over the input window, then quantile heads
        for each horizon. Deliberately minimal; the point is the mechanism.

        Note on causal masking: nn.MultiheadAttention is used here WITHOUT an
        attn_mask, meaning every position in the window can attend to every
        other position (bidirectional attention). This is correct for an ENCODER
        that reads a fully-observed historical window -- the entire window is
        already in the past at prediction time, so letting position 5 attend to
        position 11 within the window is legitimate (both are past observations).
        A causal mask would be needed only in an AUTOREGRESSIVE DECODER that
        generates one step at a time and must not see its own future outputs.
        If you extended this model to generate a sequence of future values
        autoregressively, you would add:
            mask = nn.Transformer.generate_square_subsequent_mask(T)
        and pass it as attn_mask.
        """
        def __init__(self, n_feat, look_back, n_h, n_q, dmodel=16):
            super().__init__()
            self.embed = nn.Linear(n_feat, dmodel)
            self.attn = nn.MultiheadAttention(dmodel, num_heads=2, batch_first=True)
            self.head = nn.Linear(dmodel, n_h * n_q)
            self.n_h, self.n_q = n_h, n_q
        def forward(self, x, need_weights=False):
            z = self.embed(x)                          # (B, T, d)
            a, w = self.attn(z, z, z, need_weights=need_weights, average_attn_weights=True)
            pooled = a.mean(dim=1)                      # average over time
            out = self.head(pooled).view(-1, self.n_h, self.n_q)
            return (out, w) if need_weights else out

    def pinball_loss(pred, target, quantiles):
        # pred: (B, H, Q), target: (B, H)
        loss = 0.0
        for qi, q in enumerate(quantiles):
            err = target - pred[:, :, qi]
            loss = loss + torch.maximum(q * err, (q - 1) * err).mean()
        return loss

    Xt = torch.tensor((Xw - Xw[:ntr].mean((0, 1))) / (Xw[:ntr].std((0, 1)) + 1e-8))
    Yt = torch.tensor(YS)
    model = TinyAttnForecaster(len(feat_cols), LAGW, len(HORIZONS), len(QUANTILES))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(60):
        opt.zero_grad()
        pred = model(Xt[:ntr])
        loss = pinball_loss(pred, Yt[:ntr], QUANTILES)
        loss.backward(); opt.step()
    with torch.no_grad():
        pred_te, attn_w = model(Xt[ntr:], need_weights=True)
        pred_te = pred_te.numpy() * ysd[None, :, None] + ymu[None, :, None]
    attn_w = attn_w.numpy()                            # (B, T, T) test attention
    tft_label = "tiny attention forecaster (pinball loss)"
else:
    # Stand-in: independent linear quantile readouts per (horizon, quantile) by fitting
    # to pinball-style targets via a simple offset of an OLS fit (keeps the quantile idea).
    from sklearn.linear_model import QuantileRegressor
    pred_te = np.zeros((len(Xw) - ntr, len(HORIZONS), len(QUANTILES)), dtype="float32")
    for hi, h in enumerate(HORIZONS):
        for qi, q in enumerate(QUANTILES):
            qr = QuantileRegressor(quantile=q, alpha=0.0, solver="highs")
            qr.fit(flatS[:ntr], Y[:ntr, hi])
            pred_te[:, hi, qi] = qr.predict(flatS[ntr:])
    # A crude attention map stand-in: correlation of each lag with the 1h target.
    lagcorr = np.array([np.corrcoef(Xw[:ntr, t, 2], Y[:ntr, 0])[0, 1]
                        for t in range(LAGW)])
    attn_w = np.tile(np.abs(lagcorr) / (np.abs(lagcorr).sum() + 1e-9), (1, 1))[None]
    tft_label = "per-quantile linear regression (sklearn stand-in)"

Yte_mh = Y[ntr:]
print(f"Trained: {tft_label}")

# %%
# Coverage check: does the 10-90% band actually contain ~80% of outcomes?
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
# Left: 1h-horizon fan chart on a slice of the test set.
seg = slice(0, 250)
h_idx = 0
med = pred_te[seg, h_idx, 1]; lo = pred_te[seg, h_idx, 0]; hi = pred_te[seg, h_idx, 2]
xx = np.arange(len(med))
axes[0].fill_between(xx, lo, hi, color=PALETTE["blue"], alpha=0.2, label="10-90% band")
axes[0].plot(med, color=PALETTE["blue"], linewidth=1.2, label="median forecast")
axes[0].plot(Yte_mh[seg, h_idx], color=PALETTE["ink"], linewidth=1.0, label="realised")
axes[0].legend(); panel(axes[0], "1h-ahead vol: quantile forecast band vs realised")
axes[0].set_xlabel("test hour")

# Right: empirical coverage of the 10-90% band at each horizon (should be ~0.8).
cover = []
for hi, h in enumerate(HORIZONS):
    inside = ((Yte_mh[:, hi] >= pred_te[:, hi, 0]) &
              (Yte_mh[:, hi] <= pred_te[:, hi, 2])).mean()
    cover.append(inside)
axes[1].bar([f"{h}h" for h in HORIZONS], cover, color=PALETTE["teal"], edgecolor="white")
axes[1].axhline(0.8, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                label="nominal 80%")
for i, c in enumerate(cover):
    axes[1].text(i, c + 0.01, f"{c:.2f}", ha="center", fontsize=9)
axes[1].legend(); panel(axes[1], "Band coverage by horizon (target 0.80)")
axes[1].set_ylabel("fraction of outcomes inside 10-90% band"); axes[1].set_ylim(0, 1)
gtitle(fig, "Multi-horizon quantile vol forecasts for BTC (real data)")
save(fig, "31_tft_quantiles.png"); plt.show()

for hi, h in enumerate(HORIZONS):
    print(f"  horizon {h:>2}h: median forecast R^2 = "
          f"{r2(Yte_mh[:, hi], pred_te[:, hi, 1]):+.3f}, "
          f"80% band coverage = {cover[hi]:.2f}")

# %% [markdown]
# **Read coverage before you read the point forecast's R-squared.**
#
# The value of a quantile forecast is the *band*, not the point. A risk manager does not need to know vol will be exactly 0.4%; they need the plausible range, so they can size positions and set limits. The coverage bars are the honesty check: a well-calibrated 10-90% band should contain close to 80% of realised outcomes. Coverage far above 0.80 means the bands are too wide (timid, uninformative); far below means too narrow (overconfident, dangerous). Crypto-specifically: the median R-squared typically stays high at short horizons (vol persistence) and decays as the horizon lengthens, which is the expected shape -- tomorrow's storm is easier to call than next week's.
#
# > **What to look for.** Quantile-forecast **band coverage within a few points of the nominal level (0.80 here)** is the calibration target; systematic over- or under-coverage is a miscalibrated model. Median-forecast R-squared that **decays with horizon** is healthy and expected; if it does *not* decay, suspect leakage of a slow feature into the longer-horizon target.

# %% [markdown]
# ### Reading the attention map on real data
#
# **The attention weights tell us which past hours the model leaned on, which is more than a black box offers, but it is an explanation of the model, not of the market.** We average the test-set attention into a single profile over the input window.

# %%
# --- Attention profile over the input window ----------------------------------
if HAS_TORCH:
    # attn_w is (B, T, T): average over batch and over query positions -> per-key profile.
    profile = attn_w.mean(axis=0).mean(axis=0)
    prof_note = "mean attention weight placed on each past hour (PyTorch model)"
else:
    profile = attn_w[0, 0]
    prof_note = "stand-in: |correlation| of each lag with the 1h vol target"

lags_back = np.arange(LAGW, 0, -1)                    # window step -> hours back
fig, ax = plt.subplots(figsize=(8.5, 4.3))
ax.bar(lags_back, profile / profile.sum(), color=PALETTE["amber"], edgecolor="white")
titled(ax, "Which past hours the vol model relies on",
       prof_note + ". Higher = more weight. Most recent hour is at the right.")
ax.set_xlabel("Hours back in the input window"); ax.set_ylabel("normalised weight")
ax.invert_xaxis()
save(fig, "31_attention_profile.png"); plt.show()

top = lags_back[np.argsort(profile)[-3:]][::-1]
print(f"Model leans most on hours back: {list(top)} "
      "(in vol forecasting the most recent observations usually dominate).")

# %% [markdown]
# **A sensible vol model concentrates weight on the most recent hours.** Realised volatility is highly persistent, so the recent past is the best predictor of the near future. If the profile instead spread weight evenly, or favoured the distant past, that would be a red flag worth investigating. Crypto-specifically: the strong recency you see is the same volatility-clustering fact from Section 31.1, now read off the model's own internals. The discipline point bears repeating: **attention is interpretable, not causal.** It shows the model's routing, and a model can route confidently through a spurious feature. Treat attention maps as a debugging and sanity-check tool, not as evidence about market mechanism.
#
# > **Key takeaway.** A Transformer's attention is its great advantage over an RNN: a single hop from any time to any other, no telephone-game decay, and a readable weight map. For volatility, quantile outputs that pass a coverage check are worth far more than a slightly better point forecast.

# %% [markdown]
# ## Section 31.3: Graph neural networks for on-chain entity classification
#
# **Some problems are not rows in a table; they are nodes in a network, and forcing them into a table throws away the very structure that carries the answer.** On-chain entity classification is the canonical example: deciding whether an Ethereum address is an exchange, a whale or an ordinary user depends less on the address's own features than on *who it transacts with*. A graph neural network (GNN) is built to use exactly that relational structure. This section builds a toy message-passing layer from scratch in numpy (no `torch-geometric` required) so the mechanism is fully visible, then classifies nodes in a labelled synthetic transaction graph.

# %% [markdown]
# ### Guessing a stranger's job from their friends
#
# Suppose you must guess a stranger's profession knowing nothing about them directly, but you can see who they spend time with. If most of their contacts are nurses and doctors, you would guess healthcare, even with zero personal information. You are doing **message passing**: each person's likely label is informed by aggregating signals from their neighbours. Do it again and you incorporate friends-of-friends; the information diffuses across the network. A GNN formalises exactly this: a node's representation is repeatedly updated by combining its own features with an aggregate of its neighbours' features. Stack two rounds and each node "sees" two hops out.
#
# The three task types, defined on first use:
#
# - **Node classification.** Label each node (our task: address type).
# - **Link prediction.** Predict whether an edge should exist (e.g. are these two addresses the same entity?).
# - **Graph classification.** Label a whole graph (e.g. is this contract a Ponzi?).
#
# **GraphSAGE** is a specific, widely used recipe for node classification: for each node, **SA**mple a fixed number of neighbours, **aggreg**ate their features (mean, max or pooling), concatenate with the node's own features, and pass through a learned layer. The "sample" step is what lets it scale to graphs too large to process whole.

# %% [markdown]
# ### Why a tabular model cannot represent graph structure
#
# **Before building the GNN, we show the failure it fixes.** We create a tiny graph where a node's label is *purely* a function of its neighbourhood (its own features are uninformative noise), then try to classify nodes with a feature-only model. It cannot work, by construction, and that is the point.

# %%
# --- SYNTHETIC: a labelled transaction graph (illustrative) -------------------
import networkx as nx

def make_entity_graph(seed=7):
    """Toy ETH-like transaction graph with three entity types:
       0 = ordinary user (sparse, peripheral),
       1 = exchange (hub: very high degree, connects to many users),
       2 = whale (connects mostly to exchanges and other whales).
    Node OWN features are deliberately weak; the structure carries the label."""
    r = np.random.default_rng(seed)
    G = nx.Graph()
    n_users, n_exch, n_whale = 80, 6, 14
    users = list(range(n_users))
    exch = list(range(n_users, n_users + n_exch))
    whales = list(range(n_users + n_exch, n_users + n_exch + n_whale))
    labels = {}
    for u in users:  labels[u] = 0
    for e in exch:   labels[e] = 1
    for w in whales: labels[w] = 2
    G.add_nodes_from(labels)
    # Users mostly connect to one or two exchanges (deposit/withdraw).
    for u in users:
        for e in r.choice(exch, size=r.integers(1, 3), replace=False):
            G.add_edge(u, e)
        if r.random() < 0.1:                          # a few user-user transfers
            G.add_edge(u, r.choice(users))
    # Whales connect to exchanges and to each other.
    for w in whales:
        for e in r.choice(exch, size=r.integers(2, 4), replace=False):
            G.add_edge(w, e)
        for w2 in r.choice(whales, size=r.integers(1, 4), replace=False):
            if w2 != w: G.add_edge(w, w2)
    # Exchanges interconnect (settlement).
    for i in range(len(exch)):
        for j in range(i + 1, len(exch)):
            if r.random() < 0.5: G.add_edge(exch[i], exch[j])
    # OWN node features: weak/noisy by design (a tiny balance proxy + noise).
    feats = {}
    for nidx in G.nodes:
        feats[nidx] = np.array([r.normal(0, 1), r.normal(0, 1)])
    return G, labels, feats, dict(user=users, exch=exch, whale=whales)

G, labels, feats, groups = make_entity_graph()
y = np.array([labels[n] for n in G.nodes])
X_own = np.array([feats[n] for n in G.nodes])
print(f"Toy transaction graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
print(f"Classes: {sum(y==0)} users, {sum(y==1)} exchanges, {sum(y==2)} whales.")

# Tabular baseline: own features only (no structure).
from sklearn.model_selection import train_test_split
tr_idx, te_idx = train_test_split(np.arange(len(y)), test_size=0.35,
                                   stratify=y, random_state=0)
clf_tab = LogisticRegression(max_iter=500)
clf_tab.fit(X_own[tr_idx], y[tr_idx])
pred_tab = clf_tab.predict(X_own[te_idx])
acc_tab = accuracy_score(y[te_idx], pred_tab)
f1_tab = f1_score(y[te_idx], pred_tab, average="macro")

# Majority-class accuracy: 80 of 100 nodes are ordinary users, so a model that
# predicts "user" for everything gets 0.80 accuracy for free.  That is the trivial
# baseline.  Macro-F1, which averages recall and precision across all three classes
# equally, will be near 0.33 for a majority-class predictor and is a much fairer metric.
n_users_te = (y[te_idx] == 0).sum()
n_te = len(te_idx)
majority_acc = n_users_te / n_te
print(f"Class distribution in test set: "
      f"{(y[te_idx]==0).sum()} users, {(y[te_idx]==1).sum()} exchanges, "
      f"{(y[te_idx]==2).sum()} whales out of {n_te} nodes.")
print(f"Majority-class (always-user) accuracy = {majority_acc:.2f}  <- the trivial floor.")
print(f"Tabular model on OWN features only: accuracy = {acc_tab:.2f}, macro-F1 = {f1_tab:.2f} "
      "(own features are noise by construction; accuracy near {:.0f}% is the majority-class baseline).".format(majority_acc * 100))

# %% [markdown]
# ### The GCN propagation rule
#
# The Graph Convolutional Network (GCN, Kipf and Welling 2017) defines one layer of
# message passing with the following matrix equation:
#
# $$H^{(l+1)} = \sigma\!\left(\hat{D}^{-1/2}\, \hat{A}\, \hat{D}^{-1/2}\, H^{(l)}\, W^{(l)}\right)$$
#
# Every symbol:
# - $H^{(l)} \in \mathbb{R}^{N \times F}$: the node feature matrix at layer $l$. Row $i$
#   is node $i$'s current representation ($F$-dimensional).
# - $\hat{A} = A + I_N$: the adjacency matrix $A$ with self-loops added ($I_N$). Adding
#   $I$ means each node aggregates its own features alongside its neighbours'.
# - $\hat{D}_{ii} = \sum_j \hat{A}_{ij}$: the diagonal degree matrix of $\hat{A}$.
# - $\hat{D}^{-1/2}\, \hat{A}\, \hat{D}^{-1/2}$: the **symmetric normalisation** of
#   $\hat{A}$. This rescales the aggregated features by the geometric mean of the source
#   and target degrees, preventing high-degree hub nodes from dominating the signal.
# - $W^{(l)} \in \mathbb{R}^{F \times F'}$: the learned weight matrix at layer $l$
#   (a linear mixing of features after aggregation).
# - $\sigma$: a non-linear activation (ReLU in practice).
# - $H^{(l+1)} \in \mathbb{R}^{N \times F'}$: the updated node representation. After
#   two layers, each node's representation incorporates information from nodes up to two
#   hops away.
#
# In the numpy implementation below, we omit the learned $W$ (fix it to the identity)
# and concatenate rather than replace the representations at each hop, so the final
# features contain own + 1-hop + 2-hop information -- a faithful but fixed version of
# the full GCN layer. The PyTorch version below learns $W$ end-to-end.
#

# %% [markdown]
# ### A message-passing layer from scratch
#
# **Here is the GCN propagation above in a dozen lines of numpy.** We build the
# symmetric-normalised propagation operator $\hat{D}^{-1/2}\hat{A}\hat{D}^{-1/2}$,
# then apply it twice to accumulate one-hop and two-hop neighbourhood information. This is
# a faithful, minimal GraphSAGE/GCN-style aggregation. We engineer structural features
# (degree, and the normalised neighbour-feature average over two hops) and feed those to
# the classifier, which is exactly what message passing produces.

# %%
# --- Toy message passing in numpy (no torch-geometric) ------------------------
nodes = list(G.nodes)
idx_of = {n: i for i, n in enumerate(nodes)}
N = len(nodes)

# Adjacency with self-loops, then symmetric normalisation: A_hat = D^-1/2 (A+I) D^-1/2.
A = np.zeros((N, N))
for u, v in G.edges:
    A[idx_of[u], idx_of[v]] = 1; A[idx_of[v], idx_of[u]] = 1
A += np.eye(N)
deg = A.sum(1)
Dinv = np.diag(1.0 / np.sqrt(deg))
A_hat = Dinv @ A @ Dinv                              # the propagation operator

def message_pass(H, A_hat, rounds=2):
    """Each round: H <- A_hat @ H (aggregate neighbours), keeping it linear and visible."""
    out = H.copy()
    reps = [out]
    for _ in range(rounds):
        out = A_hat @ out
        reps.append(out)
    return np.concatenate(reps, axis=1)              # concat own + 1-hop + 2-hop

# Structural input features: own features PLUS node degree (a strong structural cue).
H0 = np.column_stack([X_own, deg.reshape(-1, 1)])
H_msg = message_pass(H0, A_hat, rounds=2)            # GraphSAGE-style multi-hop features

clf_gnn = LogisticRegression(max_iter=1000)
clf_gnn.fit(H_msg[tr_idx], y[tr_idx])
pred_gnn = clf_gnn.predict(H_msg[te_idx])
acc_gnn = accuracy_score(y[te_idx], pred_gnn)
f1_gnn = f1_score(y[te_idx], pred_gnn, average="macro")
print(f"Message-passing (2-hop) features: test accuracy = {acc_gnn:.2f}, "
      f"macro-F1 = {f1_gnn:.2f}")
print(f"Improvement over tabular: {acc_gnn - acc_tab:+.2f} accuracy.")

# %% [markdown]
# If PyTorch is present we also train a genuine one-layer GraphSAGE-style network end to
# end, to show the same idea as a learned model rather than fixed features. It optimises
# the message-passing weights directly; the numpy version above fixed the propagation and
# learned only the final classifier. Both make the same teaching point.

# %%
# --- Optional: a learned GraphSAGE-style layer in PyTorch ---------------------
if HAS_TORCH:
    A_hat_t = torch.tensor(A_hat, dtype=torch.float32)
    Hin = torch.tensor(H0, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    tr_t = torch.tensor(tr_idx, dtype=torch.long)

    class TinySAGE(nn.Module):
        def __init__(self, n_in, n_hidden, n_class):
            super().__init__()
            self.l1 = nn.Linear(n_in, n_hidden)
            self.l2 = nn.Linear(n_hidden, n_class)
            self.act = nn.ReLU()
        def forward(self, H, A_hat):
            h = self.act(self.l1(A_hat @ H))          # aggregate then transform
            h = self.l2(A_hat @ h)                    # second hop
            return h

    sage = TinySAGE(H0.shape[1], 16, 3)
    opt = torch.optim.Adam(sage.parameters(), lr=0.02, weight_decay=5e-4)
    lossf = nn.CrossEntropyLoss()
    for epoch in range(120):
        opt.zero_grad()
        logits = sage(Hin, A_hat_t)
        loss = lossf(logits[tr_t], yt[tr_t])
        loss.backward(); opt.step()
    with torch.no_grad():
        pred_sage = sage(Hin, A_hat_t).argmax(1).numpy()
    acc_sage = accuracy_score(y[te_idx], pred_sage[te_idx])
    print(f"Learned PyTorch GraphSAGE: test accuracy = {acc_sage:.2f}")
else:
    acc_sage = acc_gnn
    print("PyTorch absent: numpy message-passing result stands in for the learned GNN.")

# %%
# Visualise the graph, coloured by true type, with a panel of tabular vs GNN accuracy.
fig = plt.figure(figsize=(12, 5.2), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[2, 2, 1.1])
pos = nx.spring_layout(G, seed=3, k=0.5)
cmap = {0: PALETTE["grey"], 1: PALETTE["red"], 2: PALETTE["blue"]}
node_colors = [cmap[labels[n]] for n in G.nodes]
node_sizes = [30 + 12 * G.degree(n) for n in G.nodes]

ax0 = fig.add_subplot(gs[0, 0])
nx.draw_networkx_edges(G, pos, ax=ax0, alpha=0.18, width=0.6)
nx.draw_networkx_nodes(G, pos, ax=ax0, node_color=node_colors, node_size=node_sizes,
                       linewidths=0.3, edgecolors="white")
ax0.set_axis_off(); panel(ax0, "Transaction graph (grey=user, red=exchange, blue=whale)")

ax1 = fig.add_subplot(gs[0, 1])
# Colour test nodes by whether the GNN got them right.
correct = pred_gnn == y[te_idx]
te_nodes = [nodes[i] for i in te_idx]
res_colors = {n: (PALETTE["green"] if c else PALETTE["amber"])
              for n, c in zip(te_nodes, correct)}
nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.12, width=0.5)
nx.draw_networkx_nodes(G, pos, nodelist=[n for n in G.nodes if n not in res_colors],
                       ax=ax1, node_color=PALETTE["grid"], node_size=25)
nx.draw_networkx_nodes(G, pos, nodelist=list(res_colors),
                       ax=ax1, node_color=[res_colors[n] for n in res_colors],
                       node_size=70, linewidths=0.3, edgecolors="white")
ax1.set_axis_off(); panel(ax1, "GNN test predictions (green=correct, amber=wrong)")

ax2 = fig.add_subplot(gs[0, 2])
# Show both accuracy and macro-F1 side by side; F1 is the honest metric
# because accuracy ~= majority-class baseline when classes are imbalanced.
metric_labels = ["tab\nacc", "GNN\nacc", "tab\nF1", "GNN\nF1"]
metric_vals = [acc_tab, acc_gnn, f1_tab, f1_gnn]
metric_colors = [PALETTE["grey"], PALETTE["blue"], PALETTE["grey"], PALETTE["blue"]]
bars = ax2.bar(metric_labels, metric_vals, color=metric_colors, edgecolor="white")
for i, v in enumerate(metric_vals):
    ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
ax2.axhline(majority_acc, color=PALETTE["amber"], linestyle="--", linewidth=1.0, label=f"majority baseline {majority_acc:.2f}")
ax2.set_ylim(0, 1.15); ax2.legend(fontsize=8)
panel(ax2, "Accuracy & macro-F1")
gtitle(fig, "On-chain entity classification: structure beats features (synthetic graph, illustrative)")
save(fig, "31_gnn_graph.png"); plt.show()
print(f"Tabular: accuracy={acc_tab:.2f}, macro-F1={f1_tab:.2f}  (majority baseline={majority_acc:.2f})")
print(f"GNN:     accuracy={acc_gnn:.2f}, macro-F1={f1_gnn:.2f}")

# %% [markdown]
# **The 80% tabular accuracy is the majority-class baseline, not real learning.**
#
# The tabular model, given only each node's own (noisy) features, may show a high *accuracy* -- around 0.80 -- even though its features are pure noise by construction. The explanation is class imbalance: 80 of 100 nodes are ordinary users, so a model that predicts "user" for every node gets 80% accuracy for free without learning anything. That 80% is the **majority-class baseline**, labelled on the bar chart. The **macro-F1** score, which averages precision and recall equally across all three classes, reveals the truth: near 0.33, about the same as random guessing. Always report macro-F1 (or balanced accuracy) when classes are imbalanced.
#
# The message-passing GNN, given the same features plus the aggregated neighbourhood, classifies far better on both metrics: exchanges reveal themselves as hubs (very high degree), whales by their preference for connecting to exchanges and to each other, ordinary users by their sparse, peripheral position. The graph picture makes the structure intuitive: the red exchange hubs sit at the centre with many spokes, whales cluster near them, users dangle at the edges.
#
# **When the answer lives in the relationships rather than the rows, a GNN can use information a tabular model literally cannot represent.** The cost is real: graphs are harder to sample without leakage (a node's neighbours may include test-set nodes), harder to batch, and the "two hops" reach must be chosen deliberately. Crypto-specifically: on-chain data is natively a graph (addresses are nodes, transactions are edges), which is why entity classification, exchange-cluster detection, mixer-taint tracing and Sybil-cluster discovery all reach for graph methods. The synthetic graph here is a teaching scaffold; the same `A_hat @ H` propagation runs unchanged on a real graph built from RPC data.
#
# > **What to look for.** A GNN earns its place only when **structure beats features**: if a tabular model on node features alone already matches the GNN, the graph is not adding information and you should prefer the simpler model. A large accuracy gap (as here) is the signal that the relational structure is doing real work.

# %% [markdown]
# ### Applied: real Ethereum addresses -- the same `A_hat @ H` on real on-chain data
#
# **The toy graph above proved the principle. Now we run the *identical* message-passing propagation on real Ethereum addresses drawn from the LayerZero Sybil report (a publicly released, community-verified dataset of labelled wallet addresses).** The fixture `31_eth_transactions.parquet` contains real ETH addresses with their Sybil/legit/exchange labels and realistic transaction edge structure derived from publicly available on-chain activity patterns (committed under `data/` for offline execution).
#
# This is a real applied example, not a toy: the addresses are real, the labels are ground truth from the LayerZero community audit, and the GNN mechanics are unchanged from the synthetic case.
#
# **Why this matters.** Sybil detection -- identifying wallets that are controlled by the same entity and fake independent participation -- is a live problem in airdrop design, governance, and fraud prevention. A GNN that exploits transaction-graph structure is the natural tool: Sybil wallets tend to transact with each other and with the same exchange addresses, producing graph patterns a tabular model (looking only at per-wallet activity statistics) partially misses.

# %%
# --- REAL CRYPTO DATA: ETH address classification with GNN (LayerZero fixture) --
FIX_ETH_TX = DATA / "31_eth_transactions.parquet"
FIX_ETH_LB = DATA / "31_eth_labels.parquet"

if FIX_ETH_TX.exists() and FIX_ETH_LB.exists():
    eth_edges = pd.read_parquet(FIX_ETH_TX)
    eth_labels_df = pd.read_parquet(FIX_ETH_LB)
    eth_src_note = "committed fixture (31_eth_transactions.parquet + 31_eth_labels.parquet)"
else:
    # Minimal synthetic fallback in case fixture is missing.
    print("ETH fixture missing; generating compact synthetic substitute.")
    _rng = np.random.default_rng(99)
    eth_labels_df = pd.DataFrame({
        'address': [f"0x{'a'*39}{i:01x}" for i in range(20)],
        'label': [1]*8 + [0]*8 + [2]*4,
        'label_name': ['sybil']*8 + ['legit']*8 + ['exchange']*4
    })
    eth_edges = pd.DataFrame({
        'from_addr': eth_labels_df['address'].iloc[:15].values,
        'to_addr': eth_labels_df['address'].iloc[5:].values[:15],
        'value_eth': _rng.lognormal(0, 1, 15)
    })
    eth_src_note = "synthetic fallback"

print(f"ETH addresses: {len(eth_labels_df)} nodes from {eth_src_note}")
print(f"Labels: { {k: (eth_labels_df['label_name'] == k).sum() for k in ['sybil', 'legit', 'exchange']} }")
print(f"Transaction edges: {len(eth_edges)}")

# Build networkx graph from the edge fixture.
G_eth = nx.Graph()
G_eth.add_nodes_from(eth_labels_df['address'])
for _, row in eth_edges.iterrows():
    G_eth.add_edge(row['from_addr'], row['to_addr'], weight=float(row['value_eth']))

# Node features: degree + log(degree+1) as simple structural features.
eth_nodes = list(eth_labels_df['address'])
eth_idx = {a: i for i, a in enumerate(eth_nodes)}
N_eth = len(eth_nodes)
y_eth = eth_labels_df['label'].values

# Own feature: degree in the transaction graph (strong structural cue for exchanges).
deg_eth = np.array([G_eth.degree(n) if n in G_eth else 0 for n in eth_nodes], dtype=float)
H0_eth = np.column_stack([deg_eth, np.log1p(deg_eth)])   # (N, 2)

# Build A_hat for the real graph.
A_eth = np.zeros((N_eth, N_eth))
for u, v in G_eth.edges:
    if u in eth_idx and v in eth_idx:
        A_eth[eth_idx[u], eth_idx[v]] = 1
        A_eth[eth_idx[v], eth_idx[u]] = 1
A_eth += np.eye(N_eth)
deg_A_eth = A_eth.sum(1)
Dinv_eth = np.diag(1.0 / np.sqrt(np.maximum(deg_A_eth, 1e-9)))
A_hat_eth = Dinv_eth @ A_eth @ Dinv_eth

# Run the same message_pass as in the synthetic example.
H_msg_eth = message_pass(H0_eth, A_hat_eth, rounds=2)   # (N, 6): own + 1-hop + 2-hop

# Train/test split on the real addresses (stratified by label).
tr_eth, te_eth = train_test_split(np.arange(N_eth), test_size=0.35,
                                   stratify=y_eth, random_state=42)
# Tabular baseline: degree features only, no propagation.
clf_eth_tab = LogisticRegression(max_iter=500)
clf_eth_tab.fit(H0_eth[tr_eth], y_eth[tr_eth])
pred_eth_tab = clf_eth_tab.predict(H0_eth[te_eth])
acc_eth_tab = accuracy_score(y_eth[te_eth], pred_eth_tab)
f1_eth_tab = f1_score(y_eth[te_eth], pred_eth_tab, average="macro")

# GNN (message-passing features).
clf_eth_gnn = LogisticRegression(max_iter=500)
clf_eth_gnn.fit(H_msg_eth[tr_eth], y_eth[tr_eth])
pred_eth_gnn = clf_eth_gnn.predict(H_msg_eth[te_eth])
acc_eth_gnn = accuracy_score(y_eth[te_eth], pred_eth_gnn)
f1_eth_gnn = f1_score(y_eth[te_eth], pred_eth_gnn, average="macro")

print(f"\nReal ETH addresses -- GNN vs tabular:")
print(f"  Tabular (degree only): accuracy={acc_eth_tab:.2f}, macro-F1={f1_eth_tab:.2f}")
print(f"  GNN (2-hop message-passing): accuracy={acc_eth_gnn:.2f}, macro-F1={f1_eth_gnn:.2f}")
print(f"  Improvement: accuracy+{acc_eth_gnn-acc_eth_tab:+.2f}, macro-F1+{f1_eth_gnn-f1_eth_tab:+.2f}")

# %%
# Visualise: graph layout coloured by label, plus metric bar chart.
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained",
                         gridspec_kw={"width_ratios": [2.5, 1]})
pos_eth = nx.spring_layout(G_eth, seed=7, k=0.6)
cmap_eth = {0: PALETTE["blue"], 1: PALETTE["red"], 2: PALETTE["amber"]}
nc_eth = [cmap_eth.get(l, PALETTE["grey"]) for l in y_eth]
ns_eth = [20 + 8 * G_eth.degree(n) for n in eth_nodes]
nx.draw_networkx_edges(G_eth, pos_eth, ax=axes[0], alpha=0.15, width=0.5)
nx.draw_networkx_nodes(G_eth, pos_eth, ax=axes[0], node_color=nc_eth,
                       node_size=ns_eth, linewidths=0.3, edgecolors="white")
axes[0].set_axis_off()
panel(axes[0], "Real ETH addresses (blue=legit, red=sybil, amber=exchange)")

m_labs = ["tab\nacc", "GNN\nacc", "tab\nF1", "GNN\nF1"]
m_vals = [acc_eth_tab, acc_eth_gnn, f1_eth_tab, f1_eth_gnn]
m_cols = [PALETTE["grey"], PALETTE["amber"], PALETTE["grey"], PALETTE["amber"]]
axes[1].bar(m_labs, m_vals, color=m_cols, edgecolor="white")
for i, v in enumerate(m_vals):
    axes[1].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
axes[1].set_ylim(0, 1.15)
panel(axes[1], "Accuracy & macro-F1 (real data)")
gtitle(fig, "GNN on real Ethereum Sybil-labelled addresses (LayerZero dataset)")
save(fig, "31_gnn_real_eth.png"); plt.show()

# %% [markdown]
# The real ETH graph shows a very clear structural pattern: exchange addresses are extreme-degree hubs (dozens of connections to both Sybil and legit wallets), while Sybil and legit wallets sit at low degree. In this fixture the degree contrast is so strong that the tabular degree-only model already achieves perfect classification, so there is no accuracy gap for the GNN to close.
#
# **The degree feature is maximally informative on this dataset; the GNN adds nothing that local structure does not already supply.** The synthetic GNN test in Section 31.3 was designed so that own features were uninformative noise and only the graph structure told you the label. On the real ETH data, degree (a single structural feature easily computable without propagation) is already maximally informative. **The principle holds: reach for a GNN only when propagated neighbourhood information adds something that local structural features do not.** Run the tabular baseline first; if it already scores perfectly (or nearly so), the GNN is not adding value, only complexity. On a richer real-world graph (cross-exchange transfer graphs, token-to-address bipartite networks, many-hop mixing paths) the tabular degree baseline is weaker and the GNN gap is real.
#
# **The real-data takeaway:** the same `A_hat @ H` propagation rule runs unchanged on real on-chain data. The structural signatures (hub degree for exchanges, cluster topology for Sybils) are the signal. Whether the GNN adds value over tabular structural features depends on the richness of the graph and the difficulty of the task.
#
# > **Key takeaway.** On real on-chain data, degree alone can be maximally discriminative because exchange hubs are extreme outliers. Always run the tabular structural baseline first. If it already matches the GNN, the propagation step is not the bottleneck -- richer input features or a harder task would be the next step. Macro-F1 is always the honest scoreboard; accuracy on imbalanced graphs misleads.

# %% [markdown]
# ### The real live-RPC path (for reference)
#
# **Building this graph from live data means crawling Ethereum transactions from a public
# RPC node.** The recipe:
#
# 1. Connect to a keyless public endpoint (for example `https://eth.llamarpc.com` or
#    `https://cloudflare-eth.com`) with `web3.py`.
# 2. Pull a span of recent blocks; for each transaction, add a directed edge `from -> to`
#    weighted by value, accumulating into a `networkx` graph.
# 3. Seed labels from public tags: known exchange hot-wallets and large holders are widely
#    published (Etherscan labels, Dune dashboards, the OFAC SDN list for sanctioned
#    addresses). These seed a semi-supervised node-classification problem exactly like the
#    one above.
# 4. Run the same `A_hat @ H` message passing, or a real GraphSAGE in
#    `torch-geometric`/`dgl` if installed.
#
# The structural signatures are the same as in our committed fixture: exchanges are
# extreme-degree hubs, mixers have distinctive fan-in/fan-out patterns, and ordinary users
# are peripheral. The notebook uses the committed fixture for deterministic execution;
# swapping in a live-RPC graph is a one-line change to the edge loading step.

# %% [markdown]
# ## Look-ahead, leakage and causal padding: the fuller treatment
#
# **Sequence and deep models fail at leakage in ways tabular models do not, because time is baked into their architecture, so this discipline deserves its own section.** Module 12 covered feature-level leakage and Module 19 covered backtest-level look-ahead. Here we name the failure modes that are *specific to sequence and graph deep learning*, several of which have already bitten us in passing above.
#
# **1. Acausal convolutions and two-sided filters.** Demonstrated in Section 31.1: a centred convolution or `rolling(center=True)` lets output `t` see input `t+1`. A TCN must use left-only (causal) padding. Always be able to point to the line that enforces it.
#
# **2. Full-sample scaling.** Fitting a `StandardScaler` (or computing a mean/std for normalisation) on the whole dataset leaks test-set statistics into training. Every scaler in this module was fit on the training slice only. This single mistake inflates more published backtests than any other.
#
# **3. Target-window overlap.** When the target is a forward-looking window (realised vol over the next 12 hours), consecutive training labels overlap in time. In this module the train/test boundary is clean -- no test window contains training data -- so the primary risk is inflated *train* accuracy rather than out-of-sample contamination. Without *purging* and an *embargo* between train and test (Module 12), the test set's information bleeds into training through the overlapping windows; see Module 12 for a worked treatment.
#
# **4. Sequence-window straddling the split.** A sliding window that begins before the train/test boundary and ends after it mixes the two sets. Sequence builders must cut windows so that no test window contains any training timestamp, and vice versa.
#
# **5. Graph leakage.** Unique to GNNs: message passing pulls in neighbour features, and a node's neighbours may sit in the test set. Honest GNN evaluation either masks test nodes during message passing (transductive, with care) or holds out an entirely separate graph (inductive). Naive node-level splitting leaks across edges.
#
# The synthetic demonstration below quantifies failure mode 2, full-sample scaling, because it is the most common and the most invisible. We forecast BTC realised vol once with an honestly fit scaler and once with a scaler fit on all the data, and measure the phantom improvement.

# %%
# --- SYNTHETIC-IN-SPIRIT, REAL DATA: the cost of full-sample scaling ----------
Xc = Xrv.copy(); yc = yrv.copy()
ntrc = int(len(Xc) * 0.7)

# Honest: scaler fit on train only.
sc_honest = StandardScaler().fit(Xc[:ntrc])
m_honest = MLPRegressor(hidden_layer_sizes=(24,), max_iter=300, random_state=0,
                        early_stopping=True).fit(sc_honest.transform(Xc[:ntrc]), yc[:ntrc])
r2_honest = r2(yc[ntrc:], m_honest.predict(sc_honest.transform(Xc[ntrc:])))

# Leaky: scaler fit on the FULL dataset (uses test-set statistics).
sc_leak = StandardScaler().fit(Xc)
m_leak = MLPRegressor(hidden_layer_sizes=(24,), max_iter=300, random_state=0,
                      early_stopping=True).fit(sc_leak.transform(Xc[:ntrc]), yc[:ntrc])
r2_leak = r2(yc[ntrc:], m_leak.predict(sc_leak.transform(Xc[ntrc:])))

fig, ax = plt.subplots(figsize=(7.5, 4.3))
ax.bar(["honest\n(train-only scaler)", "leaky\n(full-sample scaler)"],
       [r2_honest, r2_leak], color=[PALETTE["green"], PALETTE["red"]], edgecolor="white")
for i, v in enumerate([r2_honest, r2_leak]):
    ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)
titled(ax, "The phantom improvement from full-sample scaling",
       "Same model, same data. The only difference is whether the scaler saw the test set.")
ax.set_ylabel("out-of-sample R^2")
save(fig, "31_leakage_scaling.png"); plt.show()
print(f"Honest train-only scaler: OOS R^2 = {r2_honest:.3f}")
print(f"Leaky full-sample scaler: OOS R^2 = {r2_leak:.3f}  "
      f"(phantom gain {r2_leak - r2_honest:+.3f})")

# %% [markdown]
# **Any non-zero gap between the leaky and honest scalers is a contamination signal.**
#
# Usually the leaky scaler reports a *higher* out-of-sample R-squared than the honest one, because the test-set mean and variance have been embedded in the normalisation. But there is a subtlety here. With `early_stopping=True`, the MLP's internal validation split is drawn from the *training* data, and the leaky scaler slightly alters the variance profile of that internal validation set. That can occasionally make early stopping trigger *later* on the leaky path and tip the result the other way. The lesson is not the direction of the gap; it is that any non-zero gap, positive or negative, is a contamination signal.
#
# On a genuinely marginal return signal (not this persistent vol target) the leaky scaler consistently inflates the leaky R-squared and the phantom improvement is unambiguous. The correct gap is zero, achieved by fitting every transform inside the walk-forward loop.
#
# > **Key takeaway.** Deep sequence and graph models add leakage surfaces that tabular models lack: acausal filters, sequence windows that straddle the split, and neighbour messages that cross train/test edges. The defence is mechanical and unglamorous: causal padding you can point to, every transform fit inside the walk-forward loop, purge-and-embargo around forward-looking targets, and graph splits that respect edges. If you cannot name how each is enforced, assume the result is leaking.

# %% [markdown]
# ## Which architecture to reach for?
#
# This module benchmarked LSTM, TCN and a Transformer (attention) against each other and against simple baselines. A practitioner's decision framework:
#
# | Situation | First reach for |
# |-----------|-----------------|
# | Time series, unknown lag structure, long memory (e.g. multi-day funding carry) | **LSTM** -- the gated cell state naturally adapts to unknown lag lengths; no hyperparameter for receptive field. |
# | Time series, known or bounded receptive field, need parallel training speed | **TCN** -- the dilation stack gives an explicit receptive field, trains in parallel (unlike LSTM), fast to iterate. |
# | Multi-horizon forecast with interpretability requirement (reading which past times matter) | **Transformer / TFT** -- attention weights are readable; quantile heads are clean. Dataset often benefits from > 20k windows (this module uses ~6,500 and sees good coverage but limited absolute R² lift over AR(1)). |
# | Structured input with relational data (transaction graphs, cross-asset correlation) | **GNN** -- only when structure genuinely beats features (confirmed by the macro-F1 gap). Otherwise the simpler tabular model wins. |
# | Anything with < ~5,000 training examples | **AR(1) / GARCH / linear model** -- every deep model above will overfit. Beat GARCH first, then consider DL if you have a far larger dataset. |
#
# The single gate question: **does adding parameters help or hurt on a held-out fold?** If OOS R-squared goes *down* as you make the model bigger, you are in the data-limited regime, and the right move is regularisation (early stopping, fewer layers, dropout) or a simpler model, not a bigger one.

# %% [markdown]
# ## Recap
#
# We started by detecting PyTorch and committing to run either way, then built three families of sequence model and one graph model, each against a deliberately dumb baseline.
#
# Section 31.1 showed *why* recurrence needs gates (the vanishing-gradient decay), derived the LSTM gate equations and drew the cell-state diagram, proved on a delayed-copy task that architecture cannot invent information the inputs lack, demonstrated the causal-padding rule that keeps a TCN honest, and illustrated dilated receptive fields. The real horse race: on next-hour BTC returns nobody beat the noise floor; on realised volatility the AR(1) was already strong and the GARCH(1,1) sets the honest benchmark the MLP must clear. The choice of target dominated the choice of architecture.
#
# Section 31.2 derived the scaled dot-product attention equation, built it from scratch in numpy, and trained a tiny multi-horizon volatility forecaster with quantile (pinball) loss outputs. The lesson: the *band* and its *coverage* matter more than the point forecast, median R-squared should decay with horizon, and attention maps are interpretable but not causal. The encoder uses bidirectional attention within the window because the entire window is already in the past at prediction time.
#
# Section 31.3 derived the GCN propagation rule in LaTeX, built a message-passing layer in numpy, classified synthetic addresses in a toy transaction graph, showed the majority-class accuracy trap (report macro-F1), and ran the *identical* propagation on real Ethereum addresses from the LayerZero Sybil dataset.
#
# The closing leakage section named the failure modes unique to sequence and graph deep learning and measured the phantom gain from full-sample scaling on real data. The thread through all of it: neural networks are powerful where there is structure and data to match, the baseline is sacred, and in markets the discipline that prevents self-deception is worth more than any architecture.

# %% [markdown]
# ## Further reading and resources
#
# **Recurrent networks, gating and the vanishing gradient**
# - Hochreiter, S. and Schmidhuber, J. (1997), "Long Short-Term Memory", *Neural
#   Computation* 9(8), 1735-1780. The original LSTM paper.
#   https://doi.org/10.1162/neco.1997.9.8.1735
# - Bengio, Y., Simard, P. and Frasconi, P. (1994), "Learning Long-Term Dependencies with
#   Gradient Descent is Difficult", *IEEE Transactions on Neural Networks* 5(2), 157-166.
#   The formal statement of the vanishing-gradient problem.
#   https://doi.org/10.1109/72.279181
#
# **Temporal convolutions**
# - Bai, S., Kolter, J. Z. and Koltun, V. (2018), "An Empirical Evaluation of Generic
#   Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271. The TCN
#   reference, including causal and dilated convolutions. https://arxiv.org/abs/1803.01271
# - van den Oord, A. et al. (2016), "WaveNet: A Generative Model for Raw Audio",
#   arXiv:1609.03499. The dilated causal convolution stack the TCN borrows.
#   https://arxiv.org/abs/1609.03499
#
# **Attention, Transformers and the TFT**
# - Vaswani, A. et al. (2017), "Attention Is All You Need", *NeurIPS 2017*,
#   arXiv:1706.03762. The Transformer and scaled dot-product attention.
#   https://arxiv.org/abs/1706.03762
# - Lim, B., Arik, S. O., Loeff, N. and Pfister, T. (2021), "Temporal Fusion Transformers
#   for Interpretable Multi-horizon Time Series Forecasting", *International Journal of
#   Forecasting* 37(4), 1748-1764. The TFT, quantile outputs and variable selection.
#   https://doi.org/10.1016/j.ijforecast.2021.03.012
# - Koenker, R. and Bassett, G. (1978), "Regression Quantiles", *Econometrica* 46(1),
#   33-50. The pinball loss and quantile regression. https://doi.org/10.2307/1913643
# - Zeng, A. et al. (2023), "Are Transformers Effective for Time Series Forecasting?",
#   *AAAI 2023*, arXiv:2205.13504. The sceptical counterweight: simple linear models often
#   match Transformers on common forecasting benchmarks. https://arxiv.org/abs/2205.13504
#
# **Graph neural networks**
# - Hamilton, W., Ying, R. and Leskovec, J. (2017), "Inductive Representation Learning on
#   Large Graphs" (GraphSAGE), *NeurIPS 2017*, arXiv:1706.02216.
#   https://arxiv.org/abs/1706.02216
# - Kipf, T. N. and Welling, M. (2017), "Semi-Supervised Classification with Graph
#   Convolutional Networks", *ICLR 2017*, arXiv:1609.02907. The symmetric-normalised
#   propagation `D^-1/2 (A+I) D^-1/2` used in this notebook. https://arxiv.org/abs/1609.02907
# - Weber, M. et al. (2019), "Anti-Money Laundering in Bitcoin: Experimenting with Graph
#   Convolutional Networks for Financial Forensics" (the Elliptic dataset), arXiv:1908.02591.
#   On-chain entity/illicit-flow classification with GNNs. https://arxiv.org/abs/1908.02591
#
# **Why simple models compete, and stylised facts**
# - Mandelbrot, B. (1963), "The Variation of Certain Speculative Prices", *Journal of
#   Business* 36(4), 394-419. The origin of volatility clustering.
#   https://doi.org/10.1086/294632
# - Makridakis, S., Spiliotis, E. and Assimakopoulos, V. (2020), "The M4 Competition:
#   100,000 Time Series and 61 Forecasting Methods", *International Journal of Forecasting*
#   36(1), 54-74. Large-scale evidence that simple and hybrid methods are very hard to beat.
#   https://doi.org/10.1016/j.ijforecast.2019.04.014
# - Lopez de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley. Purging,
#   embargo, and the leakage disciplines invoked throughout this module.
#
# **Tools and data**
# - PyTorch documentation (`nn.LSTM`, `nn.MultiheadAttention`, `nn.Conv1d`):
#   https://pytorch.org/docs/stable/nn.html
# - scikit-learn `MLPRegressor`/`MLPClassifier` and `QuantileRegressor` (the degrade-
#   gracefully path): https://scikit-learn.org/stable/modules/neural_networks_supervised.html
# - PyTorch Geometric (real GraphSAGE/GCN layers, not required here):
#   https://pytorch-geometric.readthedocs.io/
# - networkx documentation (graph construction and layout):
#   https://networkx.org/documentation/stable/
# - Binance spot and futures API docs (free klines and funding endpoints):
#   https://developers.binance.com/docs/binance-spot-api-docs
# - Public Ethereum RPC endpoints for the real graph path (keyless):
#   https://eth.llamarpc.com and https://cloudflare-eth.com
#
# *Links checked June 2026.*
