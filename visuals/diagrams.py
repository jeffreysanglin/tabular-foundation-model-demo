"""Teaching diagrams for the demo notebook.

Each function draws one explanatory figure with matplotlib and returns it. The diagrams illustrate ideas
(the pipeline, the causal graph, column tags, two-axis attention, the binned output); they do not run the model.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# Palette (matches data/example_prior_generator.ipynb)
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
CONTEXT_FILL, QUERY_FILL = "#dbe8f8", "#fbe3d9"


# -------------------------------------------------------------------------------------
# Small drawing helpers
# -------------------------------------------------------------------------------------

def _canvas(width, height, ncols=1):
    """A figure with ncols blank panels on the light surface colour."""
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), facecolor=SURFACE, squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
    return fig, list(axes.flat)


def _box(ax, x, y, text, w=2.6, h=1.0, fill="white", size=10):
    """A rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                facecolor=fill, edgecolor=TEXT_2, linewidth=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=TEXT)


def _arrow(ax, start, end, color=TEXT_2, rad=0.0, shrink=0, lw=1.4):
    """An arrow from start to end; rad bends it, shrink (in points) stops it short of both ends."""
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=shrink, shrinkB=shrink,
                                connectionstyle=f"arc3,rad={rad}"))


# -------------------------------------------------------------------------------------
# 0. The goal
# -------------------------------------------------------------------------------------

def pipeline():
    """Train once on synthetic tables; then predict on any new table in one forward pass."""
    fig, (ax,) = _canvas(13, 4.4)
    step = 3.3
    top = ["Prior:\nrandom causal graphs", "Millions of\nsynthetic tables",
           "Train the transformer\n(once)", "Pretrained model\n(weights frozen)"]
    bottom = ["New real table:\ncontext rows (y known)\nquery rows (y hidden)",
              "One forward pass\n(no training, no fitting)", "A predicted distribution\nfor every hidden y"]
    for i, text in enumerate(top):
        _box(ax, 1.5 + step * i, 3.0, text, w=2.8, h=1.1, fill=CONTEXT_FILL)
        if i:
            _arrow(ax, (1.5 + step * (i - 1) + 1.45, 3.0), (1.5 + step * i - 1.45, 3.0))
    for i, text in enumerate(bottom):
        _box(ax, 1.5 + step * i, 0.8, text, w=2.8, h=1.25, fill=QUERY_FILL)
        if i:
            _arrow(ax, (1.5 + step * (i - 1) + 1.45, 0.8), (1.5 + step * i - 1.45, 0.8))
    _arrow(ax, (1.5 + step * 3, 2.42), (1.5 + step + 0.4, 1.45), rad=-0.2)        # the frozen model runs here
    ax.text(0.1, 3.75, "Pretraining (done once)", fontsize=11, color=TEXT_2, weight="bold")
    ax.text(0.1, 1.68, "Using the model (any new table)", fontsize=11, color=TEXT_2, weight="bold")
    ax.set(xlim=(0, 13), ylim=(0, 4))
    ax.set_axis_off()
    return fig


# -------------------------------------------------------------------------------------
# 1. The causal-graph prior
# -------------------------------------------------------------------------------------

def _dag_layout(parents):
    """Position each node by its depth (longest path from a root), spread vertically within a depth."""
    depth = []
    for node_parents in parents:                       # parents always have smaller indices, so depth is ready
        depth.append(1 + max((depth[p] for p in node_parents), default=-1))
    pos = {}
    for d in set(depth):
        nodes = [j for j, dj in enumerate(depth) if dj == d]
        zigzag = 0.35 * (-1) ** d if len(nodes) == 1 else 0.0       # keeps a chain from lying on one line
        for k, j in enumerate(nodes):
            pos[j] = (d, (len(nodes) - 1) / 2 - k + zigzag)
    return pos


def dag(parents, features=(), target=None, ax=None, title=None):
    """Draw a causal graph. parents[j] lists the nodes that cause node j; X nodes are blue, y is orange."""
    fig = None
    if ax is None:
        fig, (ax,) = _canvas(7, 4)
    pos = _dag_layout(parents)
    for j, node_parents in enumerate(parents):
        for p in node_parents:
            span = pos[j][0] - pos[p][0]                                 # edges that skip a level bend more
            _arrow(ax, pos[p], pos[j], shrink=13, rad=0.1 + 0.25 * (span - 1) * (-1) ** p, lw=1.1)
    for j, (x, y) in pos.items():
        fill = BLUE if j in features else ORANGE if j == target else "white"
        ax.scatter(x, y, s=650, color=fill, edgecolor=TEXT_2, zorder=3)
        ax.text(x, y, str(j), ha="center", va="center", fontsize=10, zorder=4,
                color="white" if fill != "white" else TEXT)
        role = f"X{list(features).index(j) + 1}" if j in features else "y" if j == target else ""
        if role:
            ax.text(x, y - 0.3, role, ha="center", va="top", fontsize=10, weight="bold",
                    color=BLUE if role != "y" else ORANGE)
    xs, ys = zip(*pos.values())
    ax.set(xlim=(min(xs) - 0.6, max(xs) + 0.6), ylim=(min(ys) - 0.8, max(ys) + 0.6))
    ax.set_title(title or "Causal graph: arrows point from cause to effect", color=TEXT, loc="left", fontsize=11)
    ax.set_axis_off()
    return fig


def node_to_numbers():
    """How one node's column is computed from its parents' columns."""
    fig, (ax,) = _canvas(13, 3.4)
    steps = ["Parent columns:\nx₁, x₂, …\n(one value per row)", "Weighted sum\n+ bias\nw₁x₁ + w₂x₂ + b",
             "Activation f:\nidentity, tanh, ReLU,\nsine or square", "Rescale\nto mean 0, SD 1 (normalize)",
             "Add noise\nε ~ N(0, σ²)\nper row", "Output: This node's\ncolumn in\nthe dataset"]
    for i, text in enumerate(steps):
        fill = CONTEXT_FILL if i in (0, 5) else "white"
        _box(ax, 1.1 + 2.15 * i, 1.2, text, w=1.95, h=1.35, fill=fill, size=9.5)
        if i:
            _arrow(ax, (1.1 + 2.15 * (i - 1) + 0.98, 1.2), (1.1 + 2.15 * i - 0.98, 1.2))
    ax.text(6.5, 2.55, r"$x_j = \mathrm{rescale}\left(f\left(\sum_i w_i\, x_i + b\right)\right) + \varepsilon$",
            ha="center", fontsize=14, color=TEXT)
    ax.text(6.5, 0.1, "w, b and f are drawn once per table (one hidden rule); ε is drawn for every row. "
            "Root nodes (no parents) are random noise.", ha="center", fontsize=9.5, color=TEXT_2)
    ax.set(xlim=(0, 13), ylim=(0, 3))
    ax.set_axis_off()
    return fig


# -------------------------------------------------------------------------------------
# 2. Column identity vs positional encoding
# -------------------------------------------------------------------------------------

def positional_vs_column_tags(n_positions=8, n_cols=4, dim=32, seed=0):
    """Positional encodings are fixed and ordered; column tags are random and redrawn every pass."""
    rng = np.random.default_rng(seed)
    pos = np.arange(n_positions)[:, None]
    freq = 1 / 10000 ** (np.arange(0, dim, 2) / dim)
    pe = np.zeros((n_positions, dim))
    pe[:, 0::2], pe[:, 1::2] = np.sin(pos * freq), np.cos(pos * freq)     # Vaswani et al. (2017)

    fig, axes = _canvas(15, 3.6, ncols=3)
    labels = [f"X{i + 1}" for i in range(n_cols - 1)] + ["y"]
    panels = [(pe, [str(p) for p in range(n_positions)], "Positional encoding (language models)\n"
                                                         "fixed: position 3 always gets the same pattern"),
              (rng.standard_normal((n_cols, dim)), labels, "Column tags, pass 1\nrandom: says which column, not where"),
              (rng.standard_normal((n_cols, dim)), labels, "Column tags, pass 2\nredrawn: no order to learn")]
    for ax, (values, ticks, title) in zip(axes, panels):
        ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5)
        ax.set_yticks(range(len(ticks)), ticks)
        ax.set_title(title, color=TEXT, loc="left", fontsize=10.5)
        ax.set_xlabel("vector element", color=TEXT_2)
    axes[0].set_ylabel("token position", color=TEXT_2)
    axes[1].set_ylabel("column", color=TEXT_2)
    fig.tight_layout()
    return fig


# -------------------------------------------------------------------------------------
# 3. Two-axis attention
# -------------------------------------------------------------------------------------

def _table_grid(ax, n_rows, n_context, n_cols):
    """Draw a table of cells: context rows blue, query rows orange, hidden y shown as '?'. Returns cell centres."""
    centre = lambda r, c: (c + 0.5, n_rows - r - 0.5)
    for r in range(n_rows):
        for c in range(n_cols):
            fill = CONTEXT_FILL if r < n_context else QUERY_FILL
            ax.add_patch(Rectangle((c, n_rows - r - 1), 1, 1, facecolor=fill, edgecolor="white", lw=2))
            if c == n_cols - 1 and r >= n_context:
                ax.text(*centre(r, c), "?", ha="center", va="center", fontsize=12, color=ORANGE, weight="bold")
        ax.text(-0.15, n_rows - r - 0.5, f"row {r + 1}", ha="right", va="center", fontsize=9, color=TEXT_2)
    for c in range(n_cols):
        ax.text(c + 0.5, n_rows + 0.15, "y" if c == n_cols - 1 else f"X{c + 1}", ha="center", va="bottom",
                fontsize=10, weight="bold", color=TEXT)
    ax.text(n_cols + 0.15, n_rows - n_context / 2, "context\n(y known)", va="center", fontsize=9, color=BLUE)
    ax.text(n_cols + 0.15, (n_rows - n_context) / 2, "query\n(y hidden)", va="center", fontsize=9, color=ORANGE)
    ax.set(xlim=(-1.1, n_cols + 1.4), ylim=(-0.3, n_rows + 0.7), aspect="equal")
    ax.set_axis_off()
    return centre


def _outline(ax, centre, r, c, color, lw=2.6):
    x, y = centre(r, c)
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor=color, lw=lw, zorder=3))


def two_axis_attention(n_rows=8, n_context=5, n_cols=3, row=6, col=2):
    """One layer, seen from one hidden y cell: first across its row, then down its column (context rows only)."""
    fig, axes = _canvas(12, 5.2, ncols=2)
    titles = ["1. Across features: the cell attends to\nevery cell in its own row",
              "2. Across rows: the cell attends to its own\ncolumn, in the context rows only"]
    for step, (ax, title) in enumerate(zip(axes, titles)):
        #Draw in the middle pixel of the cell.
        centre = _table_grid(ax, n_rows, n_context, n_cols)
        keys = [(row, c) for c in range(n_cols)] if step == 0 else [(r, col) for r in range(n_context)]
        qx, qy = centre(row, col)
        for r, c in keys:
            _outline(ax, centre, r, c, BLUE)
            if (r, c) == (row, col):
                continue
            x, y = centre(r, c)
            if step == 0:                                    # arcs above the row, from each X cell to y
                _arrow(ax, (x, y + 0.3), (qx - 0.1, qy + 0.3), color=BLUE, rad=-0.45, lw=1.2)
            else:                                            # arcs left of the column, from each context y cell
                _arrow(ax, (x - 0.3, y), (qx - 0.3, qy + 0.1), color=BLUE, rad=0.12 * (row - r), lw=1.2)
        if step == 1:                                        # other query rows are never keys
            for r in range(n_context, n_rows):
                if r != row:
                    x, y = centre(r, col)
                    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, hatch="///",
                                           edgecolor=TEXT_2, lw=0, zorder=2))
        _outline(ax, centre, row, col, ORANGE, lw=3.2)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    fig.text(0.5, 0.02, "Orange: the query cell (a hidden y). Blue: the keys it attends to. Hatched: other query "
             "rows, never keys.\n"
             "Step 1's output feeds step 2, so the context y cells already carry their own row's X values.",
             ha="center", fontsize=9.5, color=TEXT_2)
    return fig


def attention_patterns(n_rows=6, n_context=4, n_cols=3):
    """Which cell (key) each cell (query) may attend to: full attention vs the two axes. Cells are in row order."""
    L = n_rows * n_cols
    row, col = np.divmod(np.arange(L), n_cols)                          # each token's row and column
    patterns = {
        f"Full attention: every cell sees every cell\n{L} × {L} = {L * L} pairs":
            np.ones((L, L), bool),
        f"Across features: same row only\n{n_rows} rows × {n_cols}² = {n_rows * n_cols ** 2} pairs":
            row[:, None] == row[None, :],
        f"Across rows: same column, context rows only\n{n_cols} cols × {n_rows} × {n_context} = "
        f"{n_cols * n_rows * n_context} pairs":
            (col[:, None] == col[None, :]) & (row[None, :] < n_context),
    }
    fig, axes = _canvas(15, 5.4, ncols=3)
    cmap = plt.matplotlib.colors.ListedColormap([GRID, BLUE])
    ticks = np.arange(n_cols / 2 - 0.5, L, n_cols)
    for ax, (title, allowed) in zip(axes, patterns.items()):
        ax.imshow(allowed, cmap=cmap, vmin=0, vmax=1)
        for b in np.arange(n_cols, L, n_cols) - 0.5:                     # row boundaries
            ax.axhline(b, color="white", lw=1)
            ax.axvline(b, color="white", lw=1)
        ax.set_xticks(ticks, [f"r{i + 1}" for i in range(n_rows)])
        ax.set_yticks(ticks, [f"r{i + 1}" for i in range(n_rows)])
        ax.set(xlabel="key cell (grouped by row)", ylabel="query cell (grouped by row)")
        ax.set_title(title, color=TEXT, loc="left", fontsize=10.5)
    fig.text(0.5, 0.01, f"Blue = allowed. {n_rows} rows ({n_context} context) × {n_cols} columns. "
             "Two-axis cost grows like n·d·(n + d) instead of (n·d)².", ha="center", fontsize=9.5, color=TEXT_2)
    return fig


# -------------------------------------------------------------------------------------
# 4. The binned output
# -------------------------------------------------------------------------------------

def binning(n_bins=64, clip_sd=5.0, context_mean=4200.0, context_sd=800.0):
    """How to read the binned head's 64 probabilities when there are two likely values (illustrative numbers)."""
    edges = np.linspace(-clip_sd, clip_sd, n_bins + 1)
    # bin width and midpoints
    centres, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    # mock data for a bimodal distribution
    density = 0.6 * np.exp(-0.5 * ((centres + 1.0) / 0.45) ** 2) + 0.4 * np.exp(-0.5 * ((centres - 1.2) / 0.5) ** 2)
    probs = density / density.sum()
    mean = (probs * centres).sum()
    sd = np.sqrt((probs * (centres - mean) ** 2).sum())

    # The likely values: the two peaks, and how much probability lies on each side of the dip between them
    peaks = [i for i in range(1, n_bins - 1) if probs[i] >= probs[i - 1] and probs[i] > probs[i + 1]
             and probs[i] > 0.2 * probs.max()]
    dip = peaks[0] + int(np.argmin(probs[peaks[0]:peaks[1] + 1]))
    masses = [probs[:dip].sum(), probs[dip:].sum()]

    # Most likely 68%: the highest bins, added until they hold 68% of the probability (may be two separate regions)
    order = np.argsort(probs)[::-1]
    keep = np.zeros(n_bins, bool)
    keep[order[:np.searchsorted(np.cumsum(probs[order]), 0.68) + 1]] = True

    fig, (ax,) = _canvas(12, 5)
    for k, i in enumerate(np.flatnonzero(keep)):
        ax.axvspan(centres[i] - width / 2, centres[i] + width / 2, color=GRID, zorder=0,
                   label="most likely 68% of values" if k == 0 else None)
    ax.bar(centres, probs, width=width * 0.92, color=BLUE, label="binned head: probability per bin")
    grid = np.linspace(-clip_sd, clip_sd, 400)
    gauss = np.exp(-0.5 * ((grid - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) * width
    ax.plot(grid, gauss, color=TEXT_2, ls="--", lw=1.4, label="a Gaussian with the same mean and SD")
    ax.axvline(mean, color=TEXT_2, ls=":", lw=1.5, label="mean: falls between the peaks")
    for i, mass in zip(peaks, masses):
        ax.annotate(f"likely value\n{centres[i] * context_sd + context_mean:,.0f} ({mass:.0%})",
                    xy=(centres[i], probs[i]), xytext=(centres[i], probs[i] + 0.012), ha="center",
                    fontsize=9, color=ORANGE, weight="bold", arrowprops=dict(arrowstyle="-", color=ORANGE))
    ax.set(xlim=(-3.5, 3.5), ylim=(0, probs.max() * 1.35), xlabel="normalised units", ylabel="probability")
    ax.secondary_xaxis("top", functions=(lambda z: z * context_sd + context_mean,
                                         lambda v: (v - context_mean) / context_sd))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"Illustration: Binned head: {n_bins} bins of {width:.3f} SD over ±{clip_sd:g} SD give a histogram "
                 "(mock data) for each hidden cell", color=TEXT, loc="left", fontsize=11, pad=34)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig
