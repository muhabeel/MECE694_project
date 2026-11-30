import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def subject_self_vs_others(transfer_ba_df, weight_cosine_df):
    """One row per task and subject with:
      ba_own      : BA of the subject's model on the subject itself
      ba_others   : mean BA of the subject's model applied to every other subject
      cos_own     : cosine of the subject's LDA weights, half 1 vs half 2
      cos_others  : mean cosine between the subject's weights and every other subject's"""
    t = transfer_ba_df
    own = t[t.train_subject == t.test_subject].set_index(["task", "train_subject"])["ba"]
    oth = (t[t.train_subject != t.test_subject]
           .groupby(["task", "train_subject"])["ba"].mean())
    ba = pd.DataFrame({"ba_own": own, "ba_others": oth})
    ba.index.names = ["task", "subject"]

    w = weight_cosine_df
    within = w[w.subject_a == w.subject_b].set_index(["task", "subject_a"])["cosine"]
    between = w[w.subject_a != w.subject_b]
    # each between-subject pair counts for both of its subjects
    long = pd.concat([between.rename(columns={"subject_a": "subject"})[["task", "subject", "cosine"]],
                      between.rename(columns={"subject_b": "subject"})[["task", "subject", "cosine"]]])
    cos = pd.DataFrame({"cos_own": within,
                        "cos_others": long.groupby(["task", "subject"])["cosine"].mean()})
    cos.index.names = ["task", "subject"]
    return ba.join(cos, how="outer").reset_index()


def _paired_panel(ax, df, own, others, tasks, labels, colours, ylabel, chance=None,
                  scale=1.0, gap=0.9, header=str.upper):
    rng = np.random.default_rng(0)
    block = 2 + gap
    if chance is not None:
        ax.axhline(chance * scale, ls="--", lw=0.9, color="grey", zorder=1)
    for ti, t in enumerate(tasks):
        d = df[df.task == t].dropna(subset=[own, others])
        x0 = ti * block
        xs = {own: x0, others: x0 + 1}
        jit = rng.uniform(-0.06, 0.06, len(d))
        for (_, r), j in zip(d.iterrows(), jit):
            ax.plot([xs[own] + j, xs[others] + j], [r[own] * scale, r[others] * scale],
                    color="#999", lw=0.7, alpha=0.6, zorder=2)
        for col in (own, others):
            v = d[col].to_numpy() * scale
            ax.scatter(xs[col] + jit, v, s=18, color=colours[col], alpha=0.55,
                       linewidths=0, zorder=3)
            ax.errorbar(xs[col] + 0.22, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=7,
                        color=colours[col], mec="black", mew=0.8, elinewidth=1.4,
                        capsize=3, zorder=4)
        ax.text(x0 + 0.5, 1.01, header(t), transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10)
        if ti:
            ax.axvline(x0 - gap / 2 - 0.5, color="#bbb", lw=0.8)
    ax.set_xticks([ti * block + k for ti in range(len(tasks)) for k in (0, 1)],
                  [labels[c] for _ in tasks for c in (own, others)], fontsize=9)
    ax.set_xlim(-0.5, (len(tasks) - 1) * block + 1.6)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot_self_vs_others(transfer_ba_df, weight_cosine_df, chance=None, tasks=None,
                        out_dir=None, name="within_model_transfer"):
    """Left: BA of each subject's within model on itself vs on the other subjects.
    Right: cosine similarity of its LDA weights, half 1 vs half 2 of its own data vs
    other subjects' weights. One dot per subject; grey lines join the same subject;
    larger marker = mean over subjects (±1 SD).
    chance : chance-level BA drawn as a dashed line (e.g. 1/3 or 0.5); None = no line.
    Returns the figure and the per-subject table."""
    df = subject_self_vs_others(transfer_ba_df, weight_cosine_df)
    tasks = list(tasks or dict.fromkeys(df.task))
    c_own, c_oth = "tab:red", "tab:blue"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    _paired_panel(a1, df, "ba_own", "ba_others", tasks,
                  {"ba_own": "own\nsubject", "ba_others": "other\nsubjects"},
                  {"ba_own": c_own, "ba_others": c_oth},
                  "balanced accuracy (%)", chance=chance, scale=100)
    a1.set_ylim(0, 102)
    a1.set_title("Model applied to own vs other subjects", loc="left", fontsize=10, pad=18)
    _paired_panel(a2, df, "cos_own", "cos_others", tasks,
                  {"cos_own": "own\n(half 1 vs 2)", "cos_others": "other\nsubjects"},
                  {"cos_own": c_own, "cos_others": c_oth},
                  "cosine similarity of LDA weights")
    a2.set_ylim(-0.05 if df[["cos_own", "cos_others"]].min().min() >= 0 else -1.02, 1.02)
    a2.axhline(0, color="#ccc", lw=0.8, zorder=0)
    a2.set_title("LDA weight similarity", loc="left", fontsize=10, pad=18)

    handles = [Line2D([], [], color="grey", marker="o", ls="none", ms=4, alpha=0.6, label="one subject"),
               Line2D([], [], color="#999", lw=0.7, label="same subject"),
               Line2D([], [], color="grey", marker="o", ls="-", ms=6, mec="black", mew=0.8,
                      label="mean over subjects (±1 SD)")]
    if chance is not None:
        handles.append(Line2D([], [], color="grey", ls="--", lw=0.9, label=f"chance ({100 * chance:.0f}%)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, df


# ---------- cross-task transfer (MATB <-> PVT) per validation scheme ----------

def _norm_direction(s):
    a, b = [x.strip() for x in str(s).split("->")]
    return f"{a} → {b}"


def plot_cross_task_ba(ba_dfs, chance=None, out_dir=None, name="cross_task_ba", gap=0.7):
    """Cross-task transfer BA per scheme, labelled by direction ("MATB → PVT" = trained on
    MATB, tested on the PVT).

    ba_dfs : {scheme: dataframe with subject, direction, ba and the BA of a classifier
              trained on the test task itself (within_ba_test_task or test_task_ba)}.
    Bar = mean transfer BA, dots = subjects (both seeds/folds averaged per subject),
    orange dash = reference: mean BA of the classifier trained on the test task itself.
    Transfer at or above the reference, especially onto a task with nothing task-related
    to learn, means the classifier is tracking a day signal.
    Returns the figure and a table of transfer / reference means per scheme and direction."""
    rng = np.random.default_rng(0)
    schemes = list(ba_dfs)
    dirs = None
    rows, tables = [], []
    for s, d in ba_dfs.items():
        ref_col = "within_ba_test_task" if "within_ba_test_task" in d else "test_task_ba"
        d = d.assign(direction=d["direction"].map(_norm_direction))
        u = d.groupby(["direction", "subject"], as_index=False)[["ba", ref_col]].mean()
        u = u.rename(columns={ref_col: "ref"}).assign(scheme=s)
        tables.append(u)
        dirs = dirs or sorted(u["direction"].unique())
    t = pd.concat(tables, ignore_index=True)

    block = len(dirs) + gap
    fig, ax = plt.subplots(figsize=(1.35 * len(dirs) * len(schemes) + 1.6, 4.4),
                           layout="constrained")
    if chance is not None:
        ax.axhline(100 * chance, ls="--", lw=0.9, color="grey", zorder=1)
    ticks, ticklabels = [], []
    for si, s in enumerate(schemes):
        for di, dr in enumerate(dirs):
            x = si * block + di
            g = t[(t.scheme == s) & (t.direction == dr)]
            v, r = 100 * g["ba"].to_numpy(), 100 * g["ref"].mean()
            ax.bar(x, v.mean(), width=0.62, color="#9ec5f0", zorder=1)
            ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=22, color="#1f6fd1",
                       zorder=3, linewidths=0)
            ax.plot([x - 0.2, x + 0.2], [r, r], color="#f26b2b", lw=3, zorder=4,
                    solid_capstyle="butt")
            rows.append({"scheme": s, "direction": dr, "transfer_ba": v.mean() / 100,
                         "reference_ba": r / 100, "n": len(v)})
            ticks.append(x)
            ticklabels.append(dr)
        ax.text(si * block + (len(dirs) - 1) / 2, 1.02, s, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        if si:
            ax.axvline(si * block - gap / 2 - 0.5, color="#bbb", lw=0.8)
    ax.set_xticks(ticks, ticklabels, fontsize=9)
    ax.set_xlim(-0.6, (len(schemes) - 1) * block + len(dirs) - 0.4)
    ax.set_ylim(0, 102)
    ax.set_ylabel("held-out BA on the test task (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color="#9ec5f0", label="mean transfer BA"),
               Line2D([], [], color="#1f6fd1", marker="o", ls="none", ms=5, label="one subject"),
               Line2D([], [], color="#f26b2b", lw=3, label="reference: classifier trained on the test task")]
    if chance is not None:
        handles.append(Line2D([], [], color="grey", ls="--", lw=0.9, label=f"chance ({100 * chance:.0f}%)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, pd.DataFrame(rows)


def plot_cross_task_cosine(cos_dfs, value="cosine", ylabel="cosine of MATB vs PVT LDA weights",
                           ylim=(-1.02, 1.02), out_dir=None, name="cross_task_cosine", gap=0.7):
    """Cosine between MATB and PVT LDA weights per scheme: same subject / same fold vs
    different subjects / different folds. Every pair is a dot (no averaging), so the
    'different' column shows all off-diagonal pairs. Mean ± 1 SD beside each column.
    The cosine has no direction: one MATB model vs one PVT model.
    value / ylabel / ylim : column to plot and its axis, so the same layout works for
                            other pairwise measures (see plot_cross_task_score_corr)."""
    rng = np.random.default_rng(0)
    schemes = list(cos_dfs)
    block = 2 + gap
    fig, ax = plt.subplots(figsize=(2.1 * len(schemes) + 1.6, 4.2), layout="constrained")
    ax.axhline(0, color="#999", lw=0.8, ls="--", zorder=0)
    rows, ticks, ticklabels = [], [], []
    for si, s in enumerate(schemes):
        d = cos_dfs[s]
        a, b = (("matb_subject", "pvt_subject") if "matb_subject" in d else ("matb_fold", "pvt_fold"))
        unit = "subject" if "subject" in a else "fold"
        same, diff = d[d[a] == d[b]][value].to_numpy(), d[d[a] != d[b]][value].to_numpy()
        for j, (v, c, lab) in enumerate(((same, "#1f6fd1", f"same {unit}"),
                                         (diff, "#a9a9a9", f"different {unit}s"))):
            x = si * block + j
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=18, color=c, alpha=0.75,
                       linewidths=0, zorder=2)
            ax.errorbar(x + 0.3, v.mean(), yerr=v.std(ddof=1), fmt="o", color=c, mec="black",
                        mew=0.8, ms=7, elinewidth=1.4, capsize=3, zorder=3)
            rows.append({"scheme": s, "kind": lab, "mean": v.mean(), "sd": v.std(ddof=1), "n": len(v)})
            ticks.append(x)
            ticklabels.append(lab.replace(" ", "\n", 1))
        ax.text(si * block + 0.5, 1.02, s, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        if si:
            ax.axvline(si * block - gap / 2 - 0.5, color="#bbb", lw=0.8)
    ax.set_xticks(ticks, ticklabels, fontsize=9)
    ax.set_xlim(-0.6, (len(schemes) - 1) * block + 1.8)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], color="grey", marker="o", ls="none", ms=4, alpha=0.75,
                      label="one MATB–PVT model pair"),
               Line2D([], [], color="grey", marker="o", ls="-", ms=6, mec="black", mew=0.8,
                      label="mean (±1 SD)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, pd.DataFrame(rows)


def plot_cross_task_score_corr(corr_dfs, out_dir=None, name="cross_task_score_corr", **kwargs):
    """Correlation between the scores of the MATB and the PVT classifier, same fold vs
    different folds, per scheme. corr_dfs: {scheme: dataframe with matb_fold, pvt_fold
    (or matb_subject, pvt_subject) and score_corr}. Same layout as plot_cross_task_cosine.
    Unlike the weight cosine, this compares what the classifiers output, so it is not
    pulled to 0 when two models use different features."""
    return plot_cross_task_cosine(corr_dfs, value="score_corr",
                                  ylabel="correlation of MATB vs PVT classifier scores",
                                  out_dir=out_dir, name=name, **kwargs)