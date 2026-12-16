"""Regenerate the final report from exported predictions, without Drive or a GPU."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
TEAL, RED = "#007d80", "#d94d29"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def read(file):
    with (ROOT / "results" / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / name, dpi=155, bbox_inches="tight")
    plt.close(fig)


def analyze():
    rows = read("test_predictions.csv")
    valid = [r for r in rows if r["inside"] == "True"]
    print(f"{len(valid)} in frame, {len(rows)-len(valid)} outside the image")
    xy = np.array([[float(r[k]) for k in ("gt_x", "gt_y", "pred_x", "pred_y")]
                   for r in valid])
    delta = xy[:, 2:] - xy[:, :2]
    error = np.linalg.norm(delta, axis=1)
    view = np.array([r["view"] for r in valid])
    source = np.array([r["source"] for r in valid])
    correct = view == np.array([r["predicted_view"] for r in valid])
    hits = correct & (error <= 1)
    np.testing.assert_allclose(error, [float(r["error_mm"]) for r in valid], atol=1e-5)
    summary = read("summary.csv")
    with (OUT / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(summary[0].keys())
        for group in summary:
            s, v = group["source"], group["view"]
            mask = ((source == s) | (s == "All")) & ((view == v) | (v == "All"))
            e = error[mask]
            metrics = [len(e), 100*correct[mask].mean(), e.mean(), np.median(e),
                       np.percentile(e, 95), *np.abs(delta[mask]).mean(axis=0),
                       hits[mask].sum(), 100*hits[mask].mean()]
            np.testing.assert_allclose(metrics, list(map(float, list(group.values())[2:])),
                                       atol=1e-5, err_msg=f"{s} {v}")
            writer.writerow([s, v, *metrics])
            print(f"{s:9} {v:13} {metrics[-2]}/{len(e)} joint success ({metrics[-1]:.2f}%)")

    for s in ("Crop", "Original"):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
        for row, v in enumerate(("transverse", "longitudinal")):
            mask = (source == s) & (view == v)
            for j, label in enumerate(("Lateral from center", "Depth from top")):
                ax = axes[row, j]
                a = xy[mask][:, [j, j+2]]
                lim = [a.min(), a.max()]
                ax.plot(lim, lim, "--", color="#172939", label="Perfect agreement")
                for ok, color, name in [(True, TEAL, "Correct view"), (False, RED, "Wrong view")]:
                    pts = xy[mask & (correct == ok)]
                    ax.scatter(pts[:, j], pts[:, j+2], color=color, alpha=.48,
                               s=8, label=f"{name} ({len(pts)})")
                ax.set(title=f"{s} · {v} · {label}", xlabel="Ground truth (mm)",
                       ylabel="Prediction (mm)")
                ax.legend(fontsize=8)
        save(fig, s.lower()+".png")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for v, color in zip(("transverse", "longitudinal"), (TEAL, RED)):
        e = np.sort(error[view == v])
        ax.step(e, 100*np.arange(1, len(e)+1)/len(e), color=color, label=v)
    ax.axvline(1, linestyle="--", color="gray")
    ax.set(xscale="log", title="Localization error", xlabel="2D distance (mm)",
           ylabel="Windows within distance (%)")
    ax.legend()
    matrix = np.array([[sum((view == v) & (correct == (v == p)))
                        for p in ("transverse", "longitudinal")]
                       for v in ("transverse", "longitudinal")])
    bx.imshow(matrix, cmap="Blues")
    for (i, j), n in np.ndenumerate(matrix):
        bx.text(j, i, str(n), ha="center", color="white" if i == j else "black")
    for fn in (bx.set_xticks, bx.set_yticks):
        fn([0, 1], ["Transverse", "Longitudinal"])
    bx.set(title="View classification", xlabel="Prediction", ylabel="Ground truth")
    save(fig, "errors.png")

    hist = read("training_history.csv")
    epochs = [int(r["epoch"]) for r in hist]
    best = epochs[np.argmin([float(r["selection_score"]) for r in hist])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for ax, (key, title) in zip(axes, [("loss", "Training loss"), ("val_mm", "Validation error (mm)"),
                                      ("success_pct", "Validation joint success (%)")]):
        ax.plot(epochs, [float(r[key]) for r in hist], color=TEAL)
        ax.axvline(best, color=RED, ls="--", label=f"Selected epoch {best}")
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=8)
    save(fig, "training.png")
    print("Verified all groups against summary.csv. Figures saved in", OUT)


if __name__ == "__main__":
    analyze()
