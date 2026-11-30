"""Copy the figures of the application to the paper and draw the version of the profiles without k-means
(panel (a): profile of the clinical diagnosis; panel (b): profile of the IMFCM clusters)."""
import io
import shutil
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
APP_DIR = PAPER_DIR.parent
sys.path.insert(0, str(APP_DIR))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import core as C  # noqa: E402
import figures as fg  # noqa: E402

COPIES = {"m_selection": "thyroid_m_selection", "imfcm_weights": "thyroid_weights",
          "interpretation_coherence": "thyroid_coherence", "memberships": "thyroid_memberships"}


def main():
    for src, dst in COPIES.items():
        shutil.copyfile(C.FIG_DIR / f"{src}.png", PAPER_DIR / f"{dst}.png")

    df, _ = C.load(log=True)
    names = list(C.STATES.values())
    Xdf = pd.DataFrame(C.standardize(df), columns=C.FEATURES)
    true_prof = Xdf.groupby(df["state"].to_numpy()).mean().reindex(names)
    prof = pd.read_csv(C.TAB_DIR / "interpretation_profiles_z.csv", index_col=0).reindex(names)[C.FEATURES]

    with plt.rc_context(fg.SCATTER_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(2 * (fg.SCATTER_PANEL + 0.5) + 0.6, 2.3))
        for ax, (t, d) in zip(axes, (("(a) Clinical diagnosis", true_prof), ("(b) IMFCM clusters", prof))):
            fg._heat(ax, d.to_numpy(), names, [C.LABELS[c] for c in C.FEATURES], "{:.2f}", "RdBu_r", True)
            ax.set_title(t, fontsize=9, pad=6)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    (PAPER_DIR / "thyroid_profiles.png").write_bytes(buf.getvalue())


if __name__ == "__main__":
    main()
