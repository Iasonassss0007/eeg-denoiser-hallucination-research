"""Build a flat, self-contained arXiv LaTeX submission archive (`writing/arxiv_submission.tar.gz`)."""

import io
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGS = ("fig1_headline.pdf", "fig2_mechanism.pdf", "fig3_detection_bci.pdf")


def main():
    tex = (HERE / "preprint.tex").read_text(encoding="utf-8")
    for fn in FIGS:
        tex = tex.replace(f"../figures/{fn}", fn)

    bbl_path = HERE / "preprint.bbl"
    if not bbl_path.exists():
        raise SystemExit("Missing writing/preprint.bbl; run tectonic with --keep-intermediates first.")

    out_tar = HERE / "arxiv_submission.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        tex_bytes = tex.encode("utf-8")
        ti = tarfile.TarInfo("preprint.tex")
        ti.size = len(tex_bytes)
        tf.addfile(ti, io.BytesIO(tex_bytes))

        tf.add(bbl_path, arcname="preprint.bbl")
        tf.add(HERE / "references.bib", arcname="references.bib")
        for fn in FIGS:
            tf.add(ROOT / "figures" / fn, arcname=fn)

    print(f"Built {out_tar} ({out_tar.stat().st_size:,} bytes) with members:")
    with tarfile.open(out_tar, "r:gz") as tf:
        for m in tf.getmembers():
            print(f"  {m.name:36} {m.size:10,d} B")


if __name__ == "__main__":
    main()
