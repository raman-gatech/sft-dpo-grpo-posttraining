"""Assemble the static GitHub Pages site for the SFT vs. DPO vs. GRPO study."""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FIGURES = [
    "fig1_main_comparison.png",
    "fig2_pipeline.png",
    "fig3_grpo_ablation.png",
    "fig4_failure_modes.png",
    "phase2/fig5_passk_scaling.png",
    "phase2/fig6_rlvr_ablation_dynamics.png",
    "phase2/fig7_ood_and_forgetting.png",
    "phase2/fig8_wave3_extensions.png",
]


def build_site(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in ("index.html", "styles.css", "app.js"):
        shutil.copy2(ROOT / "site" / name, output_dir / name)

    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for rel_name in FIGURES:
        src = ROOT / "figures" / rel_name
        if not src.exists():
            raise FileNotFoundError(f"Missing figure: {src}")
        shutil.copy2(src, assets_dir / Path(rel_name).name)

    report_pdf = ROOT / "docs" / "VeriRL_Technical_Report.pdf"
    if report_pdf.exists():
        shutil.copy2(report_pdf, assets_dir / report_pdf.name)

    (output_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Built static site in {output_dir} ({len(list(output_dir.rglob('*')))} entries)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    build_site(args.output_dir.resolve())


if __name__ == "__main__":
    main()
