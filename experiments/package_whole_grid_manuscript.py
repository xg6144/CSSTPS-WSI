"""Package the portable LaTeX manuscript, figures and study-level supplementary data."""

import hashlib
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pmf.encoder import sha256_file
from .cam17_cohort import EXTERNAL
from .train import atomic_json
from .whole_grid_data import OUTPUT, ROOT


def package():
    stem = "pmf_budgeted_wsi_manuscript_2026-11-19"
    sources = [ROOT / "docs" / (stem + suffix) for suffix in (".tex", ".pdf")]
    internal = ("protocol.json", "training_information_control.json", "design.json", "development_summary.csv",
                "development_by_seed.csv", "development_predictions.csv", "development_paired.csv", "tile_reach_summary.csv",
                "common_teacher_summary.csv", "development_decision.json", "verification.json",
                "legacy_candidate_support.json", "legacy_candidate_support.csv", "raw_timing/paired.csv")
    exported = ("protocol.json", "model_lock.json", "predictions_lock.json", "segmentation_protocol.json",
                "controls_protocol.json", "joint_timing_protocol.json", "environment.json", "download.json",
                "froc.csv", "froc_paired.csv", "froc_centers.csv", "per_slide_lesions.csv", "lesion_matches.json",
                "classification.csv", "classification_paired.csv", "slide_predictions.csv", "result.json", "verification.json",
                "segmentation/lock.json", "segmentation/blind_hashes.json", "segmentation/per_slide.csv",
                "segmentation/summary.csv", "segmentation/paired.csv", "controls/paired.csv",
                "controls/positive_weight_replay.json", "controls/per_slide.csv", "joint_timing/paired.csv",
                "manuscript_values.tex", "observed_roi_example.pdf", "lesion_comparison.pdf")
    sources.extend(OUTPUT / name for name in internal)
    sources.extend(EXTERNAL / name for name in exported)
    # Public subject identifiers and hashes suffice for readers to reconstruct the case-control cohort.
    import pandas as pd
    cohort = pd.read_csv(EXTERNAL / "cohort.csv").drop(columns=["image_path", "mask_path", "feature_path"])
    readme = """Budgeted observation of lymph-node metastases with predictive morphology fields

The manuscript source compiles in the extracted directory with two runs of
pdflatex docs/pmf_budgeted_wsi_manuscript_2026-11-19.tex
The compiled PDF is also in docs.

whole_grid_field_v1 contains the CAMELYON16 development experiment.
cam17_micro_field_v1 contains the locked CAMELYON17 micro-versus-negative localization study.
Development and external hypotheses, independent experimental units, supervision and budgets are defined in their respective protocol files.
The segmentation and additional selector comparisons are secondary analyses.
The two CSV files named paired.csv under segmentation and controls identify their endpoint in the column names.
Patient and slide identifiers in the cohort are public CAMELYON identifiers.
SHA256SUMS lists the archive members. Checkpoint hashes refer to the trained research workspace.
"""
    output = ROOT / "docs/pmf_budgeted_wsi_supplement_2026-11-19.zip"
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
            hashes = {}
            for path in sources:
                name = str(path.relative_to(ROOT))
                z.write(path, name)
                hashes[name] = sha256_file(path)
            extra = {"README.txt": readme, "external_cohort.csv": cohort.to_csv(index=False)}
            for name, content in extra.items():
                raw = content.encode()
                z.writestr(name, raw)
                hashes[name] = hashlib.sha256(raw).hexdigest()
            z.writestr("SHA256SUMS", "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())))
        with ZipFile(temp) as z:
            if z.testzip() is not None:
                raise IOError("Supplement archive failed integrity verification")
            for key, expected in hashes.items():
                if hashlib.sha256(z.read(key)).hexdigest() != expected:
                    raise IOError("Supplement member content changed")
        temp.chmod(0o644)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    atomic_json(EXTERNAL / "submission_artifacts.json", {"pdf_sha256": sha256_file(sources[1]),
                "supplement_sha256": sha256_file(output), "members": len(hashes) + 1, "sent_externally": False})


if __name__ == "__main__":
    package()
