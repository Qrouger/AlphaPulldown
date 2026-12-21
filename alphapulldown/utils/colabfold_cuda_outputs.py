"""Reading colabfold-cuda's outputs, and republishing them where AlphaPulldown looks.

``cf-af2`` and ``cf-af3`` both write AlphaFold 3's output layout: the structure, a
``*_confidences.json`` (per-atom pLDDT, the PAE matrix, token ids) and a
``*_summary_confidences.json`` (pTM, ipTM, mean pLDDT). AlphaPulldown's analysis, and
HInt's scoring on top of it, read two different layouts:

* the AlphaFold 3 one, by the ``*_model.cif`` / ``<job>_confidences.json`` names; and
* the AlphaFold 2 one, by ``ranking_debug.json``, ``ranked_0.pdb`` and
  ``result_<model>.pkl``, whose pickle carries ``plddt``, ``iptm``,
  ``predicted_aligned_error`` and optionally ``distogram``.

This module publishes either, so the scoring code downstream does not change.

The one conversion worth stating: a result pickle's ``distogram`` holds *logits*,
which every consumer turns into probabilities with a softmax. The binaries write the
probabilities themselves. Their log is written as the logits, because a softmax of
``log(p)`` is ``p`` again: the round trip is exact up to the float32 rounding of the
log, so a distance map drawn from it is the binary's own.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import json
import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# AlphaFold 2's distogram head: 64 bins between these breaks, so 63 edges. Consumers
# insert a leading 0 to get one value a bin. From AlphaFold's config.py
# (`model.heads.distogram`), unchanged since AlphaFold 2's release.
DISTOGRAM_FIRST_BREAK = 2.3125
DISTOGRAM_LAST_BREAK = 21.6875
DISTOGRAM_NUM_BINS = 64


class OutputError(ValueError):
    """A fold's outputs are missing or cannot be read."""


@dataclasses.dataclass(frozen=True)
class FoldOutputs:
    """What one colabfold-cuda fold wrote, as paths."""

    structure: Path
    confidences: Path
    summary_confidences: Path
    distogram: Path | None = None

    @classmethod
    def locate(cls, out_path: Path) -> "FoldOutputs":
        """The outputs of a fold run with ``--out=out_path``.

        The binaries name every other output after the structure, so the stem of
        ``out_path`` decides them all.
        """
        out_path = Path(out_path)
        stem = out_path.with_suffix("")
        confidences = stem.with_name(f"{stem.name}_confidences.json")
        summary = stem.with_name(f"{stem.name}_summary_confidences.json")
        missing = [
            str(path)
            for path in (out_path, confidences, summary)
            if not path.is_file()
        ]
        if missing:
            raise OutputError(
                "The fold did not write " + ", ".join(missing) + ". The binary "
                "reports a refusal as one 'Error:' line and a nonzero exit; check its "
                "log before reading this as a crash."
            )
        distogram = stem.with_name(f"{stem.name}_distogram.npy")
        return cls(
            structure=out_path,
            confidences=confidences,
            summary_confidences=summary,
            distogram=distogram if distogram.is_file() else None,
        )

    def read_confidences(self) -> dict[str, Any]:
        return json.loads(self.confidences.read_text(encoding="utf-8"))

    def read_summary(self) -> dict[str, Any]:
        return json.loads(self.summary_confidences.read_text(encoding="utf-8"))


def per_residue_plddt_from_pdb(pdb_path: Path) -> np.ndarray:
    """Per-residue pLDDT, read from the CA atoms' B-factors.

    The confidences JSON carries pLDDT per *atom*; AlphaFold 2's result pickle carries
    it per *residue*, and that is what the consumers index with their CA indices. The
    CA B-factor of each residue is that residue's value in both AlphaFold 2 and the
    colabfold-cuda ports, so this reads it rather than averaging atoms, which would
    quietly change the number for a residue with a missing side chain.
    """
    values: list[float] = []
    with Path(pdb_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[12:16].strip() != "CA":
                continue
            try:
                values.append(float(line[60:66]))
            except ValueError as error:
                raise OutputError(
                    f"{pdb_path} has a CA line whose B-factor is not a number: "
                    f"{line.rstrip()}"
                ) from error
    if not values:
        raise OutputError(f"{pdb_path} holds no CA atom, so it carries no pLDDT.")
    return np.asarray(values, dtype=np.float32)


def distogram_from_probabilities(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """An AlphaFold 2-style ``distogram`` entry from the binaries' probabilities."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 3:
        raise OutputError(
            f"A distogram is (tokens, tokens, bins); this one is {probabilities.shape}."
        )
    bins = probabilities.shape[-1]
    if bins != DISTOGRAM_NUM_BINS:
        raise OutputError(
            f"The distogram has {bins} bins where AlphaFold 2's consumers expect "
            f"{DISTOGRAM_NUM_BINS}; its bin edges would be wrong."
        )
    # log(p) as the logits: softmax(log p) == p. Clipped so an exactly-zero bin gives
    # a very negative logit rather than -inf, which would make the softmax NaN.
    logits = np.log(np.clip(probabilities, 1e-30, None)).astype(np.float32)
    bin_edges = np.linspace(
        DISTOGRAM_FIRST_BREAK, DISTOGRAM_LAST_BREAK, DISTOGRAM_NUM_BINS - 1
    ).astype(np.float32)
    return {"logits": logits, "bin_edges": bin_edges}


def _ranking_confidence(summary: Mapping[str, Any]) -> tuple[float, float, float]:
    """``(ptm, iptm, 0.8 * iptm + 0.2 * ptm)``; ipTM is 0 for a single chain."""
    ptm = summary.get("ptm")
    iptm = summary.get("iptm")
    ptm_value = float(ptm) if ptm is not None else 0.0
    if iptm is None:
        # A monomer has no interface, so AlphaFold 2 ranks it on pTM alone.
        return ptm_value, 0.0, ptm_value
    iptm_value = float(iptm)
    return ptm_value, iptm_value, 0.8 * iptm_value + 0.2 * ptm_value


def write_af2_style_outputs(
    *,
    outputs: FoldOutputs,
    output_dir: Path,
    model_name: str,
    sequences: Sequence[str],
    compress_pickle: bool = False,
) -> dict[str, Path]:
    """Publish one fold as AlphaFold 2's layout: ranking, ranked PDB, result pickle.

    Returns the paths written, keyed by role. ``model_name`` names the model in
    ``ranking_debug.json`` and in the pickle's file name, as AlphaFold 2 does.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    confidences = outputs.read_confidences()
    summary = outputs.read_summary()
    ptm, iptm, ranking_confidence = _ranking_confidence(summary)

    ranked = output_dir / "ranked_0.pdb"
    if outputs.structure.resolve() != ranked.resolve():
        ranked.write_bytes(outputs.structure.read_bytes())

    pae = confidences.get("pae")
    if pae is None:
        raise OutputError(
            f"{outputs.confidences} carries no 'pae' matrix, so the interface cannot "
            "be scored."
        )
    result: dict[str, Any] = {
        "plddt": per_residue_plddt_from_pdb(ranked),
        "predicted_aligned_error": np.asarray(pae, dtype=np.float32),
        "ptm": np.float32(ptm),
        "iptm": np.float32(iptm),
        "ranking_confidence": float(ranking_confidence),
        "seqs": list(sequences),
        # Named so a reader of these files can tell them from AlphaFold 2's own.
        "predictor": "colabfold-cuda",
    }
    if outputs.distogram is not None:
        result["distogram"] = distogram_from_probabilities(np.load(outputs.distogram))

    suffix = ".pkl.gz" if compress_pickle else ".pkl"
    pickle_path = output_dir / f"result_{model_name}{suffix}"
    opener = gzip.open if compress_pickle else open
    with opener(pickle_path, "wb") as handle:  # type: ignore[operator]
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)

    ranking_path = output_dir / "ranking_debug.json"
    ranking_path.write_text(
        json.dumps(
            {
                "order": [model_name],
                "iptm+ptm": {model_name: ranking_confidence},
                "ptm": {model_name: ptm},
                "iptm": {model_name: iptm},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    written = {
        "ranked_0": ranked,
        "result_pickle": pickle_path,
        "ranking_debug": ranking_path,
    }
    return written


def write_af3_style_outputs(
    *,
    outputs: FoldOutputs,
    output_dir: Path,
    job_name: str,
) -> dict[str, Path]:
    """Publish one fold as AlphaFold 3's layout: ``<job>_model.cif`` and its JSONs.

    AlphaFold 3 names the structure ``<job>_model.cif`` while its confidence files
    keep the bare job name, and consumers find the JSONs by stripping ``_model`` from
    the structure's name. A fold run with ``--out=<job>.cif`` already writes the two
    JSONs under that name, so only the structure is renamed.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{job_name}_model.cif"
    if outputs.structure.resolve() != model_path.resolve():
        model_path.write_bytes(outputs.structure.read_bytes())
        if outputs.structure.parent.resolve() == output_dir.resolve():
            outputs.structure.unlink()

    written = {"model": model_path}
    for role, source in (
        ("confidences", outputs.confidences),
        ("summary_confidences", outputs.summary_confidences),
    ):
        target = output_dir / f"{job_name}_{role}.json"
        if source.resolve() != target.resolve():
            target.write_bytes(source.read_bytes())
        written[role] = target

    summary = outputs.read_summary()
    _, _, ranking_score = _ranking_confidence(summary)
    ranking_path = output_dir / "ranking_scores.csv"
    with ranking_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "sample", "ranking_score"])
        writer.writerow(["0", "0", ranking_score])
    written["ranking_scores"] = ranking_path
    return written
