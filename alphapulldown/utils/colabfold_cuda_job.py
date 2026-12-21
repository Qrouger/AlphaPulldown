"""AlphaFold 3 job files for the colabfold-cuda binaries.

The ``cf-af2`` and ``cf-af3`` binaries of https://github.com/sokrypton/colabfold-cuda
take exactly one structured input: an AlphaFold 3 job file whose chains carry their
alignments inline. This module turns an AlphaPulldown object to model into that file.

Two things here are easy to get wrong in a way nothing reports:

* **The alignments must be the object's own.** The binaries search the ColabFold
  MMseqs2 server when a chain carries no alignment, so a chain whose MSA failed to
  translate does not fail: it is quietly folded from a different alignment than
  AlphaPulldown prepared, or from none at all. Every chain therefore carries an
  explicit ``unpairedMsa``/``pairedMsa``, and a chain whose query row does not match
  its own sequence is rejected rather than written.
* **A homo-oligomer is several chains, not one.** AlphaPulldown repeats an interactor
  per copy; each copy becomes its own chain with its own id, and shares the
  alignment of the interactor it came from.
"""

from __future__ import annotations

import dataclasses
import json
import string
from pathlib import Path
from typing import Any, Mapping, Sequence

from alphapulldown.utils.af2_to_af3_msa import (
    translate_af2_individual_chain_features_to_af3_msas_with_stats,
)

# The AlphaFold 3 job dialect these files are written in. Only the fields every
# version understands are used (protein chains, inline MSAs, no templates), so the
# lowest version is the honest one to declare.
JOB_DIALECT = "alphafold3"
JOB_VERSION = 1


class JobBuildError(ValueError):
    """An object to model cannot be expressed as a colabfold-cuda job."""


def chain_id(index: int) -> str:
    """``A``..``Z``, then ``AA``, ``AB``... as AlphaFold 3 names chains."""
    if index < 0:
        raise ValueError(f"A chain index is never negative: {index}.")
    letters = string.ascii_uppercase
    if index < len(letters):
        return letters[index]
    first, second = divmod(index - len(letters), len(letters))
    if first >= len(letters):
        raise JobBuildError(
            f"{index + 1} chains is more than this job writer names (702)."
        )
    return letters[first] + letters[second]


@dataclasses.dataclass(frozen=True)
class JobChain:
    """One protein chain of a job, with the alignments it will be folded on."""

    sequence: str
    unpaired_msa: str
    paired_msa: str


def _a3m_query_row(a3m: str) -> str | None:
    """The first sequence of an A3M, with its insertions dropped, or None if empty."""
    rows: list[str] = []
    for line in a3m.splitlines():
        if line.startswith(">"):
            if rows:
                break
            continue
        rows.append(line.strip())
    if not rows:
        return None
    return "".join(rows).replace("-", "").upper()


def _check_query_row(a3m: str, sequence: str, *, what: str, chain: str) -> None:
    """Reject an alignment whose query row is not this chain's own sequence.

    An A3M whose first row belongs to another chain pairs every later row against the
    wrong columns. AlphaFold reports nothing: it folds the chain on an alignment of a
    different protein.
    """
    query = _a3m_query_row(a3m)
    if query is None:
        return
    if query != sequence.upper():
        raise JobBuildError(
            f"The {what} of chain {chain} starts with a sequence that is not the "
            f"chain's own ({len(query)} residues against {len(sequence)}). Folding it "
            "would align every row against the wrong columns."
        )


def chains_from_interactors(
    interactors: Sequence[Any],
) -> list[JobChain]:
    """One :class:`JobChain` per interactor, alignments translated from AF2 features.

    ``interactors`` are AlphaPulldown ``MonomericObject``/``ChoppedObject`` instances,
    repeated for a homo-oligomer. Their AlphaFold 2 feature dictionaries hold the
    per-chain ``msa`` and ``msa_all_seq`` rows, which is what AlphaFold 3 needs as
    ``unpairedMsa`` and ``pairedMsa``.
    """
    if not interactors:
        raise JobBuildError("A job needs at least one chain.")

    sequences: list[str] = []
    feature_dicts: list[Mapping[str, object]] = []
    for position, interactor in enumerate(interactors):
        sequence = getattr(interactor, "sequence", None)
        if not sequence:
            raise JobBuildError(
                f"Chain {chain_id(position)} carries no sequence "
                f"({type(interactor).__name__})."
            )
        feature_dict = getattr(interactor, "feature_dict", None)
        if not isinstance(feature_dict, Mapping):
            raise JobBuildError(
                f"Chain {chain_id(position)} ({sequence[:8]}...) carries no feature "
                "dictionary, so its alignment cannot be translated. Create its "
                "features first."
            )
        sequences.append(str(sequence))
        feature_dicts.append(feature_dict)

    translation = translate_af2_individual_chain_features_to_af3_msas_with_stats(
        chain_feature_dicts=feature_dicts,
        chain_sequences=sequences,
    )

    chains: list[JobChain] = []
    for position, (sequence, msas) in enumerate(
        zip(sequences, translation.chain_msas, strict=True)
    ):
        name = chain_id(position)
        _check_query_row(msas.unpaired_msa, sequence, what="unpaired MSA", chain=name)
        _check_query_row(msas.paired_msa, sequence, what="paired MSA", chain=name)
        chains.append(
            JobChain(
                sequence=sequence,
                unpaired_msa=msas.unpaired_msa,
                paired_msa=msas.paired_msa,
            )
        )
    return chains


def build_job(
    *,
    name: str,
    chains: Sequence[JobChain],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """The AlphaFold 3 job dictionary for these chains."""
    if not chains:
        raise JobBuildError("A job needs at least one chain.")
    if not seeds:
        raise JobBuildError("A job needs at least one model seed.")

    sequences = [
        {
            "protein": {
                "id": chain_id(position),
                "sequence": chain.sequence,
                # Both fields are always written. A missing one is not an empty
                # alignment to the binaries: it is a request to search for one.
                "unpairedMsa": chain.unpaired_msa,
                "pairedMsa": chain.paired_msa,
                "templates": [],
            }
        }
        for position, chain in enumerate(chains)
    ]
    return {
        "name": name,
        "dialect": JOB_DIALECT,
        "version": JOB_VERSION,
        "modelSeeds": [int(seed) for seed in seeds],
        "sequences": sequences,
    }


def write_job(job: Mapping[str, Any], path: Path) -> Path:
    """Write ``job`` as JSON, creating its directory. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    return path


def job_sequences(job: Mapping[str, Any]) -> list[str]:
    """Each protein chain's sequence, in the job's own chain order."""
    sequences: list[str] = []
    for entry in job.get("sequences", ()):
        protein = entry.get("protein") if isinstance(entry, Mapping) else None
        if isinstance(protein, Mapping) and protein.get("sequence"):
            sequences.append(str(protein["sequence"]))
    return sequences
