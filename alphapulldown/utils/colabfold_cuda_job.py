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
* **``cf-af2`` reads those alignments from files, not from the job.** AlphaFold 2 and
  AlphaFold 3 merge an alignment differently, so ``cf-af2`` refuses a job carrying
  AlphaFold 3's inline rows rather than folding on a merge that is not its own. The
  same rows are written out as A3M files by :func:`write_chain_alignments` and named
  with ``--a3m``/``--paired-a3m``, which keeps the fold on AlphaPulldown's own MSAs
  instead of a fresh search.
* **``--paired-a3m`` is read row by row, and the job's ``pairedMsa`` is not paired.**
  A chain's ``pairedMsa`` holds its UniProt rows in its own order; AlphaFold 3 pairs
  them by the species in their headers, where ``cf-af2`` takes row *i* of one chain as
  the partner of row *i* of the next. Handing it those rows as they stand pairs
  unrelated organisms and costs the complex the co-evolution signal it is folded for.
  The paired rows therefore come from the multimer's own merged MSA, which
  AlphaPulldown has already paired with AlphaFold's own code; without one, the chains
  are folded unpaired rather than mis-paired.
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
    split_af2_complex_msa_into_chain_a3ms,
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


@dataclasses.dataclass(frozen=True)
class ChainAlignment:
    """One chain copy's sequence and the two alignments a fold may be run on."""

    sequence: str
    unpaired_msa: str
    paired_msa: str


def chain_alignments(job: Mapping[str, Any]) -> list[ChainAlignment]:
    """Every chain copy's alignments, in the job's own chain order.

    A protein whose ``id`` is a list is several copies of one chain sharing one
    alignment, which is how AlphaFold 3 writes a homo-oligomer; the binaries count
    the copies, so each is one entry here.
    """
    alignments: list[ChainAlignment] = []
    for entry in job.get("sequences", ()):
        protein = entry.get("protein") if isinstance(entry, Mapping) else None
        if not isinstance(protein, Mapping) or not protein.get("sequence"):
            continue
        identifier = protein.get("id")
        copies = len(identifier) if isinstance(identifier, (list, tuple)) else 1
        chain = ChainAlignment(
            sequence=str(protein["sequence"]),
            unpaired_msa=str(protein.get("unpairedMsa") or ""),
            paired_msa=str(protein.get("pairedMsa") or ""),
        )
        alignments.extend([chain] * max(1, copies))
    return alignments


def complex_chain_a3ms(
    *, feature_dict: Any, sequences: Sequence[str]
) -> tuple[tuple[str, str], ...] | None:
    """``(paired, unpaired)`` A3M per chain from a multimer's merged MSA, or None.

    ``feature_dict`` is a :class:`MultimericObject`'s own: the merged complex MSA
    AlphaPulldown paired, deduplicated and cropped with AlphaFold's code, which is the
    only place a paired row's partner is known. None where there is no such MSA -- a
    single chain, or an object carrying one chain's features alone -- and the caller
    then folds the chains unpaired.
    """
    if not isinstance(feature_dict, Mapping) or len(sequences) < 2:
        return None
    merged_msa = feature_dict.get("msa")
    asym_id = feature_dict.get("asym_id")
    if merged_msa is None or asym_id is None:
        return None
    try:
        split = split_af2_complex_msa_into_chain_a3ms(
            merged_msa,
            list(sequences),
            num_alignments=feature_dict.get("num_alignments"),
            deletion_matrix=(
                feature_dict.get("deletion_matrix")
                if feature_dict.get("deletion_matrix") is not None
                else feature_dict.get("deletion_matrix_int")
            ),
            asym_id=asym_id,
        )
    except (ValueError, KeyError) as error:
        raise JobBuildError(
            f"The merged MSA of this complex cannot be split by chain: {error}"
        ) from error
    return tuple((chain.paired_a3m, chain.unpaired_a3m) for chain in split)


def write_chain_alignments(
    *, job: Mapping[str, Any], directory: Path, stem: str, feature_dict: Any = None
) -> tuple[str, ...]:
    """Write the job's own alignments as A3M files, for a binary that reads those.

    ``cf-af2`` takes one alignment per chain copy in ``--a3m`` and a complex's paired
    rows in ``--paired-a3m``, and merges them as AlphaFold-Multimer does. The rows
    written are the job's own, so the fold uses the MSAs AlphaPulldown prepared
    rather than a search of its own.

    The rows come from the multimer's merged MSA where there is one, since that is
    where AlphaPulldown has already paired them; the job's own ``pairedMsa`` is not
    paired row by row and is never written as if it were.

    A chain whose own rows are empty is written as its query row alone, because the
    binaries count the files against the chains and read a missing one as a request to
    search. The paired rows are written for a complex only: AlphaFold 2 pairs nothing
    in a single chain.

    Returns the flags naming the files, or ``()`` when the job carries no alignment at
    all -- there is then nothing to name, and the job itself is not refused.
    """
    chains = chain_alignments(job)
    if not any(chain.unpaired_msa or chain.paired_msa for chain in chains):
        return ()
    merged = complex_chain_a3ms(
        feature_dict=feature_dict, sequences=[chain.sequence for chain in chains]
    )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    unpaired_paths: list[str] = []
    paired_paths: list[str] = []
    for position, chain in enumerate(chains):
        name = f"{stem}.{chain_id(position)}"
        unpaired = directory / f"{name}.a3m"
        if merged is not None:
            paired_text, unpaired_text = merged[position]
        else:
            # Only the merged MSA knows which row pairs with which, so without one the
            # chain is folded on its own rows alone.
            paired_text, unpaired_text = "", chain.unpaired_msa
        unpaired.write_text(
            unpaired_text or f">query\n{chain.sequence}\n", encoding="utf-8"
        )
        unpaired_paths.append(str(unpaired))
        if paired_text:
            paired = directory / f"{name}.paired.a3m"
            paired.write_text(paired_text, encoding="utf-8")
            paired_paths.append(str(paired))
        else:
            # An empty field, so the files still line up with the chains: this chain
            # has no paired rows, the chains after it do.
            paired_paths.append("")

    for written in (*unpaired_paths, *paired_paths):
        if "," in written:
            raise JobBuildError(
                f"{written} holds a comma, which separates one alignment from the "
                "next on the binary's command line. Fold from a directory whose path "
                "has none."
            )

    flags = [f"--a3m={','.join(unpaired_paths)}"]
    if any(paired_paths):
        flags.append(f"--paired-a3m={','.join(paired_paths)}")
    return tuple(flags)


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
