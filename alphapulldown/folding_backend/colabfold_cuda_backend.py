"""Structure prediction through the colabfold-cuda binaries.

`colabfold-cuda <https://github.com/sokrypton/colabfold-cuda>`_ reimplements
AlphaFold 2, AlphaFold 3 and the models built on it as native CUDA programs, with no
JAX or PyTorch at run time. This backend folds AlphaPulldown's objects through those
binaries instead of through the Python implementations, and republishes their outputs
where AlphaPulldown's analysis already looks for them, so nothing downstream changes.

What this backend is and is not:

* It is **not** a port of AlphaPulldown to C++. Feature creation, MSA pairing,
  analysis and scoring stay exactly as they are. Only inference moves.
* The binaries carry their own weights, in int8, and compute in f16/bf16 (and FP8 on
  cards that have it). **Predictions are therefore close to, but not identical to,
  the Python implementations'**, and the two must not be mixed inside one comparison.
  Their own accuracy tables state how far each model lands from its reference.
* Folds of several objects in one call go through the binaries' ``--batch`` mode, so
  the weights are loaded and CUDA started once for the whole batch rather than once
  per fold. That is most of a small fold's cost.

Memory, which is why this path exists for long complexes: ``cf-af3`` takes
``--memory=<GB>``, which holds a fold to that much device memory and brings in its
memory-saving paths (blocked triangle multiplication, chunked attention, a bf16 pair,
the trunk's pair parked in host memory) sooner. Those paths are what let a long
complex fold on a small card at all.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import os
import shlex
import shutil
import subprocess
import time
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence

from absl import logging

from alphapulldown.folding_backend.folding_backend import FoldingBackend
from alphapulldown.utils.colabfold_cuda_job import (
    JobBuildError,
    build_job,
    chains_from_interactors,
    job_sequences,
    write_chain_alignments,
    write_job,
)
from alphapulldown.utils.colabfold_cuda_outputs import (
    FoldOutputs,
    OutputError,
    write_af2_style_outputs,
    write_af3_style_outputs,
)

# The AlphaFold 2 checkpoints `cf-af2` carries. A model outside this set is folded by
# `cf-af3`, which carries AlphaFold 3 and the models built on it.
AF2_MODELS = frozenset(
    {f"model_{index}_ptm" for index in range(1, 6)}
    | {f"model_{index}_multimer_v3" for index in range(1, 6)}
)

AF2_BINARY = "cf-af2"
AF3_BINARY = "cf-af3"

# What a fold writes, by layout. 'af2' publishes ranking_debug.json, ranked_0.pdb and
# a result pickle; 'af3' publishes <job>_model.cif and its confidence JSONs.
LAYOUTS = ("af2", "af3")

#: Lines of the binary's own output carried in a refusal.
TAIL_LINES = 80

# AlphaPulldown names a model family where the binaries name a checkpoint. A family
# reaching this backend means no checkpoint was asked for, so it becomes that
# family's own: the binaries refuse a name they do not carry, which would otherwise
# surface as a refusal about "multimer" that says nothing about the real cause.
FAMILY_TO_MODEL = {
    "multimer": "model_1_multimer_v3",
    "monomer_ptm": "model_1_ptm",
    "monomer": "model_1_ptm",
}


class ColabFoldCudaError(RuntimeError):
    """A colabfold-cuda binary could not be found, or refused a fold."""


@dataclasses.dataclass(frozen=True)
class CfRunner:
    """A resolved binary and the settings every fold in this batch shares."""

    binary: Path
    model: str
    layout: str
    num_recycles: int | None = None
    num_diffusion_samples: int | None = None
    num_seeds: int = 1
    diffusion_steps: int | None = None
    memory_gb: float | None = None
    weights_dir: Path | None = None
    save_distogram: bool = True
    batch: bool = True
    extra_args: tuple[str, ...] = ()

    @property
    def is_af2(self) -> bool:
        return self.binary.name == AF2_BINARY

    @property
    def overridden_flags(self) -> frozenset[str]:
        """The flag names ``extra_args`` already sets.

        The binaries parse their arguments in a plain loop, so a flag given twice
        is read twice and the last one silently wins. A reader of the command line
        then cannot tell which value the fold actually used, so every flag this
        class knows how to write is written exactly once: a flag named in
        ``extra_args`` is left to ``extra_args``, which is what makes a setting this
        class has no field for overridable without a duplicate.
        """
        return frozenset(
            argument.split("=", 1)[0]
            for argument in self.extra_args
            if argument.startswith("-")
        )

    def fold_arguments(self) -> list[str]:
        """The flags that apply to every fold, in the binaries' own spelling."""
        overridden = self.overridden_flags
        arguments: list[str] = []

        def add(flag: str, value: object = None) -> None:
            """Write ``flag`` unless ``extra_args`` already states it."""
            if flag in overridden or value is None:
                return
            arguments.append(flag if value is True else f"{flag}={value}")

        add("--model", self.model)
        add("--recycles", self.num_recycles)
        add("--weights-dir", self.weights_dir)
        add("--save-distogram", True if self.save_distogram else None)
        if not self.is_af2:
            add("--samples", self.num_diffusion_samples)
            add("--steps", self.diffusion_steps)
            add("--memory", self.memory_gb)
        arguments.extend(self.extra_args)
        return arguments


def resolve_binary(model: str, binary_dir: str | os.PathLike[str] | None) -> Path:
    """The binary that carries ``model``, looked up in ``binary_dir`` then on PATH.

    A missing binary is reported with the build command, because that is the whole
    remedy: the binaries are built from the checkout, not installed by pip.
    """
    name = AF2_BINARY if model in AF2_MODELS else AF3_BINARY
    if binary_dir:
        candidate = Path(binary_dir).expanduser() / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        raise ColabFoldCudaError(
            f"{candidate} is not an executable file. Build it in the colabfold-cuda "
            f"checkout with 'bash build.sh {name.removeprefix('cf-')}'."
        )
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    raise ColabFoldCudaError(
        f"'{name}' is not on PATH and --cf_binary_dir was not given. Clone "
        "https://github.com/sokrypton/colabfold-cuda, run "
        f"'bash build.sh {name.removeprefix('cf-')}', and pass the checkout with "
        "--cf_binary_dir."
    )


def _run(command: Sequence[str], *, cwd: Path | None = None) -> None:
    """Run one binary invocation, raising with its own output when it refuses.

    No terminal is given: asked to accept a model's licence, ``cf-af3`` prompts (y/N)
    where it has one, and a fold inside a pipeline would wait on a keystroke nobody is
    there to type -- its prompt having gone to the log with the rest of its output.
    Without a terminal it stops instead and names the flag that accepts the terms,
    which is a refusal the caller can read and act on.

    Their output is relayed to the log as it arrives and the last lines are kept, so
    progress is visible while the fold runs and a refusal -- reported as one ``Error:``
    line and a nonzero exit -- travels in the exception rather than being left in a log
    the caller may not read.
    """
    logging.info("colabfold-cuda: %s", " ".join(shlex.quote(part) for part in command))
    started = time.monotonic()
    tail: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
    process = subprocess.Popen(
        list(command),
        cwd=str(cwd) if cwd else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    # Relayed line by line rather than captured, so a fold that is merely slow can be
    # told apart from one that has stopped: a long fold otherwise prints nothing at all
    # until it exits, and the caller is left watching an idle log.
    with process.stdout as stream:  # type: ignore[union-attr]
        for line in stream:
            line = line.rstrip("\n")
            tail.append(line)
            logging.info("cf: %s", line)
    returncode = process.wait()
    logging.info(
        "%s finished in %.1f s", Path(command[0]).name, time.monotonic() - started
    )
    if returncode != 0:
        raise ColabFoldCudaError(
            f"{Path(command[0]).name} exited {returncode}.\n"
            + "\n".join(tail).strip()[-4000:]
        )


@dataclasses.dataclass
class _PreparedFold:
    """One fold: its job file, where the binary writes, and what to publish."""

    name: str
    job_path: Path
    out_path: Path
    output_dir: Path
    sequences: list[str]
    source_object: Any
    # Flags naming this fold's own input, beside its job file: cf-af2's --a3m and
    # --paired-a3m, which differ per fold where the runner's flags are the batch's.
    input_args: tuple[str, ...] = ()


class ColabFoldCudaBackend(FoldingBackend):
    """A backend that folds through ``cf-af2`` / ``cf-af3``."""

    @staticmethod
    def setup(
        model_name: str = "model_1_multimer_v3",
        cf_binary_dir: str | None = None,
        cf_layout: str | None = None,
        cf_memory_gb: float | None = None,
        cf_diffusion_steps: int | None = None,
        cf_weights_dir: str | None = None,
        cf_extra_args: str | None = None,
        cf_batch: bool = True,
        num_cycle: int | None = None,
        num_recycles: int | None = None,
        num_diffusion_samples: int | None = None,
        num_seeds: int | None = None,
        return_distogram: bool = True,
        **kwargs,
    ) -> Dict:
        """Resolve the binary and the settings this batch folds with.

        Nothing is run here and no GPU is touched: the binaries start CUDA themselves,
        once per invocation, which is why a batch goes through one invocation.
        """
        del kwargs  # Flags of the other backends; a backend ignores what it does not use.

        if model_name in FAMILY_TO_MODEL:
            resolved_model = FAMILY_TO_MODEL[model_name]
            logging.info(
                "colabfold-cuda: '%s' names a family, not a checkpoint; folding with "
                "%s. Pass --model_names to choose another.",
                model_name,
                resolved_model,
            )
            model_name = resolved_model

        binary = resolve_binary(model_name, cf_binary_dir)
        is_af2 = binary.name == AF2_BINARY

        layout = cf_layout or ("af2" if is_af2 else "af3")
        if layout not in LAYOUTS:
            raise ColabFoldCudaError(
                f"--cf_layout is one of {', '.join(LAYOUTS)}, not {layout!r}."
            )

        # AlphaPulldown's wrapper calls AlphaFold 2's recycles num_cycle and
        # AlphaFold 3's num_recycles. Both mean the same thing to these binaries.
        recycles = num_recycles if num_recycles is not None else num_cycle

        runner = CfRunner(
            binary=binary,
            model=model_name,
            layout=layout,
            num_recycles=recycles,
            num_diffusion_samples=None if is_af2 else num_diffusion_samples,
            num_seeds=max(1, int(num_seeds or 1)),
            diffusion_steps=None if is_af2 else cf_diffusion_steps,
            memory_gb=None if is_af2 else cf_memory_gb,
            weights_dir=Path(cf_weights_dir).expanduser() if cf_weights_dir else None,
            save_distogram=bool(return_distogram),
            batch=bool(cf_batch),
            extra_args=tuple(shlex.split(cf_extra_args or "")),
        )
        logging.info(
            "colabfold-cuda backend: %s, model %s, %s layout",
            runner.binary,
            runner.model,
            runner.layout,
        )
        return {"runner": runner}

    # -- preparing the jobs -------------------------------------------------------

    @staticmethod
    def _prepare_fold(
        entry: Mapping[str, Any],
        *,
        runner: CfRunner,
        random_seed: int,
        job_dir: Path,
    ) -> _PreparedFold:
        obj = entry["object"]
        output_dir = Path(entry["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        # The binaries take a 32-bit seed and refuse anything larger, so a seed from a
        # caller that does not know that is wrapped rather than passed on to fail.
        seeds = [
            (int(random_seed) + offset) % (2**32 - 1)
            for offset in range(runner.num_seeds)
        ]

        if isinstance(obj, Mapping) and "json_input" in obj:
            # An AlphaFold 3 job file the caller already wrote: fold it as it is,
            # rather than rebuilding it and risking a different alignment.
            job_path = Path(obj["json_input"])
            if not job_path.is_file():
                raise ColabFoldCudaError(f"{job_path} is not a file.")
            job = json.loads(job_path.read_text(encoding="utf-8"))
            name = str(job.get("name") or job_path.stem)
            sequences = job_sequences(job)
        else:
            interactors = list(getattr(obj, "interactors", None) or [obj])
            name = getattr(obj, "description", None) or "fold"
            name = str(name).replace("/", "_").replace(" ", "_")
            try:
                chains = chains_from_interactors(interactors)
            except JobBuildError as error:
                raise ColabFoldCudaError(f"{name}: {error}") from error
            job = build_job(name=name, chains=chains, seeds=seeds)
            job_path = write_job(job, job_dir / f"{name}.json")
            sequences = [chain.sequence for chain in chains]
            # What the binary has to read before it can say anything of its own: it
            # prints its first line only once the alignments are featurised, so a deep
            # MSA looks like a hang. Stating the size here gives that wait a cause.
            logging.info(
                "%s: %d chains, %d residues, %d alignment rows, job file %.1f MB (%s)",
                name,
                len(chains),
                sum(len(chain.sequence) for chain in chains),
                sum(
                    chain.unpaired_msa.count(">") + chain.paired_msa.count(">")
                    for chain in chains
                ),
                job_path.stat().st_size / 1e6,
                job_path,
            )

        # cf-af2 refuses a job whose chains carry AlphaFold 3's inline alignments,
        # because the two lineages merge an alignment differently. The same rows go
        # out as A3M files it does read, so the fold still runs on the MSAs
        # AlphaPulldown prepared rather than on a search of the binary's own.
        input_args: tuple[str, ...] = ()
        if runner.is_af2 and "--a3m" not in runner.overridden_flags:
            try:
                input_args = write_chain_alignments(
                    job=job,
                    directory=job_dir,
                    stem=name,
                    # A multimer's merged MSA: where the paired rows come from, since
                    # it is the one AlphaPulldown has already paired by species.
                    feature_dict=getattr(obj, "feature_dict", None),
                )
            except JobBuildError as error:
                raise ColabFoldCudaError(f"{name}: {error}") from error
            if input_args:
                logging.info("%s: alignments for cf-af2: %s", name, " ".join(input_args))

        suffix = ".pdb" if runner.layout == "af2" else ".cif"
        out_path = output_dir / f"{name}{suffix}"
        return _PreparedFold(
            name=name,
            job_path=job_path,
            out_path=out_path,
            output_dir=output_dir,
            sequences=sequences,
            source_object=obj,
            input_args=input_args,
        )

    # -- folding ------------------------------------------------------------------

    @staticmethod
    def _fold_one(runner: CfRunner, fold: _PreparedFold) -> None:
        command = [
            str(runner.binary),
            f"--job={fold.job_path}",
            f"--out={fold.out_path}",
            *fold.input_args,
            *runner.fold_arguments(),
        ]
        _run(command)

    @staticmethod
    def _fold_batch(runner: CfRunner, folds: Sequence[_PreparedFold], lines_dir: Path) -> None:
        """Fold every job in one invocation, so the weights load once.

        Each line of the batch file is ``<out> <input flags>``, quoted as a shell
        would; the command's own flags apply to every line.
        """
        lines_path = lines_dir / "batch.txt"
        lines_path.write_text(
            "".join(
                " ".join(
                    (
                        shlex.quote(str(fold.out_path)),
                        f"--job={shlex.quote(str(fold.job_path))}",
                        # A line may name its own input, and each fold's alignments
                        # are its own; the command's flags reach every line.
                        *(shlex.quote(argument) for argument in fold.input_args),
                    )
                )
                + "\n"
                for fold in folds
            ),
            encoding="utf-8",
        )
        command = [
            str(runner.binary),
            f"--batch={lines_path}",
            *runner.fold_arguments(),
        ]
        _run(command)

    @staticmethod
    def predict(
        runner: CfRunner,
        objects_to_model: List[Dict[str, Any]],
        random_seed: int,
        **kwargs,
    ) -> Iterator[Dict[str, Any]]:
        """Fold every object, yielding one result mapping per fold."""
        del kwargs

        work_dir = Path(tempfile.mkdtemp(prefix="colabfold-cuda-"))
        try:
            folds = [
                ColabFoldCudaBackend._prepare_fold(
                    entry,
                    runner=runner,
                    random_seed=random_seed,
                    job_dir=work_dir,
                )
                for entry in objects_to_model
            ]
            if not folds:
                return

            if runner.batch and len(folds) > 1:
                ColabFoldCudaBackend._fold_batch(runner, folds, work_dir)
            else:
                for fold in folds:
                    ColabFoldCudaBackend._fold_one(runner, fold)

            for fold in folds:
                try:
                    outputs = FoldOutputs.locate(fold.out_path)
                except OutputError as error:
                    raise ColabFoldCudaError(f"{fold.name}: {error}") from error
                yield {
                    "object": fold.source_object,
                    "output_dir": str(fold.output_dir),
                    "prediction_results": {
                        "outputs": outputs,
                        "job_name": fold.name,
                        "sequences": fold.sequences,
                        "layout": runner.layout,
                        "model_name": runner.model,
                    },
                }
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    # -- publishing ----------------------------------------------------------------

    @staticmethod
    def postprocess(**kwargs) -> None:
        """Publish one fold's outputs where AlphaPulldown's analysis reads them."""
        results = kwargs.get("prediction_results")
        output_dir = kwargs.get("output_dir")
        if not results or output_dir is None:
            logging.warning(
                "colabfold-cuda postprocess called with missing arguments; skipping."
            )
            return

        outputs: FoldOutputs = results["outputs"]
        layout = results["layout"]
        if layout == "af2":
            written = write_af2_style_outputs(
                outputs=outputs,
                output_dir=Path(output_dir),
                model_name=results["model_name"],
                sequences=results["sequences"],
                compress_pickle=bool(kwargs.get("compress_pickles", False)),
            )
        else:
            written = write_af3_style_outputs(
                outputs=outputs,
                output_dir=Path(output_dir),
                job_name=results["job_name"],
            )
        logging.info(
            "colabfold-cuda wrote %s",
            ", ".join(str(path) for path in written.values()),
        )
