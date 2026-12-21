"""One home for the inference flag set: which flags each backend accepts, and how the
parsed invocation becomes the configuration passed to ``backend.setup``.

Both facts used to be stated more than once. The per-backend flag sets were also copied
by hand into AlphaPulldownSnakemake's ``common.smk``, where they drifted. The
configuration dict was retyped verbatim in two places, and because every backend swallows
what it does not recognise in ``**kwargs``, a mistyped key in either copy was dropped in
silence rather than reported.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


# Accepted by every backend.
COMMON_FLAGS = frozenset({
    "input", "output_directory", "data_directory", "features_directory",
    "protein_delimiter", "fold_backend", "random_seed", "storage_mode",
})

# AlphaFold2 and the AlphaFold2-derived backends.
AF2_LIKE_FLAGS = frozenset({
    "compress_result_pickles", "remove_result_pickles", "models_to_relax",
    "relax_best_score_threshold", "remove_keys_from_pickles",
    "convert_to_modelcif", "allow_resume",
    "num_cycle", "num_predictions_per_model", "pair_msa",
    "save_features_for_multimeric_object", "skip_templates",
    "msa_depth_scan", "multimeric_template", "model_names", "msa_depth",
    "description_file", "path_to_mmt", "threshold_clashes", "hb_allowance",
    "plddt_threshold", "desired_num_res", "desired_num_msa",
    "benchmark", "model_preset", "use_ap_style", "use_gpu_relax", "dropout",
    # AF2 inference is JAX-compiled, so a persistent compile cache helps it too.
    "jax_compilation_cache_dir",
})

ALPHALINK_EXTRA_FLAGS = frozenset({"crosslinks"})

AF3_FLAGS = frozenset({
    "jax_compilation_cache_dir", "buckets", "flash_attention_implementation",
    "num_diffusion_samples", "num_seeds", "debug_templates", "debug_msas",
    "num_recycles", "save_embeddings", "save_distogram", "use_ap_style",
    "convert_to_modelcif",
})

# The colabfold-cuda binaries. They carry their own weights and their own sampler, so
# they take the model/recycle/sample knobs of both AlphaFold families plus the flags
# that say where the binaries are and how much device memory a fold may use.
CF_CUDA_FLAGS = frozenset({
    "cf_binary_dir", "cf_layout", "cf_memory_gb", "cf_diffusion_steps",
    "cf_weights_dir", "cf_server_dir", "cf_extra_args", "cf_batch",
    "num_cycle", "num_recycles", "num_diffusion_samples", "num_seeds",
    "model_names", "save_distogram", "compress_result_pickles", "use_ap_style",
})

FLAGS_BY_BACKEND: Mapping[str, frozenset] = {
    "alphafold2": COMMON_FLAGS | AF2_LIKE_FLAGS,
    "alphalink": COMMON_FLAGS | AF2_LIKE_FLAGS | ALPHALINK_EXTRA_FLAGS,
    "alphafold3": COMMON_FLAGS | AF3_FLAGS,
    "colabfold_cuda": COMMON_FLAGS | CF_CUDA_FLAGS,
}


def unsupported_flags(backend_name: str, present: Iterable[str]) -> list[str]:
    """Flag names the named backend does not accept. Unknown backend: nothing to say."""
    allowed = FLAGS_BY_BACKEND.get(backend_name)
    if allowed is None:
        return []
    return sorted(set(present) - allowed)


# Configuration key -> attribute on the parsed invocation. One list, so a key can be
# mistyped in exactly one place and a wrong attribute name fails loudly at build time.
_MODEL_FLAG_SOURCES: Mapping[str, str] = {
    "num_cycle": "num_cycle",
    "model_dir": "data_directory",
    "num_predictions_per_model": "num_predictions_per_model",
    "crosslinks": "crosslinks",
    "desired_num_res": "desired_num_res",
    "desired_num_msa": "desired_num_msa",
    "skip_templates": "skip_templates",
    "allow_resume": "allow_resume",
    "num_diffusion_samples": "num_diffusion_samples",
    "num_recycles": "num_recycles",
    "return_embeddings": "save_embeddings",
    "return_distogram": "save_distogram",
    "flash_attention_implementation": "flash_attention_implementation",
    "buckets": "buckets",
    "jax_compilation_cache_dir": "jax_compilation_cache_dir",
    "features_directory": "features_directory",
    "num_seeds": "num_seeds",
    "debug_templates": "debug_templates",
    "debug_msas": "debug_msas",
    "dropout": "dropout",
}

# Read only when the colabfold-cuda backend is the one selected. Kept out of
# _MODEL_FLAG_SOURCES on purpose: that mapping is read for every backend, so a key
# there must exist on every invocation object, and these exist only where the
# colabfold-cuda flags are defined.
_CF_CUDA_FLAG_SOURCES: Mapping[str, str] = {
    "cf_binary_dir": "cf_binary_dir",
    "cf_layout": "cf_layout",
    "cf_memory_gb": "cf_memory_gb",
    "cf_diffusion_steps": "cf_diffusion_steps",
    "cf_weights_dir": "cf_weights_dir",
    "cf_server_dir": "cf_server_dir",
    "cf_extra_args": "cf_extra_args",
    "cf_batch": "cf_batch",
}

# The colabfold-cuda model a fold takes when the invocation names none. The
# AlphaFold-Multimer v3 checkpoint, because AlphaPulldown's folds are complexes.
CF_CUDA_DEFAULT_MODEL = "model_1_multimer_v3"

_POSTPROCESS_FLAG_SOURCES: Mapping[str, str] = {
    "compress_pickles": "compress_result_pickles",
    "remove_pickles": "remove_result_pickles",
    "remove_keys_from_pickles": "remove_keys_from_pickles",
    "storage_mode": "storage_mode",
    "use_gpu_relax": "use_gpu_relax",
    "models_to_relax": "models_to_relax",
    "relax_best_score_threshold": "relax_best_score_threshold",
    "features_directory": "features_directory",
    "convert_to_modelcif": "convert_to_modelcif",
}

# Keys a backend's setup() may legitimately be given. Backends ignore what they do not
# use, so this set is the only thing standing between a mistyped key and silence.
MODEL_CONFIGURATION_KEYS = frozenset(_MODEL_FLAG_SOURCES) | frozenset(
    _CF_CUDA_FLAG_SOURCES
) | {
    "model_name",
    # added for AlphaFold2 multimer batches
    "msa_depth_scan",
    "model_names_custom",
    "msa_depth",
}


def model_flags(flags: Any) -> Dict[str, Any]:
    """Configuration for ``backend.setup`` built from the parsed invocation."""
    configuration = {
        key: getattr(flags, attribute)
        for key, attribute in _MODEL_FLAG_SOURCES.items()
    }
    if flags.fold_backend == "alphalink":
        configuration["model_name"] = "multimer_af2_crop"
    elif flags.fold_backend == "colabfold_cuda":
        # The binaries name a checkpoint, not a family: the generic "monomer_ptm" of
        # the AlphaFold 2 backend is not one of theirs and would be refused by name.
        named = getattr(flags, "model_names", None) or ()
        configuration["model_name"] = (
            str(named[0]) if named else CF_CUDA_DEFAULT_MODEL
        )
        configuration.update(
            {
                key: getattr(flags, attribute)
                for key, attribute in _CF_CUDA_FLAG_SOURCES.items()
            }
        )
    else:
        configuration["model_name"] = "monomer_ptm"
    return configuration


def postprocess_flags(flags: Any) -> Dict[str, Any]:
    """Configuration for ``backend.postprocess`` built from the parsed invocation."""
    return {
        key: getattr(flags, attribute)
        for key, attribute in _POSTPROCESS_FLAG_SOURCES.items()
    }


def validate_model_configuration(configuration: Mapping[str, Any]) -> None:
    """Reject configuration keys no backend consumes.

    ``setup(**configuration)`` lets every backend absorb keys meant for another one in
    ``**kwargs``, so without this a mistyped key is dropped without a word and the
    setting it was meant to carry simply never takes effect.
    """
    unknown = sorted(set(configuration) - MODEL_CONFIGURATION_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown model configuration key(s): {unknown}. "
            "Backends ignore keys they do not use, so this would otherwise be silent."
        )


def group_by_model_flags(
    jobs: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Group ``(job, model_flags)`` pairs into one batch per distinct flag set.

    ``predict_structure`` takes a single ``model_flags`` for every object it is
    given, so objects needing different flags -- an AlphaFold 2 monomer and a
    multimer, say -- cannot share a call. Grouping keeps like folds together while
    letting unlike ones through, rather than applying one fold's flags to all.

    Order is preserved: groups appear in the order their first job appeared, and
    jobs keep their order within a group.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    flags_by_key: Dict[str, Dict[str, Any]] = {}
    for job, model_flags in jobs:
        # Values include enums and None, so compare on a stable repr rather than
        # requiring the flag values themselves to be hashable.
        key = repr(sorted(model_flags.items(), key=lambda item: item[0]))
        if key not in grouped:
            grouped[key] = []
            flags_by_key[key] = model_flags
        grouped[key].append(job)
    return [(flags_by_key[key], jobs_) for key, jobs_ in grouped.items()]
