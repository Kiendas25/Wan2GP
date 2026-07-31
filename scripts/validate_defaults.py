#!/usr/bin/env python3
"""Static validator for the model definition files in ``defaults/``.

Each ``defaults/*.json`` file describes one model: a top level ``model`` object
(name, architecture, download URLs, ...) plus the generation settings used as
defaults for that model. ``wgp.py`` loads every one of these files at startup,
so a malformed file breaks model loading at runtime.

This validator is intentionally dependency free (stdlib only): it never imports
``wgp.py`` or torch, does no network access and runs on CPU in well under a
second, which makes it usable in CI.

Usage::

    python scripts/validate_defaults.py            # validate defaults/
    python scripts/validate_defaults.py --json     # machine readable report
    python scripts/validate_defaults.py --strict   # warnings are failures
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS_DIR = os.path.join(REPO_ROOT, "defaults")
FINETUNES_DIR = os.path.join(REPO_ROOT, "finetunes")

# Keys of the "model" object that are known to WanGP. Unknown keys are only
# reported as warnings since new model families regularly add their own.
KNOWN_MODEL_KEYS = {
    "name", "architecture", "description", "reference", "group", "author",
    "visible", "URLs", "URLs2", "preload_URLs", "text_encoder_URLs", "VAE_URLs",
    "modules", "loras", "loras_multipliers", "source", "source2",
    "auto_quantize", "attention", "profiles_dir", "profile_dirs",
    "settings_dir", "text_encoder_folder", "image_outputs", "resolutions",
    "xresolutions", "guidance_max_phases", "lock_guidance_phases",
    "model_mode", "sample_solver", "unified_solver", "upsampler",
    "teacache_coefficients", "frames_minimum", "frames_steps",
    "reference_image_enabled", "ref_img_index", "mask_frame_range",
    "one_speaker_only", "multi_speakers_only", "video_prompt_enhancer_instructions",
    "parent_model_type", "one_image_ref_needed", "one_image_ref_only",
    "sliding_window_defaults", "path", "config_file", "module_source",
    "module_source2", "finetune_source_model", "infos",
    # architecture specific extras
    "ace_step15_transformer_variant", "k5_config_overrides", "ltx2_pipeline",
    "ltx2_msr", "ltx2_msr_frame_count", "ltx2_lora_distilled", "LTXV_config",
    "stable_audio3_model_id", "heartmula_codec_version",
}

# Fields that hold checkpoint locations: a list of URLs / paths, or a string
# that references another model definition to reuse (see docs/FINETUNES.md).
URL_FIELDS = ("URLs", "URLs2", "preload_URLs", "text_encoder_URLs", "VAE_URLs",
              "modules", "loras")

# Local checkpoint paths, not references to other model definitions.
PATH_FIELDS = ("source", "source2", "module_source", "module_source2")

# Settings whose value type is checked. bool is rejected for numbers on purpose.
INT_SETTINGS = ("num_inference_steps", "video_length", "batch_size", "seed",
                "repeat_generation", "sliding_window_size", "sliding_window_overlap",
                "guidance_phases", "cfg_zero_step", "sampling_steps")
FLOAT_SETTINGS = ("guidance_scale", "guidance2_scale", "guidance3_scale",
                  "alt_guidance_scale", "audio_guidance_scale", "embedded_guidance_scale",
                  "flow_shift", "shift", "audio_scale", "alt_scale", "temperature",
                  "top_p", "denoising_strength", "masking_strength", "duration_seconds",
                  "control_net_weight", "control_net_weight_alt",
                  "switch_threshold", "switch_threshold2", "pause_seconds",
                  "sliding_window_color_correction_strength")
PERCENT_SETTINGS = ("perturbation_start_perc", "perturbation_end_perc",
                    "tea_cache_start_step_perc")
NON_NEGATIVE_INT_SETTINGS = ("num_inference_steps", "batch_size", "sampling_steps",
                             "repeat_generation")
STRING_SETTINGS = ("prompt", "alt_prompt", "negative_prompt", "resolution",
                   "video_prompt_type", "image_prompt_type", "audio_prompt_type",
                   "scheduler_type", "sample_solver", "sampler_solver",
                   "prompt_enhancer", "multi_prompts_gen_type",
                   "temporal_upsampling", "spatial_upsampling")
# Settings accepting either a string or a number / list of them.
LOOSE_SETTINGS = ("activated_loras", "loras_multipliers", "multi_images_gen_type", "fps")


@dataclass
class FileReport:
    path: str
    model_id: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "file": self.path,
            "model_id": self.model_id,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_url_or_path(value: str) -> bool:
    if value.startswith(("http://", "https://")):
        return True
    if value.startswith(("/", "~")) or ":" in value.split("/", 1)[0]:
        return False
    return True


def _known_model_ids(defaults_dir: str) -> set[str]:
    ids = set()
    for directory in (defaults_dir, FINETUNES_DIR):
        if not os.path.isdir(directory):
            continue
        for entry in os.listdir(directory):
            if entry.endswith(".json"):
                ids.add(entry[:-5])
    return ids


def _check_checkpoint_field(report: FileReport, key: str, value: Any,
                            known_ids: set[str], architectures: set[str]) -> None:
    if isinstance(value, str):
        # A single string is a reference to another model definition to reuse.
        if not value.strip():
            report.errors.append(f"model.{key} is an empty string")
        elif value not in known_ids and value not in architectures:
            report.errors.append(
                f"model.{key} references unknown model '{value}' "
                f"(no defaults/{value}.json, finetunes/{value}.json or matching architecture)")
        return
    if not isinstance(value, list):
        report.errors.append(f"model.{key} must be a list of URLs/paths or a model id string, got {type(value).__name__}")
        return
    if not value:
        report.warnings.append(f"model.{key} is an empty list")
    for index, item in enumerate(value):
        # "modules" may nest a list of URLs describing a single module.
        if isinstance(item, list) and key == "modules":
            _check_checkpoint_field(report, f"{key}[{index}]", item, known_ids, architectures)
            continue
        if not isinstance(item, str):
            report.errors.append(f"model.{key}[{index}] must be a string, got {type(item).__name__}")
            continue
        if not item.strip():
            report.errors.append(f"model.{key}[{index}] is empty")
            continue
        if not item.startswith(("http://", "https://")) and not _is_url_or_path(item):
            report.errors.append(f"model.{key}[{index}] is neither an http(s) URL nor a repo relative path: '{item}'")


def _check_settings(report: FileReport, settings: dict[str, Any]) -> None:
    for key in INT_SETTINGS:
        if key in settings and (not isinstance(settings[key], int) or isinstance(settings[key], bool)):
            report.errors.append(f"setting '{key}' must be an integer, got {settings[key]!r}")
    for key in NON_NEGATIVE_INT_SETTINGS:
        value = settings.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value < 0:
            report.errors.append(f"setting '{key}' must be >= 0, got {value}")
    for key in FLOAT_SETTINGS:
        if key in settings and not _is_number(settings[key]):
            report.errors.append(f"setting '{key}' must be a number, got {settings[key]!r}")
    for key in PERCENT_SETTINGS:
        value = settings.get(key)
        if key in settings and not _is_number(value):
            report.errors.append(f"setting '{key}' must be a number, got {value!r}")
        elif _is_number(value) and not 0 <= value <= 100:
            report.errors.append(f"setting '{key}' must be within [0, 100], got {value}")
    for key in STRING_SETTINGS:
        if key in settings and not isinstance(settings[key], str):
            report.errors.append(f"setting '{key}' must be a string, got {settings[key]!r}")
    for key in LOOSE_SETTINGS:
        if key not in settings:
            continue
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (str, int, float, list)):
            report.errors.append(f"setting '{key}' has an unexpected type: {value!r}")
        elif isinstance(value, list) and not all(
                isinstance(item, (str, int, float)) and not isinstance(item, bool) for item in value):
            report.errors.append(f"setting '{key}' must only contain strings or numbers, got {value!r}")
    resolution = settings.get("resolution")
    if isinstance(resolution, str):
        parts = resolution.lower().split("x")
        if len(parts) != 2 or not all(part.strip().isdigit() for part in parts):
            report.errors.append(f"setting 'resolution' must look like '1280x720', got '{resolution}'")


def validate_file(path: str, known_ids: set[str], architectures: set[str]) -> FileReport:
    model_id = os.path.basename(path)[:-5]
    report = FileReport(path=os.path.relpath(path, REPO_ROOT), model_id=model_id)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            content = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(f"could not be parsed as JSON: {exc}")
        return report

    if not isinstance(content, dict):
        report.errors.append(f"top level value must be an object, got {type(content).__name__}")
        return report

    model = content.get("model")
    if model is None:
        report.errors.append("missing top level 'model' object")
        return report
    if not isinstance(model, dict):
        report.errors.append(f"'model' must be an object, got {type(model).__name__}")
        return report

    name = model.get("name")
    if not isinstance(name, str) or not name.strip():
        report.errors.append("model.name is missing or empty")

    architecture = model.get("architecture")
    reference = model.get("reference")
    if isinstance(architecture, str) and architecture.strip():
        if architecture not in architectures and architecture not in known_ids:
            report.warnings.append(f"model.architecture '{architecture}' is not used by any other model definition")
    elif architecture is not None:
        report.errors.append(f"model.architecture must be a non empty string, got {architecture!r}")
    elif isinstance(reference, str) and reference.strip():
        if reference not in known_ids and reference not in architectures:
            report.errors.append(
                f"model.reference '{reference}' does not resolve to a known model "
                f"(no defaults/{reference}.json, finetunes/{reference}.json or matching architecture)")
    else:
        report.errors.append("model must define 'architecture' or a 'reference' to another model definition")

    for key in URL_FIELDS:
        if key in model:
            _check_checkpoint_field(report, key, model[key], known_ids, architectures)

    for key in PATH_FIELDS:
        value = model.get(key)
        if key in model and (not isinstance(value, str) or not value.strip()):
            report.errors.append(f"model.{key} must be a non empty file path, got {value!r}")

    for key in ("description", "group", "author"):
        if key in model and not isinstance(model[key], str):
            report.errors.append(f"model.{key} must be a string, got {model[key]!r}")
    if "visible" in model and not isinstance(model["visible"], bool):
        report.errors.append(f"model.visible must be a boolean, got {model['visible']!r}")

    for key in sorted(set(model) - KNOWN_MODEL_KEYS):
        report.warnings.append(f"unknown key 'model.{key}'")

    _check_settings(report, {key: value for key, value in content.items() if key != "model"})
    return report


def collect_files(defaults_dir: str) -> list[str]:
    if not os.path.isdir(defaults_dir):
        raise FileNotFoundError(f"defaults directory not found: {defaults_dir}")
    return sorted(
        os.path.join(defaults_dir, entry)
        for entry in os.listdir(defaults_dir)
        if entry.endswith(".json")
    )


def validate_defaults(defaults_dir: str = DEFAULTS_DIR) -> dict[str, Any]:
    """Validate every model definition in ``defaults_dir`` and return a report."""
    files = collect_files(defaults_dir)
    known_ids = _known_model_ids(defaults_dir)

    architectures: set[str] = set()
    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                content = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        model = content.get("model") if isinstance(content, dict) else None
        if isinstance(model, dict) and isinstance(model.get("architecture"), str):
            architectures.add(model["architecture"])

    reports = [validate_file(path, known_ids, architectures) for path in files]

    names: dict[str, list[str]] = {}
    for report, path in zip(reports, files):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                model = json.load(handle).get("model", {})
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        if isinstance(model, dict) and isinstance(model.get("name"), str):
            names.setdefault(model["name"].strip(), []).append(report.model_id)
    for name, model_ids in names.items():
        if len(model_ids) > 1:
            for report in reports:
                if report.model_id in model_ids:
                    report.errors.append(
                        f"model.name '{name}' is not unique, also used by: "
                        + ", ".join(other for other in model_ids if other != report.model_id))

    return {
        "defaults_dir": os.path.relpath(defaults_dir, REPO_ROOT),
        "files_checked": len(files),
        "error_count": sum(len(report.errors) for report in reports),
        "warning_count": sum(len(report.warnings) for report in reports),
        "files": [report.as_dict() for report in reports],
    }


def _print_text_report(result: dict[str, Any], show_warnings: bool) -> None:
    for entry in result["files"]:
        messages: Iterable[tuple[str, str]] = [
            *(("ERROR", message) for message in entry["errors"]),
            *((("WARNING", message) for message in entry["warnings"]) if show_warnings else ()),
        ]
        messages = list(messages)
        if not messages:
            continue
        print(entry["file"])
        for level, message in messages:
            print(f"  {level}: {message}")
    print(f"\nChecked {result['files_checked']} model definition files in {result['defaults_dir']}: "
          f"{result['error_count']} error(s), {result['warning_count']} warning(s).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate WanGP model definition files.")
    parser.add_argument("--defaults-dir", default=DEFAULTS_DIR,
                        help="directory holding the model definition files (default: %(default)s)")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="emit a machine readable JSON report on stdout")
    parser.add_argument("--strict", action="store_true",
                        help="treat warnings as failures")
    parser.add_argument("--quiet-warnings", action="store_true",
                        help="hide warnings in the text report")
    args = parser.parse_args(argv)

    result = validate_defaults(args.defaults_dir)
    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        _print_text_report(result, show_warnings=not args.quiet_warnings)

    if result["error_count"]:
        return 1
    if args.strict and result["warning_count"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
