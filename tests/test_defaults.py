"""CPU only tests for the model definition files in ``defaults/``.

These tests deliberately import nothing but the stdlib and
``scripts/validate_defaults.py``: no ``wgp.py``, no torch, no network.
"""

import json
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import validate_defaults  # noqa: E402


@pytest.fixture(scope="module")
def report():
    return validate_defaults.validate_defaults()


def test_defaults_dir_is_not_empty(report):
    assert report["files_checked"] > 0


def test_real_defaults_have_no_errors(report):
    failures = [entry for entry in report["files"] if entry["errors"]]
    message = "\n".join(
        f"{entry['file']}: " + "; ".join(entry["errors"]) for entry in failures)
    assert not failures, "model definition errors found:\n" + message


def test_cli_exits_zero_on_real_defaults(capsys):
    assert validate_defaults.main([]) == 0
    assert "0 error(s)" in capsys.readouterr().out


def test_cli_json_output_is_machine_readable(capsys):
    assert validate_defaults.main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_count"] == 0
    assert len(payload["files"]) == payload["files_checked"]


def test_model_names_are_unique():
    names = {}
    for path in validate_defaults.collect_files(validate_defaults.DEFAULTS_DIR):
        with open(path, "r", encoding="utf-8") as handle:
            name = json.load(handle)["model"]["name"]
        assert name not in names, f"duplicate model name '{name}' in {path} and {names.get(name)}"
        names[name] = path


def _write(directory, model_id, content):
    path = os.path.join(directory, model_id + ".json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(content, handle)
    return path


def _errors(directory):
    result = validate_defaults.validate_defaults(str(directory))
    return [message for entry in result["files"] for message in entry["errors"]]


def test_invalid_json_is_reported(tmp_path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert any("JSON" in message for message in _errors(tmp_path))


def test_missing_model_object_is_reported(tmp_path):
    _write(tmp_path, "no_model", {"num_inference_steps": 10})
    assert any("missing top level 'model' object" in message for message in _errors(tmp_path))


def test_missing_architecture_and_reference_is_reported(tmp_path):
    _write(tmp_path, "no_arch", {"model": {"name": "No Arch", "URLs": ["https://x/y.safetensors"]}})
    assert any("architecture" in message for message in _errors(tmp_path))


def test_reference_to_known_model_is_accepted(tmp_path):
    _write(tmp_path, "base", {"model": {"name": "Base", "architecture": "base_arch", "URLs": ["https://x/y.safetensors"]}})
    _write(tmp_path, "derived", {"model": {"name": "Derived", "reference": "base", "URLs": "base"}})
    assert _errors(tmp_path) == []


def test_reference_to_unknown_model_is_reported(tmp_path):
    _write(tmp_path, "derived", {"model": {"name": "Derived", "reference": "nope"}})
    assert any("does not resolve" in message for message in _errors(tmp_path))


def test_duplicate_names_are_reported(tmp_path):
    _write(tmp_path, "a", {"model": {"name": "Same", "architecture": "arch"}})
    _write(tmp_path, "b", {"model": {"name": "Same", "architecture": "arch"}})
    assert sum("not unique" in message for message in _errors(tmp_path)) == 2


def test_bad_urls_are_reported(tmp_path):
    _write(tmp_path, "bad_urls", {"model": {"name": "Bad", "architecture": "arch", "URLs": ["", 3, "ftp://host/f.bin"]}})
    messages = _errors(tmp_path)
    assert any("is empty" in message for message in messages)
    assert any("must be a string" in message for message in messages)
    assert any("neither an http(s) URL nor a repo relative path" in message for message in messages)


def test_bad_numeric_settings_are_reported(tmp_path):
    _write(tmp_path, "bad_numbers", {
        "model": {"name": "Bad Numbers", "architecture": "arch"},
        "num_inference_steps": "ten",
        "guidance_scale": "high",
        "resolution": "big",
        "perturbation_start_perc": 400,
    })
    messages = _errors(tmp_path)
    assert any("num_inference_steps" in message for message in messages)
    assert any("guidance_scale" in message for message in messages)
    assert any("resolution" in message for message in messages)
    assert any("perturbation_start_perc" in message for message in messages)


def test_unknown_model_key_is_a_warning_not_an_error(tmp_path):
    _write(tmp_path, "extra", {"model": {"name": "Extra", "architecture": "arch", "totally_new_key": 1}})
    result = validate_defaults.validate_defaults(str(tmp_path))
    assert result["error_count"] == 0
    assert any("unknown key 'model.totally_new_key'" in message
               for entry in result["files"] for message in entry["warnings"])


def test_exit_code_is_non_zero_when_a_file_is_invalid(tmp_path, capsys):
    _write(tmp_path, "no_model", {"num_inference_steps": 10})
    assert validate_defaults.main(["--defaults-dir", str(tmp_path)]) == 1
    assert "1 error(s)" in capsys.readouterr().out


def test_strict_mode_fails_on_warnings(tmp_path):
    _write(tmp_path, "extra", {"model": {"name": "Extra", "architecture": "arch", "totally_new_key": 1}})
    assert validate_defaults.main(["--defaults-dir", str(tmp_path)]) == 0
    assert validate_defaults.main(["--defaults-dir", str(tmp_path), "--strict"]) == 2
