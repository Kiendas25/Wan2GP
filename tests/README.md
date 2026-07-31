# Tests

CPU only test suite. It requires no GPU, no network access and never imports
`wgp.py` or torch, so it runs in a couple of seconds anywhere.

## Install

```bash
pip install -r requirements-dev.txt
```

## Run

```bash
python -m pytest
```

## Model definition validator

`scripts/validate_defaults.py` statically checks every model definition file in
`defaults/`:

- the file is valid JSON and contains a top level `model` object;
- `model.name` is present and unique across all definitions;
- `model.architecture` is present, or `model.reference` resolves to another
  model definition (`defaults/<id>.json`, `finetunes/<id>.json` or a known
  architecture);
- checkpoint fields (`URLs`, `URLs2`, `preload_URLs`, `modules`, `loras`,
  `text_encoder_URLs`, `VAE_URLs`) are either a list of non empty http(s) URLs /
  repo relative paths, or a string referencing another model definition to reuse
  (see [FINETUNES.md](../docs/FINETUNES.md));
- generation settings such as `num_inference_steps`, `guidance_scale` or
  `resolution` have sane types and ranges.

Unknown top level keys are reported as warnings, never as errors, so new model
families can add their own keys without breaking CI.

```bash
python scripts/validate_defaults.py            # human readable report
python scripts/validate_defaults.py --json     # machine readable report
python scripts/validate_defaults.py --strict   # warnings become failures
python scripts/validate_defaults.py --defaults-dir some/other/dir
```

Exit codes: `0` success, `1` at least one error, `2` only warnings with
`--strict`.

CI runs both the validator and the tests on every push and pull request
(`.github/workflows/validate-defaults.yml`).
