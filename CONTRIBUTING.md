# Contributing to MCITlib

Contributions are welcome, whether they add a continual learning method, a backbone, a benchmark, or
simply fix a typo. This guide covers how to report problems, set up a development checkout, and open a
pull request.

By contributing you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE), the license of all `MCITlib`-authored code.

## Where to start

| I want to | Go to |
| --- | --- |
| Report a bug or ask a question | [Issue tracker](https://github.com/Ghy0501/MCITlib/issues) |
| Understand the CLI surface | [CLI reference](docs/cli-reference.md) |
| Install and run a first sequence | [Public quick start](docs/public-start.md) |
| Add a method or backbone | [Porting guide](docs/backbone-baseline-porting.md) |
| Understand configuration layering | [Configuration](docs/configuration.md) |
| Diagnose a failing run | [Troubleshooting](docs/troubleshooting.md) |

## Reporting issues

Please open a [GitHub issue](https://github.com/Ghy0501/MCITlib/issues) and include:

- the command you ran, with the `--backbone`, `--method`, and `--benchmark` values;
- the output of `mcitlib doctor --backbone <...> --method <...> --benchmark <...> --json`, which
  reports the runtime profile, GPU visibility, imports, and input paths;
- the runtime profile from `envs/` that you installed, and your GPU model and driver version;
- for planning problems, the output of `mcitlib train ... --dry-run`, which prints the planned
  commands as JSON without executing them.

A `doctor --json` report and a `--dry-run` plan are usually enough to reproduce configuration and
scheduling problems without access to weights or data.

## Development setup

The core package depends only on PyYAML, so configuration, planning, registry, and metrics work can be
done on CPU without model weights or datasets:

```bash
python3.10 -m venv .venv-dev
source .venv-dev/bin/activate
python -m pip install -e '.[dev]'
```

Running real training or evaluation additionally requires one of the six pinned runtime profiles under
`envs/` on Linux (`x86_64`) with NVIDIA GPUs; see the [public quick start](docs/public-start.md).

## Before opening a pull request

Run the checks that continuous integration will run (the first three need only the CPU development
install above):

```bash
ruff check mcitlib tools tests                     # lint
python tools/add_spdx.py --check                   # SPDX headers on owned files
python tools/check_third_party.py                  # vendored third-party manifests
python -m pytest -q tests/core tests/unit -m 'not env'   # needs a runtime profile
```

`python tools/add_spdx.py` (without `--check`) inserts the required
`SPDX-License-Identifier: Apache-2.0` header into new owned source files.

See [CI and testing](docs/ci.md) for what each GitHub Actions job covers.

## Pull request guidelines

- **Keep upstream provenance intact.** Files derived from an upstream project must retain their
  original copyright and license headers above any `MCITlib` header. If your change vendors new
  third-party code, add an entry to [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the license
  text to `licenses/`.
- **Register, do not duplicate.** New methods implement `ContinualMethod` and register through
  `mcitlib/registry.py`; new backbones implement `BackboneAdapter`. Do not copy an upstream model
  repository into the tree for a single method. Shared PEFT tuners belong in `mcitlib/tuners/`.
- **Keep plans offline-verifiable.** `mcitlib config validate` and `mcitlib train --dry-run` must
  succeed for a new method on every benchmark it declares support for, without GPUs or data. CI
  verifies this across all registered methods.
- **Add tests.** CPU-verifiable behavior (configuration, planning, scheduling, metrics) belongs in
  `tests/core` or `tests/unit`; tests that need a runtime profile are marked with
  `@pytest.mark.env`.
- **Describe the runtime you used.** For changes that touch training or evaluation, state the runtime
  profile, backbone, and GPU count you verified on, since CI cannot run GPU paths.

## Adding a method or backbone

The [porting guide](docs/backbone-baseline-porting.md) walks through the full procedure. In outline:

1. Implement the method under `mcitlib/methods/` (private helpers under `mcitlib/methods/_<name>/`).
2. Add a `MethodSpec` to `mcitlib/registry.py`, declaring its runtime profile, training entry,
   required backbone capabilities, and any extra stages.
3. Add its YAML under `configs/methods/`.
4. Verify with `mcitlib config validate`, `mcitlib train --dry-run`, and `mcitlib list`.
5. Document any method-specific protocol under `docs/` and link it from
   [`DOCUMENTATION.md`](DOCUMENTATION.md).

## Documentation

Markdown files under `docs/` are published to <https://ghy0501.github.io/MCITlib/> by
`site/scripts/sync_docs.py`. Add new pages to `docs/`, link them from `DOCUMENTATION.md`, and add a
sidebar entry in `site/docs/.vitepress/config.mts`.
