"""Guard: fail any test that mutates the production info.csv.

If a test escapes its temporary repository and writes to the configured
production CSV, this hook raises with the offending nodeid.

The guard is a no-op when the production CSV does not exist (e.g. CI / fresh
clones), so it does not impose any environmental requirement.
"""
import hashlib
import pathlib
import pytest

from panocrawler.application import load_config, resolve_dataset_path

_PRODUCTION_INFO_PATH = resolve_dataset_path(
    load_config(), load_config().get("metadata_path", "info.csv")
)


def _hash():
    try:
        return hashlib.md5(pathlib.Path(_PRODUCTION_INFO_PATH).read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    before = _hash()
    yield
    after = _hash()
    if before is not None and before != after:
        raise AssertionError(
            f"Test {item.nodeid} mutated the production CSV at {_PRODUCTION_INFO_PATH}. "
            "Use a MetadataRepository rooted under tmp_path to keep the test isolated."
        )
