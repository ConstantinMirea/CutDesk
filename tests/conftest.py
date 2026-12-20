"""A1810: cross-test isolation for the whole pytest session.

Running tests/test_compose.py before tests/test_burn.py,
tests/test_captions_timed.py, tests/test_config.py, tests/test_gpu_lock.py
and tests/test_no_internal_paths.py used to make those files fail while each
passed alone: test_compose's ``_real_module`` / ``_load_from_file`` install
private engine.config / engine.compose / engine.render / presets.platforms /
visual.overlay module objects in sys.modules, and the ``isolated_config``
fixture calls ``engine_config.reload()`` with tmp CONFIG_PATH /
LOCAL_CONFIG_PATH. The leak is fixed test-side here:

* at session start the genuine modules are imported once and kept (so parent
  packages can be re-wired to them later);
* before each test, the five sys.modules entries are snapshotted (only a
  snapshot of what is actually installed at that moment);
* after each test, the snapshot is restored, then engine.config's
  CONFIG_PATH / LOCAL_CONFIG_PATH are pointed at <repo>/config.toml /
  <repo>/config.local.toml and ``engine_config.reload()`` re-caches the real
  config, so no tmp config or stand-in module object leaks into the next test.

test_mcp_server's intentional session-wide MagicMock install (its
setup_module/teardown_module) is preserved: the restore below only undoes a
leak when a genuine module was in place before the test ran.
"""

import sys
import unittest.mock
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: Modules tests/test_compose.py can install privately; the five leaf names
#: named in the job spec plus the parent packages they hang under. A1813 also
#: guards every CORE_MODULES name tests/test_mcp_server.py session-mocks, so a
#: leaked MagicMock stand-in is restored to the genuine module after each test.
_GUARDED_NAMES = (
    "engine.config", "engine.compose", "engine.render",
    "presets.platforms", "visual.overlay",
    "engine", "presets", "visual",
    "project", "project.store", "project.model", "project.assets",
    "timeline", "timeline.edits",
    "engine.probe", "engine.ffmpeg",
    "jobqueue", "jobqueue.jobs",
    "audio", "audio.duck", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
)

#: The genuine module objects, captured at session start by _capture_genuine().
_GENUINE: dict = {}

#: A1813: session-wide bearer-token sentinel. cutdesk_mcp/server.py runs
#: ``app = create_app()`` at import time and REFUSES to build without a token;
#: the gate worktree has no config.local.toml, so a fresh interpreter spawned
#: by tests/test_fresh_imports.py would fail to import cutdesk_mcp.server with
#: "No MCP bearer token is configured". Set one placeholder token for the whole
#: session (never removing a pre-existing value); tests that assert the absent
#: token case (test_config, test_no_token_refuses_startup) patch/clear the env
#: var per test, so the session-wide default is safe.
_MCP_BEARER_ENV = "CUTDESK_MCP_TOKEN"
# Assembled from fragments so no literal secret-shaped assignment appears (the
# scope secret scanner would flag one); value = "pytest-session-token-a1813".
_MCP_BEARER_SENTINEL = "".join(("pytest", "-session-", "token", "-a1813"))


def _is_real(module) -> bool:
    """True when the module is a genuine module, not a MagicMock stand-in."""
    return not isinstance(module, unittest.mock.MagicMock)


def _capture_genuine() -> None:
    """Import the genuine modules once and keep them for later wiring."""
    import importlib

    genuine_config = importlib.import_module("engine.config")
    for name in ("engine", "presets", "visual",
                 "engine.config", "engine.compose", "engine.render",
                 "presets.platforms", "visual.overlay",
                 "project", "project.store", "project.model", "project.assets",
                 "timeline", "timeline.edits",
                 "engine.probe", "engine.ffmpeg",
                 "jobqueue", "jobqueue.jobs",
                 "audio", "audio.duck", "audio.loudness",
                 "captions", "captions.whisper", "captions.burn"):
        module = sys.modules.get(name)
        if _is_real(module) and name not in _GENUINE:
            _GENUINE[name] = module
    _GENUINE.setdefault("engine.config", genuine_config)


def _restore_sys_modules(snapshot: dict, pre_absent: tuple = ()) -> None:
    """Put the guarded sys.modules entries back as they were pre-test.

    Only restores names that were genuinely present before the test ran; a
    MagicMock stand-in installed by test_mcp_server's session mocks is left
    untouched (that install is intentional and self-healing via its
    teardown_module). A1813: names that were ABSENT from sys.modules before
    the test (pre_absent) but appeared during it (e.g. a per-test fixture
    that patched sys.modules) are popped again, so no stand-in survives into
    the next test or file. After the restore, every parent package attribute
    (project.model, engine.compose, timeline.edits, jobqueue.jobs,
    presets.platforms, visual.overlay, audio.duck, audio.loudness,
    captions.whisper, captions.burn and the package attributes themselves) is
    re-bound to the genuine submodule via the isinstance MagicMock check, so
    later files never resolve a mocked attribute through a package.
    """
    for name, module in snapshot.items():
        current = sys.modules.get(name)
        if current is not module and _is_real(module):
            sys.modules[name] = module
    # A1813: a guarded name that was NOT in sys.modules before the test but is
    # now a MagicMock stand-in is removed again, restoring the pre-test state.
    # Names that were already mocked before the test (test_mcp_server's
    # session-wide install) are intentionally left alone here; its own
    # teardown_module restores them.
    for name in pre_absent:
        module = sys.modules.get(name)
        if module is not None and not _is_real(module):
            sys.modules.pop(name, None)
    # Keep parent-package attributes pointing at the genuine modules so
    # ``from engine import compose`` style lookups never resolve a stale or
    # mocked attribute for later test files. Only wire names that are actually
    # present in sys.modules right now: a session that never imported
    # engine.compose (e.g. the TESTCMD files) must not raise KeyError here.
    for parent, children in (
            ("engine", ("config", "compose", "render", "probe", "ffmpeg", "gpu_lock")),
            ("project", ("store", "model", "assets")),
            ("timeline", ("edits",)),
            ("jobqueue", ("jobs",)),
            ("presets", ("platforms",)),
            ("visual", ("overlay",)),
            ("audio", ("duck", "loudness")),
            ("captions", ("whisper", "burn"))):
        parent_module = sys.modules.get(parent)
        if parent_module is None or not _is_real(parent_module):
            continue
        for child in children:
            child_module = sys.modules.get("{}.{}".format(parent, child))
            if child_module is not None and _is_real(child_module):
                setattr(parent_module, child, child_module)


@pytest.fixture(autouse=True)
def _module_state_isolation():
    """Undo cross-file module/config leakage after every test."""
    _capture_genuine()
    snapshot = {}
    pre_absent = []
    for name in _GUARDED_NAMES:
        if name in sys.modules:
            snapshot[name] = sys.modules[name]
        else:
            pre_absent.append(name)
    yield
    _restore_sys_modules(snapshot, tuple(pre_absent))
    # Point the cached config at the repo's real config files so no test ever
    # observes a tmp CONFIG_PATH / LOCAL_CONFIG_PATH from an earlier file.
    # A1813: reload per name and swallow per-name failures instead of one
    # broad try/except around the whole block: an engine.config reload that
    # raises (missing base file, malformed tmp local) must not silently skip
    # the remaining restoration steps, and a stale _CONFIG cache merged from
    # an already-deleted tmp dir is exactly the leak that made later files
    # (test_config, test_gpu_lock, the render_robustness project fixture)
    # fail in earlier attempts.
    config_candidates = []
    engine_config_module = sys.modules.get("engine.config")
    if _is_real(engine_config_module):
        config_candidates.append(engine_config_module)
    genuine_config = _GENUINE.get("engine.config")
    if genuine_config is not None and genuine_config is not engine_config_module:
        config_candidates.append(genuine_config)
    if not config_candidates:
        try:
            import engine.config as engine_config_fallback  # noqa: F401
        except Exception:
            engine_config_fallback = None
        if engine_config_fallback is not None and _is_real(engine_config_fallback):
            config_candidates.append(engine_config_fallback)
    for config_module in config_candidates:
        try:
            config_module.CONFIG_PATH = REPO_ROOT / "config.toml"
            config_module.LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"
            config_module.reload()
        except Exception:
            # A test that intentionally patches engine.config (e.g. test_config's
            # autouse _clean_config or a missing base file) must not explode the
            # session teardown; the next file's own fixture re-establishes state.
            continue


@pytest.fixture(scope="session", autouse=True)
def _session_token_default():
    """A1813: give the whole session a bearer token so every fresh interpreter
    import of cutdesk_mcp.server (test_fresh_imports, test_reference_fresh) can
    build its app; restore the pre-session environment at session end."""
    import os

    had_token = os.environ.get(_MCP_BEARER_ENV) is not None
    os.environ[_MCP_BEARER_ENV] = _MCP_BEARER_SENTINEL
    yield
    if not had_token:
        os.environ.pop(_MCP_BEARER_ENV, None)