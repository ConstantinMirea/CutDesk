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
#: named in the job spec plus the parent packages they hang under.
_GUARDED_NAMES = (
    "engine.config", "engine.compose", "engine.render",
    "presets.platforms", "visual.overlay",
    "engine", "presets", "visual",
)

#: The genuine module objects, captured at session start by _capture_genuine().
_GENUINE: dict = {}


def _is_real(module) -> bool:
    """True when the module is a genuine module, not a MagicMock stand-in."""
    return not isinstance(module, unittest.mock.MagicMock)


def _capture_genuine() -> None:
    """Import the genuine modules once and keep them for later wiring."""
    import importlib

    genuine_config = importlib.import_module("engine.config")
    for name in ("engine", "presets", "visual",
                 "engine.config", "engine.compose", "engine.render",
                 "presets.platforms", "visual.overlay"):
        module = sys.modules.get(name)
        if _is_real(module) and name not in _GENUINE:
            _GENUINE[name] = module
    _GENUINE.setdefault("engine.config", genuine_config)


def _unify_engine_config() -> None:
    """Collapse engine.config to ONE module object for this session.

    tests/test_compose.py loads private copies of engine.config / engine.compose
    / engine.render with ``_load_from_file`` and keeps module-level references
    (``engine_config``); tests/test_config.py and tests/test_gpu_lock.py may
    bind their module-level ``engine_config`` (and their ``ConfigError``
    import) to such a private copy while engine/gpu_lock.py does ``from engine
    import config`` and sees the genuine sys.modules one. The patched
    CONFIG_PATH / LOCAL_CONFIG_PATH then win on the private copy only, so the
    config/gpu_lock tests failed on module and exception-class identity. Point
    sys.modules['engine.config'], the engine.config attribute on the engine
    package and EVERY holder attribute that references an engine.config module
    (or its ConfigError class) at the one genuine object here, before each test.
    """
    genuine = _GENUINE.get("engine.config")
    if genuine is None:
        return
    if sys.modules.get("engine.config") is not genuine:
        sys.modules["engine.config"] = genuine
    engine = sys.modules.get("engine")
    if engine is not None and _is_real(engine) and getattr(engine, "config", None) is not genuine:
        engine.config = genuine
    # Rebind every module-level holder that references a DIFFERENT engine.config
    # module object (the private copies tests/test_compose.py and
    # tests/test_render.py load) or its ConfigError class, so one object wins
    # everywhere: test_config.engine_config, test_gpu_lock.engine_config,
    # gpu_lock.config, engine.compose.engine_config and friends.
    genuine_config_error = genuine.ConfigError
    for module in list(sys.modules.values()):
        if not _is_real(module) or module is genuine:
            continue
        for attr in ("engine_config", "config", "ConfigError"):
            try:
                value = getattr(module, attr, None)
            except Exception:
                continue
            if (isinstance(value, type(sys)) and value.__name__ == "engine.config"
                    and value is not genuine):
                setattr(module, attr, genuine)
            elif (isinstance(value, type) and value is not genuine_config_error
                    and getattr(value, "__module__", None) == "engine.config"
                    and value.__name__ == "ConfigError"):
                setattr(module, attr, genuine_config_error)


def _restore_sys_modules(snapshot: dict) -> None:
    """Put the five guarded sys.modules entries back as they were pre-test.

    Only restores names that were genuinely present before the test ran; a
    MagicMock stand-in installed by test_mcp_server's session mocks is left
    untouched (that install is intentional and self-healing via its
    teardown_module).
    """
    for name, module in snapshot.items():
        current = sys.modules.get(name)
        if current is not module and _is_real(module):
            sys.modules[name] = module
    # Keep parent-package attributes pointing at the genuine modules so
    # ``from engine import compose`` style lookups never resolve a stale or
    # mocked attribute for later test files. Only wire names that are actually
    # present in sys.modules right now: a session that never imported
    # engine.compose (e.g. the TESTCMD files) must not raise KeyError here.
    engine = sys.modules.get("engine")
    if engine is not None:
        compose_module = sys.modules.get("engine.compose")
        if compose_module is not None and _is_real(compose_module):
            engine.compose = compose_module
        config_module = sys.modules.get("engine.config")
        if config_module is not None and _is_real(config_module):
            engine.config = config_module


@pytest.fixture(autouse=True)
def _module_state_isolation():
    """Undo cross-file module/config leakage after every test."""
    _capture_genuine()
    _unify_engine_config()
    snapshot = {}
    for name in _GUARDED_NAMES:
        if name in sys.modules:
            snapshot[name] = sys.modules[name]
    yield
    _restore_sys_modules(snapshot)
    # Point the cached config at the repo's real config files so no test ever
    # observes a tmp CONFIG_PATH / LOCAL_CONFIG_PATH from an earlier file.
    try:
        import engine.config as engine_config
        engine_config_module = _GENUINE.get("engine.config", engine_config)
        engine_config_module.CONFIG_PATH = REPO_ROOT / "config.toml"
        engine_config_module.LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"
        engine_config_module.reload()
    except Exception:
        # A test that intentionally patches engine.config (e.g. test_config's
        # autouse _clean_config or a missing base file) must not explode the
        # session teardown; the next file's own fixture re-establishes state.
        pass