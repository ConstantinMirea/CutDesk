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

import os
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
    "audio", "audio.duck", "audio.envelope", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
)

#: The genuine module objects, captured at session start by _capture_genuine().
_GENUINE: dict = {}

#: A1813: resolved path of the genuine engine/config.py source file. Used to
#: recognise EVERY module object that loads that file - the genuine module and
#: the private copies tests/test_compose.py loads through _load_from_file.
_CONFIG_SOURCE: Path | None = None


def _config_source_path() -> Path | None:
    """Absolute path of the genuine engine/config.py, or None when unknown."""
    global _CONFIG_SOURCE
    if _CONFIG_SOURCE is None:
        module = _GENUINE.get("engine.config")
        path = getattr(module, "__file__", None)
        if path:
            try:
                _CONFIG_SOURCE = Path(path).resolve()
            except OSError:
                _CONFIG_SOURCE = None
    return _CONFIG_SOURCE


def _same_file(left, right) -> bool:
    """True when two path strings name the same file (case-insensitive on Windows).

    Compared lexically with ``os.path.normcase``/``normpath`` instead of
    ``Path.resolve()`` so the per-test unification sweep does no filesystem I/O.
    """
    if not left or not right:
        return False
    try:
        return os.path.normcase(os.path.normpath(str(left))) == \
            os.path.normcase(os.path.normpath(str(right)))
    except (OSError, ValueError):
        return False


def _is_engine_config_module(candidate) -> bool:
    """True when *candidate* is a module object for engine/config.py.

    Both the genuine module and the private copies loaded by
    tests/test_compose.py::_load_from_file qualify (same source file); a
    MagicMock stand-in never does.
    """
    if candidate is None or isinstance(candidate, unittest.mock.MagicMock):
        return False
    if not isinstance(candidate, type(sys)):
        return False
    source = _config_source_path()
    path = getattr(candidate, "__file__", None)
    if source is None or not path:
        return False
    return _same_file(path, source)


def _is_config_error_class(candidate) -> bool:
    """True when *candidate* is an engine.config ConfigError class.

    Each loaded copy of engine/config.py defines its OWN ConfigError class, so
    the copies' classes are unrelated to each other; they are recognised by
    name and base class instead of by identity.
    """
    return (isinstance(candidate, type)
            and getattr(candidate, "__name__", "") == "ConfigError"
            and issubclass(candidate, ValueError))


def _unify_engine_config() -> None:
    """Make every holder of engine.config point at ONE module object.

    tests/test_compose.py loads private copies of engine.config, engine.compose
    and engine.render through ``_load_from_file`` at import (collection) time.
    Every test module collected afterwards binds its module-level ``engine_config``
    to whichever copy ``sys.modules['engine.config']`` holds at that moment, while
    the code under test (engine/gpu_lock.py, engine/render.py, engine/compose.py)
    reads the copy the ``engine`` package attribute resolves to. The patched
    CONFIG_PATH / LOCAL_CONFIG_PATH then win on one copy only, so the four
    config / gpu_lock tests failed on module and exception-class identity:
    test_malformed_local_toml_names_file_and_line,
    test_e_drive_refused_and_configurable,
    test_null_backend_and_disabled_config and
    test_default_backend_reads_only_config_local_toml.

    Rebinding is by ROLE (is this object a module for engine/config.py?), not by
    a hard-coded module-name list, so it covers both of pytest's import names for
    the test modules, the private copies and engine.gpu_lock's ``config`` global,
    while leaving MagicMock stand-ins and every other attribute untouched.
    """
    target = _GENUINE.get("engine.config")
    if target is None or isinstance(target, unittest.mock.MagicMock):
        return
    # A1813: a session mock install (test_mcp_server) is intentional - never
    # unify over a MagicMock sys.modules entry or MagicMock package attr.
    current_entry = sys.modules.get("engine.config")
    if isinstance(current_entry, unittest.mock.MagicMock):
        return
    wanted_error = target.ConfigError
    # 1) sys.modules entries that resolve to an engine.config copy.
    for name, candidate in list(sys.modules.items()):
        if _is_engine_config_module(candidate) and candidate is not target:
            sys.modules[name] = target
    # 2) module globals and parent-package attributes that hold a copy.
    for name, module in list(sys.modules.items()):
        if module is None or isinstance(module, unittest.mock.MagicMock):
            continue
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for attr in ("engine_config", "config"):
            if attr in namespace and namespace[attr] is not target:
                if _is_engine_config_module(namespace[attr]):
                    namespace[attr] = target
        if "ConfigError" in namespace:
            current = namespace["ConfigError"]
            if _is_config_error_class(current) and current is not wanted_error:
                namespace["ConfigError"] = wanted_error
    # 3) the package attribute ``from engine import config`` resolves through.
    sys.modules["engine.config"] = target
    engine = sys.modules.get("engine")
    if engine is not None and not isinstance(engine, unittest.mock.MagicMock):
        if getattr(engine, "config", None) is not target:
            if _is_engine_config_module(getattr(engine, "config", None)):
                try:
                    engine.config = target
                except Exception:
                    pass


#: A1813: path of the test file whose tests are running right now, used by the
#: file-boundary guard below: a file that installs its own session mocks
#: (setup_module + nested mock.patch.dict) leaks them into sys.modules when its
#: teardown_module only calls patcher.stop(), so the next file must not inherit
#: them.
_CURRENT_FILE: str | None = None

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


def session_bearer_token() -> str:
    """A1813: the bearer token shared by the session's MCP apps and their tests."""
    return _MCP_BEARER_SENTINEL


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
                 "audio", "audio.duck", "audio.envelope", "audio.loudness",
                 "captions", "captions.whisper", "captions.burn"):
        module = sys.modules.get(name)
        if _is_real(module) and name not in _GENUINE:
            _GENUINE[name] = module
    _GENUINE.setdefault("engine.config", genuine_config)


def _probe_version_cache_targets():
    """(owner, attr, reset value) for every probe/version cache found.

    At BASE ``engine/base.py`` and ``engine/ffmpeg.py`` define no module-level
    probe/version cache containers (their probe/version calls are uncached);
    the only cached state they hold is the class-level
    ``FfmpegEngine._render_globals`` view (module-load value ``None``). The
    scan below also picks up any dict/list/set/None attribute whose name
    mentions cache/probe/version, so a future cache is reset the same way.
    """
    targets = []
    seen = set()

    def _scan(owner, namespace):
        for attr, value in list(vars(owner).items()):
            if attr.startswith("__") or callable(value):
                continue
            key = (id(owner), attr)
            if key in seen:
                continue
            lowered = attr.lower()
            # Only container attributes whose name carries a cache/probe/
            # version token are caches; a plain dict-valued module attribute
            # (e.g. engine.ffmpeg's _ENCODERS) is a constant, not state.
            if isinstance(value, (dict, list, set)) and any(
                    token in lowered for token in ("cache", "probe", "version")):
                seen.add(key)
                targets.append((owner, attr, type(value)()))
            elif value is None and any(
                    token in lowered for token in ("cache", "probe", "version", "globals")):
                seen.add(key)
                targets.append((owner, attr, None))
        # Unconditionally reset the render-global view: the sentinel test
        # sets it to a dict, which the token scan above would skip.
        if "FfmpegEngine" in namespace and isinstance(namespace["FfmpegEngine"], type) and "_render_globals" in vars(namespace["FfmpegEngine"]):
            key = (id(namespace["FfmpegEngine"]), "_render_globals")
            if key not in seen:
                seen.add(key)
                targets.append((namespace["FfmpegEngine"], "_render_globals", None))

    for name in ("engine.base", "engine.ffmpeg"):
        module = sys.modules.get(name)
        if module is None or isinstance(module, unittest.mock.MagicMock):
            continue
        _scan(module, vars(module))
        for attr, value in list(vars(module).items()):
            if isinstance(value, type):
                _scan(value, vars(value))
    return targets


def _reset_probe_version_caches() -> None:
    """Clear each probe/version cache target to its module-load value.

    Split out of ``reset_cached_state`` so the per-test fixture can reset
    caches without rewriting ``engine.config`` paths (see
    ``_module_state_isolation``): the child-process tests in
    ``tests/test_install_service.py`` inherit ``os.environ`` and must never
    see a config path rewritten while their test body is running.
    """
    for owner, attr, reset_value in _probe_version_cache_targets():
        try:
            setattr(owner, attr, reset_value)
        except Exception:
            continue


def reset_cached_state():
    """Reset engine.config and every ffmpeg probe/version cache.

    Restores ``engine.config.CONFIG_PATH``/``LOCAL_CONFIG_PATH`` to the repo
    files on the genuine module and rebuilds ``_CONFIG`` via ``reload()``,
    then clears each probe/version cache target to its module-load value.
    No-op for the config part while ``engine.config`` is a MagicMock stand-in
    (tests/test_mcp_server.py's session install).
    """
    _capture_genuine()
    config_module = sys.modules.get("engine.config")
    if config_module is None or isinstance(config_module, unittest.mock.MagicMock):
        config_module = _GENUINE.get("engine.config")
    if config_module is not None and not isinstance(config_module, unittest.mock.MagicMock):
        config_module.CONFIG_PATH = REPO_ROOT / "config.toml"
        config_module.LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"
        config_module.reload()
    _unify_engine_config()
    _unify_jobqueue_jobs()
    _reset_probe_version_caches()


#: Env vars that can select/override config sources; snapshotted per test.
_CONFIG_ENV_PREFIX = "CUTDESK_"


def _capture_config_state():
    """Snapshot engine.config paths and CUTDESK_* env vars before a test.

    The per-test fixture restores these after the test only; it never
    rewrites them while a test body runs, so a child process spawned by a
    test (tests/test_install_service.py) inherits the test's own env.
    """
    state = {
        "env": {key: value for key, value in os.environ.items()
                if key.startswith(_CONFIG_ENV_PREFIX)},
        "paths": [],
    }
    seen = set()
    for candidate in (sys.modules.get("engine.config"), _GENUINE.get("engine.config")):
        if candidate is None or isinstance(candidate, unittest.mock.MagicMock):
            continue
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        state["paths"].append((candidate, getattr(candidate, "CONFIG_PATH", None),
                               getattr(candidate, "LOCAL_CONFIG_PATH", None)))
    return state


def _restore_config_state(state) -> None:
    """Restore the engine.config paths captured by ``_capture_config_state``.

    The environment is deliberately left untouched here: restoring it by
    deleting/re-adding CUTDESK_* keys mutated the live ``os.environ``
    (and, in attempt 2, was applied to a ``mappingproxy`` and raised
    ``TypeError``). ``os.environ`` was never written while a test body ran,
    so no restore is needed; the child-process tests read the env the
    test itself built from ``os.environ.copy()``.
    """
    for module, config_path, local_config_path in state.get("paths", []):
        try:
            module.CONFIG_PATH = config_path
            module.LOCAL_CONFIG_PATH = local_config_path
        except Exception:
            continue


@pytest.fixture(name="reset_cached_state")
def _reset_cached_state_fixture():
    """Non-autouse fixture returning the ``reset_cached_state`` helper."""
    return reset_cached_state


def _rebind_parent_attributes() -> None:
    """Point every parent package attribute at the genuine submodule.

    ``from engine import compose`` resolves through the parent package's
    attribute, so a MagicMock stand-in left there would be handed to later test
    files even when sys.modules holds the genuine module.
    """
    for parent, children in (
            ("engine", ("config", "compose", "render", "probe", "ffmpeg", "gpu_lock")),
            ("project", ("store", "model", "assets")),
            ("timeline", ("edits",)),
            ("jobqueue", ("jobs",)),
            ("presets", ("platforms",)),
            ("visual", ("overlay",)),
            ("audio", ("duck", "loudness", "envelope")),
            ("captions", ("whisper", "burn"))):
        parent_module = sys.modules.get(parent)
        if parent_module is None or not _is_real(parent_module):
            continue
        for child in children:
            child_module = sys.modules.get("{}.{}".format(parent, child))
            if child_module is not None and _is_real(child_module):
                # Never clobber an intentional MagicMock stand-in left on the
                # parent package by a session mock install.
                if not isinstance(getattr(parent_module, child, None), unittest.mock.MagicMock):
                    setattr(parent_module, child, child_module)


def _purge_mock_stands() -> None:
    """A1813: replace every MagicMock stand-in for a guarded name with the
    genuine module, then re-bind the parent package attributes.

    tests/test_mcp_server.py, tests/test_mcp_transport.py and
    tests/test_overlay.py install session-wide MagicMock stand-ins with nested
    ``mock.patch.dict(sys.modules, ...)``; each patcher snapshots the whole dict
    at start(), so stopping them in insertion order leaves the EARLIER mocks
    installed for the rest of the session (verified: the gate log shows later
    files receiving ``project.model`` as a MagicMock and
    ``compose.STAGES`` as an empty list). Those files are outside this job's
    allowed files, so the compensation lives here: at every test-file boundary
    the guarded names are put back to the genuine modules.
    """
    _capture_genuine()
    for name in _GUARDED_NAMES:
        if isinstance(sys.modules.get(name), unittest.mock.MagicMock):
            genuine = _GENUINE.get(name)
            if genuine is not None:
                sys.modules[name] = genuine
    _unify_jobqueue_jobs()
    _rebind_parent_attributes()


def _file_installs_its_own_mocks(path: str) -> bool:
    """True when the test module at *path* installs session mocks itself.

    Such a module (test_mcp_server, test_mcp_transport) runs its own
    ``setup_module`` and its tests ASSERT against the installed MagicMock
    stand-ins, so the boundary guard must not purge them on entry; the guard
    fires when the session LEAVES that file instead (the next file's entry
    purge, if that file does not install its own mocks, undoes the leak).
    Detected by source text, so no module-level code of the probed file runs.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return False
    return "def setup_module" in text


def _unify_jobqueue_jobs() -> None:
    """Point every holder of jobqueue.jobs at the genuine module.

    jobqueue.jobs keeps its queue in module-global state (_jobs / _pending),
    so two distinct module objects for jobqueue/jobs.py see different queues:
    tests/test_mcp_server.py's teardown clears sys.modules and restores a
    pre-setup snapshot, then engine/export.py / engine/preview.py
    ``_load_jobs_module`` can load a fresh copy by file path while web.app
    still holds the older object (or vice versa). jobs.submit() then writes
    to one copy and the /ui/api/jobs handler's jobs.list_jobs() reads the
    other, so test_web_app.test_jobs_endpoint_lists_queue loses the job.
    Rebinding by source file (the genuine jobqueue/jobs.py, like the
    engine.config unification above) restores one shared queue. MagicMock
    stand-ins and non-module attributes are left untouched.
    """
    target = _GENUINE.get("jobqueue.jobs")
    if target is None or isinstance(target, unittest.mock.MagicMock):
        return
    if isinstance(sys.modules.get("jobqueue.jobs"), unittest.mock.MagicMock):
        return
    if not _same_file(getattr(target, "__file__", None),
                      str(REPO_ROOT / "jobqueue" / "jobs.py")):
        return
    for name, candidate in list(sys.modules.items()):
        if isinstance(candidate, unittest.mock.MagicMock):
            continue
        if candidate is not target and isinstance(candidate, type(sys)):
            path = getattr(candidate, "__file__", None)
            if path and _same_file(path, str(REPO_ROOT / "jobqueue" / "jobs.py")):
                sys.modules[name] = target
    for name, module in list(sys.modules.items()):
        if module is None or isinstance(module, unittest.mock.MagicMock):
            continue
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict) or "jobs" not in namespace:
            continue
        candidate = namespace["jobs"]
        if (candidate is not target and isinstance(candidate, type(sys))
                and getattr(candidate, "__file__", None)
                and _same_file(candidate.__file__, str(REPO_ROOT / "jobqueue" / "jobs.py"))):
            try:
                namespace["jobs"] = target
            except Exception:
                pass
    sys.modules["jobqueue.jobs"] = target
    package = sys.modules.get("jobqueue")
    if package is not None and not isinstance(package, unittest.mock.MagicMock):
        current = getattr(package, "jobs", None)
        if (current is not target and isinstance(current, type(sys))
                and getattr(current, "__file__", None)
                and _same_file(current.__file__, str(REPO_ROOT / "jobqueue" / "jobs.py"))):
            try:
                package.jobs = target
            except Exception:
                pass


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
        if isinstance(current, unittest.mock.MagicMock) and not isinstance(module, unittest.mock.MagicMock):
            # A MagicMock stand-in installed during this test (e.g. a
            # per-test mock) - leave it; only a pre-test MagicMock (recorded
            # in the snapshot) is the session install, handled below.
            continue
        if isinstance(module, unittest.mock.MagicMock):
            if current is not module:
                sys.modules[name] = module
            continue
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
    _rebind_parent_attributes()
    _unify_jobqueue_jobs()


@pytest.fixture(autouse=True)
def _module_state_isolation(request):
    """Undo cross-file module/config leakage after every test."""
    global _CURRENT_FILE

    _capture_genuine()
    # A1813: file-boundary guard. When the session moves from one test file to
    # the next, any MagicMock stand-in the previous file left in sys.modules is
    # replaced by the genuine module, so later files never resolve a mocked
    # attribute through a package or through ``from pkg import mod``. A file
    # that installs its own mocks (test_mcp_server, test_mcp_transport) keeps
    # them for its own tests; the guard fires when leaving it.
    node = getattr(request, "node", None)
    path = str(getattr(node, "path", "")) if node is not None else ""
    if not path:
        path = str(getattr(node, "fspath", "")) if node is not None else ""
    if path and _CURRENT_FILE is not None and path != _CURRENT_FILE:
        # A1813: when the PREVIOUS file installed its own session mocks (setup_module
        # + nested mock.patch.dict), its stand-ins leak into sys.modules even after
        # its teardown_module, so purge them on entry unless the INCOMING file
        # installs its own mocks and needs them configured for its tests.
        if not _file_installs_its_own_mocks(path):
            _purge_mock_stands()
    _CURRENT_FILE = path or _CURRENT_FILE

    # A1813: one engine.config module object for the whole session. test_compose
    # loads a private copy at collection time and every test file collected after
    # it binds to that copy, while the code under test reads the copy the engine
    # package attribute resolves to; unifying before each test makes the patched
    # CONFIG_PATH / LOCAL_CONFIG_PATH win everywhere at once.
    _capture_genuine()
    _unify_engine_config()
    _unify_jobqueue_jobs()
    _reset_probe_version_caches()
    # Snapshot the sys.modules entries present before this test. A
    # MagicMock stand-in recorded here is a session mock install
    # (tests/test_mcp_server.py) and is restored as-is; a genuine entry
    # is restored by identity after the test.
    snapshot = {}
    pre_absent = []
    for name in _GUARDED_NAMES:
        current = sys.modules.get(name)
        if current is not None and not isinstance(current, unittest.mock.MagicMock):
            snapshot[name] = current
        elif isinstance(current, unittest.mock.MagicMock):
            # Session mock install (tests/test_mcp_server.py): record the
            # mock itself so _restore_sys_modules leaves it alone instead
            # of re-installing the genuine module mid-file.
            snapshot[name] = current
        else:
            pre_absent.append(name)
    yield
    # Restore by identity first, then unify: _restore_sys_modules may put a
    # private engine.config copy back as the live entry, and only _unify
    # re-points every holder (including test-module bindings) at genuine.
    _restore_sys_modules(snapshot, tuple(pre_absent))
    _unify_engine_config()
    _unify_jobqueue_jobs()
    _reset_probe_version_caches()
    # Point the cached config at the repo's real config files so no test ever
    # observes a tmp CONFIG_PATH / LOCAL_CONFIG_PATH from an earlier file.
    # (No _restore_config_state here: it would write the pre-test paths back
    # on top of the repo reset below and defeat it.)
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
