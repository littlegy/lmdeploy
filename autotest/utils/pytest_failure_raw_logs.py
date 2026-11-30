"""Collect per-test raw HTTP/SSE logs when a case fails (interface triage).

All paths sit under ``config['log_path']`` (same tree as ``tool_calls/``).

Scratch (every test; copied on failure only):
  ``{log_path}/tool_calls/{test}_{YYYYMMDD_HHMMSS}.log`` — tool_parser SSE
  ``{log_path}/reasoning/{test}_{YYYYMMDD_HHMMSS}.log`` — reasoning_parser
  ``{log_path}/protocol_http/{nodeid}_{YYYYMMDD_HHMMSS}.log`` — chat /
  completions / responses HTTP(SSE) wire

Failure bundle (only failed cases):
  ``{log_path}/raw_failed/interface_{case_str}_{port}_{YYYYMMDD_HHMMSS}/``
      interface ``test_restful_interface_local`` nested runs
  ``{log_path}/raw_failed/session_{YYYYMMDD_HHMMSS}/``
      standalone ``pytest autotest/interface/restful/...``

Inside a bundle (one file per failed case):
  ``{safe_nodeid}_{gwN}.failed.log`` — assertion + inlined raw HTTP/SSE sections
  ``index.txt`` — append-only failure index
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import time
import pytest

AUTOTEST_FAILURE_RAW_LOG_DIR_ENV = 'AUTOTEST_FAILURE_RAW_LOG_DIR'

# Subdirs under log_path (scratch); keep in sync with setup_log_file(category=...).
RAW_LOG_CATEGORY_TOOLCALL = 'tool_calls'
RAW_LOG_CATEGORY_REASONING = 'reasoning'
RAW_LOG_CATEGORY_PROTOCOL_HTTP = 'protocol_http'
RAW_LOG_FAILED_BUNDLE_DIR = 'raw_failed'

_RAW_LOG_USER_PROP = 'autotest_raw_log_path'
_RAW_LOG_USER_PROP_PREFIX = f'{_RAW_LOG_USER_PROP}:'

_restful_raw_log: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    'restful_raw_log',
    default=None,
)


def failure_raw_collect_dir() -> str | None:
    raw = os.environ.get(AUTOTEST_FAILURE_RAW_LOG_DIR_ENV, '').strip()
    return raw or None


def failure_raw_bundle_path(log_path: str, bundle_id: str) -> str:
    """``{log_path}/raw_failed/{bundle_id}/``"""
    return os.path.join(log_path, RAW_LOG_FAILED_BUNDLE_DIR, bundle_id)


def interface_failure_bundle_id(case_str: str, port: int, timestamp: str) -> str:
    return f'interface_{case_str}_{port}_{timestamp}'


def session_failure_bundle_id(timestamp: str) -> str:
    return f'session_{timestamp}'


def _scratch_category_from_path(path: str) -> str:
    norm = path.replace('\\', '/')
    for cat in (
            RAW_LOG_CATEGORY_TOOLCALL,
            RAW_LOG_CATEGORY_REASONING,
            RAW_LOG_CATEGORY_PROTOCOL_HTTP,
    ):
        if f'/{cat}/' in norm:
            return cat
    return 'raw'


def bind_restful_raw_log(path: str | None):
    """Bind the active test's scratch log (HTTP exchanges appended here)."""
    return _restful_raw_log.set(path)


def reset_restful_raw_log(token) -> None:
    _restful_raw_log.reset(token)


def _raw_log_user_property_key(path: str) -> str:
    category = _scratch_category_from_path(path)
    return f'{_RAW_LOG_USER_PROP_PREFIX}{category}'


def register_raw_log(request: pytest.FixtureRequest, path: str | None) -> None:
    """Register an on-disk raw log for this test node (tool_calls SSE, etc.)."""
    if not path:
        return
    node = request.node
    prop_key = _raw_log_user_property_key(path)
    legacy_key = _RAW_LOG_USER_PROP
    # Reruns create a new scratch file each attempt; keep only the latest path per category.
    node.user_properties[:] = [
        (key, value)
        for key, value in node.user_properties
        if key not in (prop_key, legacy_key)
    ]
    node.user_properties.append((prop_key, path))


def _safe_nodeid(nodeid: str) -> str:
    return re.sub(r'[^\w\.-]+', '_', nodeid).strip('_')[:240]


def _append_file(path: str, text: str) -> None:
    try:
        with open(path, 'a', encoding='utf-8') as log_file:
            log_file.write(text)
            if not text.endswith('\n'):
                log_file.write('\n')
    except OSError:
        pass


def append_restful_raw_http(
        method: str,
        url: str,
        *,
        request_json: dict | None = None,
        response_status: int | None = None,
        response_headers: dict | None = None,
        response_text: str | None = None,
        stream_lines: list[str] | None = None,
) -> None:
    """Append one HTTP round-trip to the bound ``protocol_http`` scratch file."""
    path = _restful_raw_log.get()
    if not path:
        return
    lines = [
        f'=== {method} {url} ===',
        f'timestamp={time.strftime("%Y-%m-%d %H:%M:%S")}',
    ]
    if request_json is not None:
        try:
            lines.append('--- request json ---')
            lines.append(json.dumps(request_json, ensure_ascii=False, indent=2))
        except (TypeError, ValueError):
            lines.append(f'--- request json (repr) ---\n{request_json!r}')
    if response_status is not None:
        lines.append(f'--- response status={response_status} ---')
    if response_headers:
        lines.append('--- response headers ---')
        for key, value in response_headers.items():
            lines.append(f'{key}: {value}')
    if response_text is not None:
        lines.append('--- response body ---')
        lines.append(response_text)
    if stream_lines:
        lines.append('--- response stream (wire) ---')
        lines.extend(stream_lines)
    lines.append('')
    _append_file(path, '\n'.join(lines))


def _collect_raw_paths(item: pytest.Item) -> list[str]:
    """Latest scratch file per category (protocol_http vs tool_calls, etc.)."""
    newest_by_cat: dict[str, str] = {}
    for key, value in item.user_properties:
        if not value:
            continue
        if not (key == _RAW_LOG_USER_PROP or key.startswith(_RAW_LOG_USER_PROP_PREFIX)):
            continue
        path = str(value)
        if not os.path.isfile(path):
            continue
        category = _scratch_category_from_path(path)
        previous = newest_by_cat.get(category)
        if previous is None or os.path.getmtime(path) >= os.path.getmtime(previous):
            newest_by_cat[category] = path
    return list(newest_by_cat.values())


def _read_scratch_file(path: str) -> str:
    try:
        with open(path, encoding='utf-8', errors='replace') as scratch:
            return scratch.read()
    except OSError as exc:
        return f'(could not read {path}: {exc})\n'


def _effective_reruns(item: pytest.Item) -> int:
    """Per-test rerun budget (``@pytest.mark.flaky`` overrides CLI ``--reruns``)."""
    flaky = item.get_closest_marker('flaky')
    if flaky is not None:
        reruns = flaky.kwargs.get('reruns')
        if reruns is not None:
            return int(reruns)
    return int(getattr(item.config.option, 'reruns', 0) or 0)


def _is_final_failed_attempt(item: pytest.Item) -> bool:
    """Skip raw collect on intermediate ``pytest-rerunfailures`` / flaky attempts."""
    reruns = _effective_reruns(item)
    if reruns <= 0:
        return True
    execution_count = int(getattr(item, 'execution_count', 1) or 1)
    return execution_count > reruns


def _copy_to_collect_dir(item: pytest.Item, rep: pytest.TestReport) -> list[str]:
    dest_dir = failure_raw_collect_dir()
    if not dest_dir:
        return []
    os.makedirs(dest_dir, exist_ok=True)
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'master')
    base = _safe_nodeid(item.nodeid)
    bundle_path = os.path.join(dest_dir, f'{base}_{worker}.failed.log')
    raw_paths = sorted(
        _collect_raw_paths(item),
        key=_scratch_category_from_path,
    )
    lines = [
        '===== test failure =====',
        f'nodeid={item.nodeid}',
        f'worker={worker}',
        f'outcome={rep.outcome}',
        f'timestamp={time.strftime("%Y-%m-%d %H:%M:%S")}',
        '',
        '===== assertion =====',
    ]
    if rep.longrepr:
        lines.append(str(rep.longrepr))
    else:
        lines.append('(no longrepr)')
    lines.append('')
    if raw_paths:
        for src in raw_paths:
            category = _scratch_category_from_path(src)
            lines.extend([
                f'===== raw {category} =====',
                f'source={src}',
                '',
                _read_scratch_file(src).rstrip(),
                '',
            ])
    else:
        lines.extend([
            '===== raw HTTP/SSE =====',
            '(no scratch log registered for this test)',
            '',
        ])
    try:
        with open(bundle_path, 'w', encoding='utf-8') as bundle_file:
            bundle_file.write('\n'.join(lines))
            if not lines[-1].endswith('\n'):
                bundle_file.write('\n')
    except OSError as exc:
        print(f'warning: could not write {bundle_path}: {exc}', flush=True)
        return []
    index_path = os.path.join(dest_dir, 'index.txt')
    try:
        with open(index_path, 'a', encoding='utf-8') as index_file:
            index_file.write(
                f'{time.strftime("%Y-%m-%d %H:%M:%S")}\t{worker}\t'
                f'{item.nodeid}\t{bundle_path}\n',
            )
    except OSError:
        pass
    print(
        f'failed case bundle log: {bundle_path}',
        flush=True,
    )
    return [bundle_path]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    rep = outcome.get_result()
    if rep.when != 'call' or not rep.failed:
        return
    if not _is_final_failed_attempt(item):
        return
    _copy_to_collect_dir(item, rep)