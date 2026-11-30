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

Inside a bundle:
  ``{category}_{safe_nodeid}_{gwN}.raw.log`` — raw wire copy
  ``{safe_nodeid}_{gwN}.failure.txt`` — assertion / longrepr
  ``index.txt`` — append-only failure index
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import shutil
import time
import pytest

AUTOTEST_FAILURE_RAW_LOG_DIR_ENV = 'AUTOTEST_FAILURE_RAW_LOG_DIR'

# Subdirs under log_path (scratch); keep in sync with setup_log_file(category=...).
RAW_LOG_CATEGORY_TOOLCALL = 'tool_calls'
RAW_LOG_CATEGORY_REASONING = 'reasoning'
RAW_LOG_CATEGORY_PROTOCOL_HTTP = 'protocol_http'
RAW_LOG_FAILED_BUNDLE_DIR = 'raw_failed'

_RAW_LOG_USER_PROP = 'autotest_raw_log_path'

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


def register_raw_log(request: pytest.FixtureRequest, path: str | None) -> None:
    """Register an on-disk raw log for this test node (tool_calls SSE, etc.)."""
    if not path:
        return
    request.node.user_properties.append((_RAW_LOG_USER_PROP, path))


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
    paths: list[str] = []
    seen: set[str] = set()
    for key, value in item.user_properties:
        if key != _RAW_LOG_USER_PROP or not value:
            continue
        path = str(value)
        if path in seen or not os.path.isfile(path):
            continue
        seen.add(path)
        paths.append(path)
    return paths


def _copy_to_collect_dir(item: pytest.Item, rep: pytest.TestReport) -> list[str]:
    dest_dir = failure_raw_collect_dir()
    if not dest_dir:
        return []
    os.makedirs(dest_dir, exist_ok=True)
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'master')
    base = _safe_nodeid(item.nodeid)
    copied: list[str] = []
    raw_paths = _collect_raw_paths(item)
    for idx, src in enumerate(raw_paths):
        category = _scratch_category_from_path(src)
        suffix = f'_{idx}' if len(raw_paths) > 1 else ''
        dest = os.path.join(dest_dir, f'{category}_{base}_{worker}{suffix}.raw.log')
        try:
            shutil.copy2(src, dest)
            copied.append(dest)
        except OSError as exc:
            print(f'warning: could not copy raw log {src} -> {dest}: {exc}', flush=True)
    report_path = os.path.join(dest_dir, f'{base}_{worker}.failure.txt')
    try:
        with open(report_path, 'w', encoding='utf-8') as report_file:
            report_file.write(f'nodeid={item.nodeid}\n')
            report_file.write(f'outcome={rep.outcome}\n')
            if rep.longrepr:
                report_file.write(str(rep.longrepr))
            report_file.write('\n')
            if copied:
                report_file.write('\nraw_logs:\n')
                for path in copied:
                    report_file.write(f'  {path}\n')
        copied.append(report_path)
    except OSError:
        pass
    index_path = os.path.join(dest_dir, 'index.txt')
    try:
        with open(index_path, 'a', encoding='utf-8') as index_file:
            index_file.write(
                f'{time.strftime("%Y-%m-%d %H:%M:%S")}\t{worker}\t{item.nodeid}\n',
            )
    except OSError:
        pass
    if copied:
        print(
            f'failed case raw log collected under {dest_dir} '
            f'({base}_{worker}.raw.log)',
            flush=True,
        )
    return copied


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    rep = outcome.get_result()
    if rep.when != 'call' or not rep.failed:
        return
    _copy_to_collect_dir(item, rep)