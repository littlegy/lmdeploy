"""Shared fixtures for interface REST protocol suites."""

from __future__ import annotations

import os
import time

import pytest
from utils.pytest_failure_raw_logs import (
    AUTOTEST_FAILURE_RAW_LOG_DIR_ENV,
    RAW_LOG_CATEGORY_PROTOCOL_HTTP,
    bind_restful_raw_log,
    failure_raw_bundle_path,
    register_raw_log,
    reset_restful_raw_log,
    session_failure_bundle_id,
)
from utils.tool_reasoning_definitions import setup_log_file


@pytest.fixture(scope='session', autouse=True)
def _failure_raw_collect_dir(config):
    """Ensure failed-case raw logs have a single collect directory per run."""
    if os.environ.get(AUTOTEST_FAILURE_RAW_LOG_DIR_ENV, '').strip():
        yield os.environ[AUTOTEST_FAILURE_RAW_LOG_DIR_ENV]
        return
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    dest = failure_raw_bundle_path(
        config['log_path'],
        session_failure_bundle_id(timestamp),
    )
    os.makedirs(dest, exist_ok=True)
    os.environ[AUTOTEST_FAILURE_RAW_LOG_DIR_ENV] = dest
    yield dest


@pytest.fixture(autouse=True)
def _restful_per_test_raw_log(request, config):
    """Per-test scratch file for raw HTTP wire logs (copied on failure only)."""
    scratch = setup_log_file(
        config,
        request.node.nodeid,
        RAW_LOG_CATEGORY_PROTOCOL_HTTP,
    )
    token = bind_restful_raw_log(scratch)
    register_raw_log(request, scratch)
    try:
        yield scratch
    finally:
        reset_restful_raw_log(token)