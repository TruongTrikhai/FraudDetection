"""Shared fixtures for integration checks against local Redis."""

import os

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.day14 import temporary_store
from app.feature_store import connect


@pytest.fixture
def store():
    with connect() as client:
        try:
            client.ping()
        except (RedisConnectionError, RedisTimeoutError):
            if os.getenv("FRAUD_REDIS_REQUIRED") == "1":
                raise
            pytest.skip("Start Redis with docker compose up -d --wait redis")
        with temporary_store(client) as isolated:
            yield isolated
