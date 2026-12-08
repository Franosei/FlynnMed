import asyncio
import json

import pytest
from fastapi import Request
from sqlalchemy.exc import SQLAlchemyError

from backend.api import database_configuration_error
from backend.api import relational_database_error
from backend.config import DatabaseConfigurationError, database_url, psycopg_database_url
from backend.email_service import send_verification_email, validate_email_configuration


def test_database_url_raises_specific_configuration_error(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL is required"):
        database_url()


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg"])
def test_database_url_uses_installed_postgres_driver(monkeypatch, scheme):
    target = "user:demo%40password@example.invalid/flynnmed?sslmode=require"
    monkeypatch.setenv("DATABASE_URL", f"{scheme}://{target}")
    assert database_url() == f"postgresql+psycopg://{target}"


def test_psycopg_database_url_removes_sqlalchemy_driver_name():
    sqlalchemy_url = "postgresql+psycopg://user:password@example.invalid/flynnmed?sslmode=require"

    assert psycopg_database_url(sqlalchemy_url) == (
        "postgresql://user:password@example.invalid/flynnmed?sslmode=require"
    )


def test_psycopg_database_url_preserves_native_postgres_url():
    native_url = "postgresql://user:password@example.invalid/flynnmed"

    assert psycopg_database_url(native_url) == native_url


def test_database_configuration_error_is_a_clear_503_response():
    request = Request({"type": "http", "path": "/api/auth/signup", "headers": []})
    response = asyncio.run(
        database_configuration_error(
            request,
            DatabaseConfigurationError("missing"),
        )
    )
    payload = json.loads(response.body)

    assert response.status_code == 503
    assert payload["detail"] == "Account creation is temporarily unavailable. Please try again later."


@pytest.mark.parametrize(("path", "operation"), [
    ("/api/auth/signup", "Account creation"),
    ("/api/auth/login", "FlynnMed"),
])
def test_relational_database_error_uses_the_requested_operation(path, operation, caplog):
    request = Request({"type": "http", "path": path, "headers": []})
    response = asyncio.run(relational_database_error(request, SQLAlchemyError("sensitive test input")))
    payload = json.loads(response.body)

    assert response.status_code == 503
    assert payload["detail"] == f"{operation} is temporarily unavailable. Please try again later."
    assert "sensitive test input" not in caplog.text


def test_verification_smtp_defaults_to_starttls_port_when_blank(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.invalid")
    monkeypatch.setenv("SMTP_PORT", "")
    monkeypatch.setenv("SMTP_USER", "sender@example.invalid")
    monkeypatch.setenv("SMTP_PASSWORD", "test-only-password")
    validate_email_configuration()

    def timeout(*args, **kwargs):
        assert args[1] == 587
        raise TimeoutError

    monkeypatch.setattr("backend.email_service.smtplib.SMTP", timeout)
    with pytest.raises(ValueError, match="Could not connect to the email server"):
        send_verification_email("receiver@example.invalid", "Test Account", "123456")
