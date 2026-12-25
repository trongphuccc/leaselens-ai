"""Keeps every test offline: no API key is visible and opening a network connection fails."""

import socket

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # A real key may be set in the Windows user environment.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def refuse(*args, **kwargs):
        raise AssertionError("Tests must not open network connections.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
