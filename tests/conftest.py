"""Keeps every test offline: no API key is visible and connecting to another machine fails."""

import socket

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # A real key may be set in the Windows user environment.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    connect = socket.socket.connect

    def refuse(*args, **kwargs):
        raise AssertionError("Tests must not open network connections.")

    def connect_locally(self, address):
        # On Windows, asyncio connects to itself over loopback when FastAPI's TestClient starts.
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return connect(self, address)
        return refuse()

    monkeypatch.setattr(socket.socket, "connect", connect_locally)
    monkeypatch.setattr(socket, "create_connection", refuse)
