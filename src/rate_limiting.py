"""
Provides helpful rate limiting utility for the API endpoints.
"""

from os import getenv

from flask import request
from flask_limiter import Limiter
from redis import Redis


def get_ip_address() -> str:
    """
    Acts as a key function for the Flask-Limiter module.
    """

    addr = None

    if addr := request.headers.get("X-API-User", ""):
        return addr

    elif addr := request.headers.get("X-Forwarded-For", ""):
        return addr

    try:
        addr = request.access_route[-1]
    except IndexError:
        addr = request.remote_addr

    return addr or "127.0.0.1"


db = Redis(host="redis", port=3911, password=getenv("REDIS_PASSWORD"))


limiter = Limiter(
    key_func=get_ip_address,
    storage_uri="redis://redis:3911",
    storage_options={
        "socket_connect_timeout": 30,
        "password": getenv("REDIS_PASSWORD"),
    },
)
