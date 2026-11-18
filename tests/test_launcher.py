import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import pytest
from yuyi.launcher import reserve_socket, wait_for_health


def test_bound_port_is_reserved_until_server_takes_over():
    with reserve_socket() as bound:
        with pytest.raises(OSError):
            reserve_socket(bound.getsockname()[1])


def test_invalid_port_fails_clearly():
    with pytest.raises(ValueError):
        reserve_socket(65536)


def test_not_started_does_not_open_connection(monkeypatch):
    def unexpected(*args,**kwargs):
        raise AssertionError('服务未启动时不应访问地址')
    monkeypatch.setattr('yuyi.launcher.http.client.HTTPConnection',unexpected)
    assert not wait_for_health(8766,lambda:False,threading.Event(),timeout=.02)


def test_readiness_requires_successful_health_response():
    class Handler(BaseHTTPRequestHandler):
        healthy=False
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'ok':self.healthy}).encode())
        def log_message(self,*args):
            pass
    server=HTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        port=server.server_port
        assert not wait_for_health(port,lambda:True,threading.Event(),timeout=.05)
        Handler.healthy=True
        assert wait_for_health(port,lambda:True,threading.Event(),timeout=1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
