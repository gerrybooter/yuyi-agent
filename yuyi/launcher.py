"""Windows 启动辅助；不修改全局终端设置或防火墙。"""
import http.client
import json
import os
import socket
import time


def disable_console_selection_pause():
    # 传统 Windows 控制台的快速编辑选择可能暂停输出，只修改本窗口。
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel.GetStdHandle.restype = wintypes.HANDLE
        kernel.GetConsoleMode.argtypes = [wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.SetConsoleMode.argtypes = [wintypes.HANDLE,wintypes.DWORD]
        handle = kernel.GetStdHandle(wintypes.DWORD(-10))
        mode = wintypes.DWORD()
        if kernel.GetConsoleMode(handle,ctypes.byref(mode)):
            kernel.SetConsoleMode(handle,(mode.value | 0x0080) & ~0x0040)
    except (OSError,AttributeError):
        pass


def reserve_socket(port=None):
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("端口必须在1至65535之间。")
    for candidate in ([port] if port is not None else range(8765,8786)):
        sock = socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        try:
            if os.name == "nt":
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            sock.bind(("127.0.0.1",candidate))
            sock.set_inheritable(True)
            return sock
        except OSError:
            sock.close()
            if port is not None:
                raise OSError(f"端口 {port} 无法使用。请关闭本应用旧窗口或选择其他端口；无需关闭其他软件。") from None
    raise OSError("8765至8785均不可用，请用 --port 指定其他端口。")


def wait_for_health(port,started,stopped,timeout=30):
    deadline = time.monotonic()+timeout
    while not stopped.is_set() and time.monotonic()<deadline:
        if started():
            connection = http.client.HTTPConnection("127.0.0.1",port,timeout=.5)
            try:
                connection.request("GET","/api/health")
                response = connection.getresponse()
                body = json.loads(response.read())
                if response.status == 200 and body.get("ok") is True:
                    return True
            except (OSError,ValueError,http.client.HTTPException):
                pass
            finally:
                connection.close()
        stopped.wait(.1)
    return False


class Tee:
    def __init__(self,console,logfile):
        self.console,self.logfile = console,logfile

    def write(self,text):
        self.logfile.write(text)
        self.logfile.flush()
        return self.console.write(text)

    def flush(self):
        self.logfile.flush()
        self.console.flush()

    def __getattr__(self,name):
        return getattr(self.console,name)
