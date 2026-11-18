"""本地入口；服务健康检查成功后才打开浏览器。"""
import argparse
import sys
import threading
import traceback
import webbrowser
from pathlib import Path
import uvicorn
from yuyi.launcher import disable_console_selection_pause, reserve_socket, wait_for_health, Tee

ROOT = Path(__file__).resolve().parent


def main():
    disable_console_selection_pause()
    parser = argparse.ArgumentParser(description="启动余忆本地原型")
    parser.add_argument("--port", type=int)
    parser.add_argument("--open", action="store_true", help="服务就绪后打开默认浏览器")
    args = parser.parse_args()
    logs = ROOT / "data" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / "startup.log"
    output, errors = sys.stdout, sys.stderr
    stopped = threading.Event()
    bound = None
    with log_path.open("a",encoding="utf-8",buffering=1) as logfile:
        sys.stdout,sys.stderr = Tee(output,logfile),Tee(errors,logfile)
        try:
            print(f"正在准备余忆。启动日志：{log_path}",flush=True)
            bound = reserve_socket(args.port)
            port = bound.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            config = uvicorn.Config("yuyi.app:app",host="127.0.0.1",port=port,access_log=False)
            server = uvicorn.Server(config)

            def open_when_ready():
                if wait_for_health(port,lambda:server.started,stopped,timeout=30):
                    print(f"余忆已就绪：{url}",flush=True)
                    if args.open:
                        try:
                            if not webbrowser.open(url):
                                print("未能自动打开浏览器，请手动打开上方地址。",flush=True)
                        except Exception:
                            print("未能自动打开浏览器，请手动打开上方地址。",flush=True)
                elif not stopped.is_set():
                    print(f"启动超过30秒，尚未通过健康检查。请查看 {log_path}，不要把地址提示当作启动成功。",flush=True)

            threading.Thread(target=open_when_ready,daemon=True).start()
            server.run(sockets=[bound])
            if not server.started:
                raise RuntimeError("服务未能启动，请查看上方错误和启动日志。")
        except KeyboardInterrupt:
            pass
        except Exception:
            traceback.print_exc()
            return 1
        finally:
            stopped.set()
            if bound is not None:
                bound.close()
            sys.stdout,sys.stderr = output,errors
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

