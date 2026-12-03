"""极简 HTTP CONNECT 代理（本地跑，配合 ssh -R 反向隧道给 memt 的 pip 用）。
用法: D:\\MiniConda\\python.exe mini_proxy.py  （监听 127.0.0.1:3128）
"""
import select
import socket
import threading


def handle(client):
    try:
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = client.recv(4096)
            if not chunk:
                return
            req += chunk
        line = req.split(b"\r\n")[0].decode("latin1")
        print(f"REQ: {line[:120]!r}", flush=True)
        if not line.startswith("CONNECT"):
            client.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            return
        host, port = line.split()[1].rsplit(":", 1)
        up = socket.create_connection((host, int(port)), timeout=20)
        client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        socks = [client, up]
        while True:
            r, _, _ = select.select(socks, [], [], 120)
            if not r:
                break
            for s in r:
                data = s.recv(65536)
                if not data:
                    return
                (up if s is client else client).sendall(data)
    except Exception:
        pass
    finally:
        try:
            client.close()
        except Exception:
            pass


srv = socket.socket()
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 3128))
srv.listen(32)
print("PROXY_ON_3128", flush=True)
while True:
    c, _ = srv.accept()
    threading.Thread(target=handle, args=(c,), daemon=True).start()
