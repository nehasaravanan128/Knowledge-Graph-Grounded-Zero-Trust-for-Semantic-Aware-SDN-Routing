"""Tiny multi-client servers for the demo hosts (run inside a Mininet host).

    python3 services.py tcp 3306 "mysql ok"     # threaded TCP banner server
    python3 services.py dns                     # UDP/53 echo resolver
"""
import socket
import socketserver
import sys


class Banner(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            self.request.settimeout(3)
            self.request.sendall((self.server.banner + "\r\n").encode())
            self.request.recv(1024)          # read the client's line, then close
        except OSError:
            pass


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 256


if __name__ == "__main__":
    if sys.argv[1] == "dns":
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("0.0.0.0", 53))
        while True:
            data, addr = s.recvfrom(512)
            s.sendto(data, addr)
    else:
        srv = Server(("0.0.0.0", int(sys.argv[2])), Banner)
        srv.banner = sys.argv[3] if len(sys.argv) > 3 else "ok"
        srv.serve_forever()
