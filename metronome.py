"""
metronome.py - a proxy for llama-server that hides the rhythm of a streamed reply.

Every packet is the same size and leaves on a fixed tick, whether or not a token is ready.

  python metronome.py                 steady packets (the fix)
  python metronome.py --mode pad      equal packet sizes only (what it is compared with)

Needs: python -m pip install cryptography
Research prototype: streaming chat only, throwaway certificate, no login. Do not expose it to the internet.
"""
import argparse, datetime, http.client, json, os, queue, socket, ssl, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SIZE = 1024
ROUND = 64          # steady mode: replies end on a multiple of this many packets
LEAD = 0.003        # steady mode: choose the packet this long before it is due


def frame(data=b""):
    """Pad to a multiple of SIZE with an SSE comment, which clients ignore."""
    room = -(len(data) + 3) % SIZE
    return data + b":" + b"x" * room + b"\n\n"


def make_cert():
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization as s
    from cryptography.hazmat.primitives.asymmetric import ec
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "leaktest")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30)).sign(key, hashes.SHA256()))
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".pem")
    f.write(key.private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption()) + cert.public_bytes(s.Encoding.PEM))
    f.close()
    return f.name


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass                                              # failed handshakes and dropped clients are normal


class H(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True
    cfg = tls = None

    def setup(self):                                      # in this client's own thread, so a silent one blocks nobody
        self.request.settimeout(10)
        self.request = self.tls.wrap_socket(self.request, server_side=True)
        super().setup()

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.request.settimeout(60)
        gone = threading.Event()
        try:
            if self.cfg.mode == "steady":
                self.steady(body, gone)
            else:
                for f in self.upstream(body, gone):
                    self.wfile.write(f)
        except OSError:
            pass                                          # the client left
        finally:
            gone.set()                                    # upstream() then hangs up, and llama-server stops generating
        self.close_connection = True

    def upstream(self, body, gone):
        c = http.client.HTTPConnection("127.0.0.1", self.cfg.server_port, timeout=300)
        try:
            c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                yield frame(b"data: " + json.dumps({"error": r.status}).encode() + b"\n\n")
                return
            while line := r.readline():
                if gone.is_set():
                    return
                if line.startswith(b"data:"):
                    yield frame(line.rstrip() + b"\n\n")
        except OSError as e:
            print("llama-server is not answering:", e, flush=True)
            yield frame(b'data: {"error": "no server"}\n\n')
        finally:
            c.close()

    def steady(self, body, gone):
        """One same-sized packet on every tick. What goes in it is decided before the deadline, so real and dummy cost the same."""
        q, END, tick, dummy = queue.Queue(), object(), self.cfg.tick / 1000, frame()
        def read():
            try:
                for f in self.upstream(body, gone):
                    for i in range(0, len(f), SIZE):      # a long event takes several ticks, never one bigger packet
                        q.put(f[i:i + SIZE])
            finally:
                q.put(END)
        threading.Thread(target=read, daemon=True).start()
        due, sent, over = time.perf_counter() + tick, 0, False
        while not (over and sent % ROUND == 0):           # total length only shows in steps of ROUND packets
            time.sleep(max(0, due - LEAD - time.perf_counter()))
            f = dummy
            if not over:
                try:
                    f = q.get_nowait()
                except queue.Empty:
                    pass
                if f is END:
                    over, f = True, dummy
                    if sent % ROUND == 0:
                        break
            while time.perf_counter() < due:
                pass
            self.wfile.write(f)
            sent += 1; due += tick


if __name__ == "__main__":
    sys.setswitchinterval(0.0002)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["steady", "pad"], default="steady")
    ap.add_argument("--tick", type=float, default=20, help="ms between packets; set it a little above your usual ms per token")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other devices on your network")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--server-port", type=int, default=8080, help="where llama-server listens")
    H.cfg = a = ap.parse_args()
    pem = make_cert()
    H.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); H.tls.load_cert_chain(pem); os.unlink(pem)
    srv = Server((a.host, a.port), H)
    print(f"{a.mode}: https://{a.host}:{a.port}/v1/chat/completions -> llama-server on port {a.server_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
