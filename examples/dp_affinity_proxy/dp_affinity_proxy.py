#!/usr/bin/env python3
"""A session-affinity proxy in front of one vLLM server with internal data parallelism (DP). Standard library only.

With internal DP, the vLLM load balancer selects an engine by load only, so the next turn of a conversation can go to
another engine and miss the prefix cache of the engine that served the earlier turns. This proxy keeps all turns of a
conversation on one engine. It sets the HTTP header X-data-parallel-rank, which the vLLM API server reads on the chat
and completion routes (vllm/entrypoints/generate/base/serving.py, _get_data_parallel_rank).

The rule for a request with a session header (--session-header, default X-Correlation-ID: aiperf sends one value for
each conversation):
1. sticky: the session has an engine: that engine.
2. parent: the session is new, and the value of --parent-header (default X-Dynamo-Parent-Session-ID: aiperf sends it
   on subagent requests with AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1) names a session that has an
   engine: that engine.
3. new: the engine with the fewest requests in flight through this proxy. Ties go to the first engine from a start
   index that moves on by 1 for each new session.
A request with no session header gets no rank header (reason none): the vLLM balancer selects its engine. A client
value of X-data-parallel-rank is removed first. Other paths (GET /health, /metrics, /v1/models) pass with no change.

The proxy answers GET /proxy-health itself (200), and POST /proxy-mark?name=<text> writes a mark line into the log
(for example, the start and the end of each benchmark step).

The log (--log, JSON lines, one line for each request at its end, in the order of the ends):
  {"kind": "request", "start": <unix s>, "end": <unix s>, "method", "path", "rid": X-Request-ID, "session",
   "parent", "engine": <int or null>, "reason": sticky|parent|new|none|pass, "inflight": [<count of each engine at
   the choice>], "status": <HTTP status or null>, "bytes_in", "bytes_out", "error": <text or null>}
  {"kind": "mark", "time": <unix s>, "name": <text>}
  {"kind": "idle-reset", "time": <unix s>, "client_port": <int>}: the client reset an open connection between two
   requests. No request is lost, and the proxy ends that connection.
At the start: {"kind": "start", ...} with the settings.

    dp_affinity_proxy.py --port 8001 --upstream-port 8000 --engines 4 --log requests.jsonl

The response of the upstream server goes to the client in pieces as they come (read1), so a stream is not held back.
When the client closes its connection during a stream, the proxy closes the upstream connection: vLLM then aborts the
request, as with a direct client.
"""
import argparse
import http.client
import json
import socket
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length"}
RANK_HEADER = "X-data-parallel-rank"
ROUTED_PATHS = ("/v1/chat/completions", "/v1/completions")


class Router:
    """The engine choice. Thread safe."""

    def __init__(self, engines):
        self.engines = engines
        self.lock = threading.Lock()
        self.home = {}  # session -> engine
        self.inflight = [0] * engines
        self.start_idx = 0
        self.counts = {"sticky": 0, "parent": 0, "new": 0, "none": 0}

    def choose(self, session, parent):
        """Return (engine or None, reason, in-flight counts at the choice); the engine count goes up by 1."""
        with self.lock:
            snap = list(self.inflight)
            if not session:
                self.counts["none"] += 1
                return None, "none", snap
            e = self.home.get(session)
            reason = "sticky"
            if e is None and parent and parent in self.home:
                e, reason = self.home[parent], "parent"
            if e is None:
                reason = "new"
                best = None
                for k in range(self.engines):
                    c = (self.start_idx + k) % self.engines
                    if best is None or self.inflight[c] < self.inflight[best]:
                        best = c
                self.start_idx = (self.start_idx + 1) % self.engines
                e = best
            self.home[session] = e
            self.inflight[e] += 1
            self.counts[reason] += 1
            return e, reason, snap

    def done(self, engine):
        if engine is None:
            return
        with self.lock:
            self.inflight[engine] -= 1


class Log:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)
        self.lock = threading.Lock()

    def write(self, obj):
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        with self.lock:
            self.f.write(line)


def make_handler(cfg, router, log):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "dp-affinity-proxy"

        def log_message(self, *a):
            pass

        def handle_one_request(self):
            # Wait for the next request line of an open (keep-alive) connection. If the client resets the connection
            # here, no request is lost: end the connection with a log line, not a traceback. A reset during a request
            # still goes to the traceback of the server (handle_error).
            try:
                self.rfile.peek(1)
            except ConnectionResetError:
                self.close_connection = True
                log.write({"kind": "idle-reset", "time": time.time(), "client_port": self.client_address[1]})
                return
            super().handle_one_request()

        def small(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def read_body(self):
            n = self.headers.get("Content-Length")
            if n is not None:
                return self.rfile.read(int(n))
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                parts = []
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if size == 0:
                        while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                            pass
                        break
                    parts.append(self.rfile.read(size))
                    self.rfile.readline()
                return b"".join(parts)
            return b""

        def do_GET(self):
            if self.path == "/proxy-health":
                self.small(200, {"status": "ok", "counts": dict(router.counts)})
                return
            self.forward("GET", b"")

        def do_POST(self):
            body = self.read_body()
            u = urllib.parse.urlsplit(self.path)
            if u.path == "/proxy-mark":
                name = urllib.parse.parse_qs(u.query).get("name", [""])[0]
                log.write({"kind": "mark", "time": time.time(), "name": name})
                self.small(200, {"mark": name})
                return
            self.forward("POST", body)

        def forward(self, method, body):
            t0 = time.time()
            path = urllib.parse.urlsplit(self.path).path
            session = self.headers.get(cfg.session_header)
            parent = self.headers.get(cfg.parent_header)
            if method == "POST" and path in ROUTED_PATHS:
                engine, reason, snap = router.choose(session, parent)
            else:
                engine, reason, snap = None, "pass", None
            rec = {"kind": "request", "start": t0, "method": method, "path": path, "rid": self.headers.get("X-Request-ID"),
                   "session": session, "parent": parent, "engine": engine, "reason": reason, "inflight": snap,
                   "status": None, "bytes_in": len(body), "bytes_out": 0, "error": None}
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != RANK_HEADER.lower()}
            if engine is not None:
                headers[RANK_HEADER] = str(engine)
            if body or method == "POST":
                headers["Content-Length"] = str(len(body))
            conn = http.client.HTTPConnection(cfg.upstream_host, cfg.upstream_port, timeout=cfg.upstream_timeout)
            try:
                try:
                    conn.request(method, self.path, body=body if method == "POST" else None, headers=headers)
                    resp = conn.getresponse()
                except (OSError, http.client.HTTPException) as e:
                    rec["error"] = f"upstream: {e.__class__.__name__}: {e}"
                    rec["status"] = 502
                    try:
                        self.small(502, {"error": rec["error"]})
                    except OSError:
                        pass
                    return
                rec["status"] = resp.status
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP and k.lower() not in ("date", "server"):  # send_response wrote these
                        self.send_header(k, v)
                length = resp.getheader("Content-Length")
                chunked = length is None
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                else:
                    self.send_header("Content-Length", length)
                self.end_headers()
                try:
                    while True:
                        data = resp.read1(65536)
                        if not data:
                            break
                        rec["bytes_out"] += len(data)
                        if chunked:
                            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                        else:
                            self.wfile.write(data)
                        self.wfile.flush()
                    if chunked:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError) as e:
                    rec["error"] = f"client closed: {e.__class__.__name__}"
                    self.close_connection = True
                except (OSError, http.client.HTTPException) as e:
                    rec["error"] = f"upstream stream: {e.__class__.__name__}: {e}"
                    self.close_connection = True
            finally:
                conn.close()  # also after a client close: vLLM aborts the request when its connection ends
                router.done(engine)
                rec["end"] = time.time()
                log.write(rec)

    return H


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, required=True, help="the port of the proxy (the client --url)")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, required=True, help="the port of the vLLM server")
    ap.add_argument("--upstream-timeout", type=float, default=7200.0,
                    help="seconds of no data from the upstream server before the proxy gives up (default 7200)")
    ap.add_argument("--engines", type=int, required=True, help="the DP size of the server")
    ap.add_argument("--session-header", default="X-Correlation-ID")
    ap.add_argument("--parent-header", default="X-Dynamo-Parent-Session-ID")
    ap.add_argument("--log", required=True, help="the request log (JSON lines, appended)")
    a = ap.parse_args(argv)
    if a.engines < 1:
        ap.error("--engines must be 1 or more")
    router = Router(a.engines)
    log = Log(a.log)
    srv = Server((a.bind, a.port), make_handler(a, router, log))
    log.write({"kind": "start", "time": time.time(), "port": a.port, "upstream": f"{a.upstream_host}:{a.upstream_port}",
               "engines": a.engines, "session_header": a.session_header, "parent_header": a.parent_header,
               "host": socket.gethostname()})
    print(f"dp-affinity-proxy on {a.bind}:{a.port} -> {a.upstream_host}:{a.upstream_port}, {a.engines} engines, "
          f"session {a.session_header}, parent {a.parent_header}, log {a.log}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
