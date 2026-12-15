# DP session-affinity proxy

`dp_affinity_proxy.py` is a small HTTP proxy in front of one vLLM server with internal data parallelism (DP). It keeps
all turns of a conversation on one DP engine, so that the prefix cache of that engine serves the next turns. It needs
Python 3 and the standard library only.

For a switch in the server with the same purpose, see the branch `dp-session-affinity` of this fork
(`VLLM_TPU_DP_SESSION_AFFINITY`).

## How the proxy selects the engine

The proxy routes only `POST /v1/chat/completions` and `POST /v1/completions`. Other paths pass with no change.

1. A request with a session header, and the session has an engine: that engine.
2. A new session, and its parent header names a session that has an engine: the engine of the parent.
3. A new session: the engine with the fewest requests in flight through the proxy.

The proxy sets the engine in the header `X-data-parallel-rank`. It removes a value of this header from the client
first. A request with no session header gets no rank header, and vLLM selects its engine.

## Run

1. Start the server with internal DP, for example on port 8000:

   ```
   vllm serve <model> --tensor-parallel-size 2 --data-parallel-size 4 --port 8000
   ```

2. Start the proxy on another port. Set `--engines` to the DP size of the server:

   ```
   python3 dp_affinity_proxy.py --port 8001 --upstream-port 8000 --engines 4 --log proxy-requests.jsonl
   ```

3. Send the requests of the client to port 8001.

Set the session headers for the client:

- AgentX (aiperf): the defaults, `--session-header X-Correlation-ID` and `--parent-header X-Dynamo-Parent-Session-ID`.
  aiperf sends the parent header on subagent requests with `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1`.
- MLPerf Endpoints client: `--session-header X-Session-ID`. This client sends no parent header.

## Checks

- `GET /proxy-health` gives the count of each reason (`sticky`, `parent`, `new`, `none`).
- The log (`--log`) has one JSON line for each request, with its session, engine, reason and status.
- `POST /proxy-mark?name=<text>` writes a mark line into the log, for example at the start and the end of a benchmark
  step.

## Notes

- One proxy process keeps the map from session to engine in memory, in front of all API server processes of the
  server. A restart of the proxy clears the map.
- The proxy listens on `127.0.0.1` by default (`--bind`).
- `python3 dp_affinity_proxy.py --help` gives all options.
