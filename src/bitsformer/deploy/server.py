"""The HTTP server.

POST /predict {"inputs": ..., "parameters": {...}} works for every text task. For writing and chat models
it also speaks the OpenAI style: GET /v1/models, POST /v1/completions, POST /v1/chat/completions
(with "stream": true). Token counts in "usage" are bytes.

GET /health (the process is up), GET /ready (it accepts work), GET /metrics (Prometheus text).

What protects it: an API key (required to listen beyond this machine), limits on body, input and output
size, a bounded queue, a time limit on writing, and a clean stop on SIGTERM. What it does not do: TLS,
rate limits per user, or running requests side by side (one model call at a time). Put a reverse proxy in
front of it and run several copies for more traffic; see docs/DEPLOY.md.
"""
from __future__ import annotations

import hmac
import json
import logging
import math
import os
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from ..core.tokenization import ByteTokenizer
from ..inference.chat_format import encode_chat
from ..inference.decoding import stream
from ..inference.easy import load, pipeline

TEXT_TASKS = ("text-generation", "chat", "text-classification", "token-classification",
              "question-answering", "fill-mask", "translation", "summarization", "multiple-choice")
OPENAI_TASKS = ("text-generation", "chat")
MAX_BODY = 1_000_000
MAX_NEW_BYTES = 2048
LOOPBACK = ("127.0.0.1", "localhost", "::1")

# the only settings a /predict caller may change, per task
PARAMETERS = {
    "text-generation": ("max_new_bytes", "temperature", "top_k", "top_p"),
    "chat": ("max_new_bytes", "temperature", "top_k", "top_p"),
    "translation": ("max_new_bytes", "temperature", "top_k", "top_p"),
    "summarization": ("max_new_bytes", "temperature", "top_k", "top_p"),
    "text-classification": ("text_pair",),
    "question-answering": ("max_answer_bytes",),
    "fill-mask": ("mask",),
}

log = logging.getLogger("bitsformer.server")


class RequestError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.responses, self.seconds, self.new_bytes, self.running = {}, 0.0, 0, 0

    def add(self, code: int, seconds: float) -> None:
        with self.lock:
            self.responses[code] = self.responses.get(code, 0) + 1
            self.seconds += seconds

    def count(self, name: str, amount: int) -> None:
        with self.lock:
            setattr(self, name, getattr(self, name) + amount)

    def text(self) -> str:
        with self.lock:
            lines = ["# TYPE bitsformer_responses_total counter"]
            lines += [f'bitsformer_responses_total{{code="{c}"}} {n}' for c, n in sorted(self.responses.items())]
            lines += ["# TYPE bitsformer_request_seconds_total counter",
                      f"bitsformer_request_seconds_total {self.seconds:.3f}",
                      "# TYPE bitsformer_generated_bytes_total counter",
                      f"bitsformer_generated_bytes_total {self.new_bytes}",
                      "# TYPE bitsformer_requests_in_progress gauge",
                      f"bitsformer_requests_in_progress {self.running}"]
        return "\n".join(lines) + "\n"


class BitsformerServer(ThreadingHTTPServer):
    daemon_threads = False                  # server_close() waits for requests that are still running

    def __init__(self, address, handler, max_connections: int):
        self.connections = threading.BoundedSemaphore(max_connections)
        self.draining = threading.Event()
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            return self.shutdown_request(request)       # too many open connections: hang up
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def handle_error(self, request, client_address):
        log.warning("connection from %s failed", client_address[0], exc_info=True)


def _number(source, name, default, low, high, kind=float):
    value = source.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return kind(value)


def _sampling(source) -> dict:
    found = {"temperature": _number(source, "temperature", None, 0, 100),
             "top_p": _number(source, "top_p", None, 0, 1),
             "top_k": _number(source, "top_k", None, 0, 100_000, int)}
    return {k: v for k, v in found.items() if v is not None}


def _openai_request(request, chat: bool):
    """-> (prompt ids, settings for ``stream``). Raises ValueError for anything not supported."""
    if not isinstance(request, dict):
        raise ValueError("the body must be a JSON object")
    if request.get("n") not in (None, 1):
        raise ValueError("only n=1 is supported")
    for name in ("tools", "functions", "response_format", "logprobs", "suffix", "echo"):
        if request.get(name):
            raise ValueError(f"{name!r} is not supported")
    if chat:
        messages = request.get("messages")
        if not isinstance(messages, list) or not all(
                isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages):
            raise ValueError('messages must be a list of {"role": ..., "content": "text"}')
        ids = encode_chat(messages, add_generation_prompt=True)[0]
    else:
        prompt = request.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1:
            prompt = prompt[0]
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be one non-empty text")
        ids = ByteTokenizer().encode(prompt)

    stop = request.get("stop") or []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or len(stop) > 8 or not all(isinstance(s, str) and s for s in stop):
        raise ValueError("stop must be a text or a list of up to 8 texts")
    limit = "max_completion_tokens" if request.get("max_completion_tokens") is not None else "max_tokens"
    sampling = _sampling(request)
    settings = {"max_new_bytes": min(_number(request, limit, 64, 1, 10 ** 9, int), MAX_NEW_BYTES),
                "temperature": sampling.get("temperature", 1.0), "top_p": sampling.get("top_p", 1.0),
                "stop": stop}
    seed = _number(request, "seed", None, 0, 2 ** 63 - 1, int)
    if seed is not None:
        settings["seed"] = seed
    return ids, settings


def _text_size(value, depth: int = 0) -> int:
    if depth > 5:
        raise ValueError("inputs are nested too deeply")
    if isinstance(value, str):
        return len(value.encode())
    if isinstance(value, dict):
        return sum(_text_size(v, depth + 1) for v in value.values())
    if isinstance(value, list):
        return sum(_text_size(v, depth + 1) for v in value)
    return 1


def make_server(task: str, model, host: str = "127.0.0.1", port: int = 8000, api_key: str | None = None,
                model_name: str | None = None, device: str = "cpu", max_input_bytes: int = 8192,
                max_queue: int = 8, max_seconds: float = 120.0, max_connections: int = 64,
                allow_unauthenticated: bool = False) -> BitsformerServer:
    """``model`` is a saved folder or a model. ``max_queue`` counts the running request too."""
    if task not in TEXT_TASKS:
        raise ValueError(f"the server handles text tasks: {TEXT_TASKS}")
    api_key = api_key or os.environ.get("BITSFORMER_API_KEY") or None
    if not api_key and host not in LOOPBACK and not allow_unauthenticated:
        raise ValueError(f"refusing to listen on {host} without an API key: set BITSFORMER_API_KEY "
                         "(or pass allow_unauthenticated=True if something else protects the server)")
    if model_name is None:
        model_name = os.path.basename(os.path.normpath(model)) if isinstance(model, str) else "bitsformer"
    loaded = load(model, device=device) if isinstance(model, str) else model
    loaded.eval()
    run = pipeline(task, loaded)
    lock = threading.Lock()
    slots = threading.BoundedSemaphore(max_queue)
    metrics = Metrics()

    class Handler(BaseHTTPRequestHandler):
        timeout = 30
        server_version, sys_version = "bitsformer", ""

        # replies --------------------------------------------------------
        def _bytes(self, code, body: bytes, content_type: str, extra=()):
            self.status = code
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in extra:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _send(self, code, payload, extra=()):
            self._bytes(code, json.dumps(payload, ensure_ascii=False).encode("utf-8", "replace"),
                        "application/json; charset=utf-8", extra)

        def _error(self, code, message, extra=()):
            if self.path.startswith("/v1/"):
                kind = "invalid_request_error" if code < 500 else "server_error"
                return self._send(code, {"error": {"message": message, "type": kind}}, extra)
            self._send(code, {"error": message}, extra)

        def _allowed(self):
            if not api_key:
                return True
            sent = self.headers.get("Authorization", "").encode("utf-8", "replace")
            return hmac.compare_digest(sent, f"Bearer {api_key}".encode())

        def _logged(self, work):
            began, self.status = time.time(), 0
            try:
                work()
            except RequestError as error:
                self._error(error.code, str(error))
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.status = self.status or 499            # the reader went away
            except Exception:                               # never show internals to the caller
                log.exception("request failed")
                if not self.status:
                    self._error(500, "internal error")
            finally:
                metrics.add(self.status, time.time() - began)
                path = self.path.split("?")[0][:100]
                log.info("%s %r %s %.3fs", self.command, path, self.status, time.time() - began)

        # GET ------------------------------------------------------------
        def do_GET(self):
            self._logged(self._get)

        def _get(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok", "task": task})
            if self.path == "/ready":
                stopping = self.server.draining.is_set()
                return self._send(503 if stopping else 200, {"ready": not stopping})
            if self.path in ("/metrics", "/v1/models"):
                if not self._allowed():
                    raise RequestError(401, "wrong or missing API key")
                if self.path == "/metrics":
                    return self._bytes(200, metrics.text().encode(), "text/plain; version=0.0.4")
                if task in OPENAI_TASKS:
                    return self._send(200, {"object": "list", "data": [
                        {"id": model_name, "object": "model", "owned_by": "local"}]})
            raise RequestError(404, "not found")

        # POST -----------------------------------------------------------
        def do_POST(self):
            self._logged(self._post)

        def _body(self):
            if self.headers.get_content_type() != "application/json":
                # a JSON content type makes browsers ask first, so web pages cannot post here silently
                raise RequestError(415, "send Content-Type: application/json")
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise RequestError(400, "bad Content-Length") from None
            if not 0 < length <= MAX_BODY:
                raise RequestError(413, "missing or too large body")
            try:
                return json.loads(self.rfile.read(length))
            except (ValueError, RecursionError):
                raise RequestError(400, "the body is not valid JSON") from None

        def _post(self):
            openai = self.path in ("/v1/completions", "/v1/chat/completions") and task in OPENAI_TASKS
            if not openai and self.path != "/predict":
                raise RequestError(404, "use POST /predict")
            if not self._allowed():
                raise RequestError(401, "wrong or missing API key")
            request = self._body()
            if self.server.draining.is_set() or not slots.acquire(blocking=False):
                return self._error(503, "busy, try again", [("Retry-After", "2")])
            metrics.count("running", 1)
            try:
                if openai:
                    self._openai(request, self.path == "/v1/chat/completions")
                else:
                    self._predict(request)
            finally:
                metrics.count("running", -1)
                slots.release()

        def _predict(self, request):
            try:
                inputs, params = request["inputs"], dict(request.get("parameters") or {})
                unknown = set(params) - {*PARAMETERS.get(task, ())}
                if unknown:
                    raise ValueError(f"unsupported parameters for {task}: {sorted(unknown)}")
                if _text_size(inputs) + _text_size(params) > max_input_bytes:
                    raise RequestError(413, f"inputs are longer than {max_input_bytes} bytes")
                params.update(_sampling(params))
                if "max_new_bytes" in params:
                    params["max_new_bytes"] = _number(params, "max_new_bytes", 64, 1, 10 ** 9, int)
                    params["max_new_bytes"] = min(params["max_new_bytes"], MAX_NEW_BYTES)
                if "max_answer_bytes" in params:
                    params["max_answer_bytes"] = _number(params, "max_answer_bytes", 100, 1, MAX_NEW_BYTES, int)
                with lock:
                    if task in ("question-answering", "multiple-choice"):
                        result = run(**inputs, **params)
                    else:
                        result = run(inputs, **params)
            except (KeyError, ValueError, TypeError, AttributeError) as error:
                raise RequestError(400, f"{type(error).__name__}: {error}") from None
            self._send(200, {"output": result})

        def _openai(self, request, chat):
            try:
                ids, settings = _openai_request(request, chat)
            except (KeyError, ValueError, TypeError) as error:
                raise RequestError(400, str(error)) from None
            if len(ids) > max_input_bytes:
                raise RequestError(413, f"the prompt is longer than {max_input_bytes} bytes")
            seed = settings.pop("seed", None)
            if seed is not None:
                settings["generator"] = torch.Generator(device=loaded.device).manual_seed(seed)
            info = {}
            head = {"id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
                    "created": int(time.time()), "model": model_name}
            kind = "chat.completion" if chat else "text_completion"

            def choice(text, reason, piece):
                if not chat:
                    body = {"text": text}
                elif piece:
                    body = {"delta": {"content": text} if text else {}}
                else:
                    body = {"message": {"role": "assistant", "content": text}}
                return [{"index": 0, **body, "finish_reason": reason}]

            def pieces():
                """Text as it is written, stopping at the time limit."""
                deadline = time.time() + max_seconds
                with lock:
                    try:
                        for piece in stream(loaded, ids, info=info, **settings):
                            yield piece
                            if time.time() > deadline:
                                break
                    finally:
                        metrics.count("new_bytes", info.get("new_bytes", 0))

            if not request.get("stream"):
                text = "".join(pieces())
                used = {"prompt_tokens": len(ids), "completion_tokens": info["new_bytes"],
                        "total_tokens": len(ids) + info["new_bytes"]}
                return self._send(200, {**head, "object": kind, "usage": used,
                                        "choices": choice(text, info["finish_reason"], False)})

            def event(text, reason=None):
                payload = {**head, "object": "chat.completion.chunk" if chat else kind,
                           "choices": choice(text, reason, True)}
                self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8", "replace"))
                self.wfile.flush()

            self.status = 200
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()                      # HTTP/1.0: closing the connection ends the stream
            writing = pieces()
            try:
                for piece in writing:
                    event(piece)
                event("", info["finish_reason"])
                self.wfile.write(b"data: [DONE]\n\n")
            finally:
                writing.close()                     # free the model at once if the reader left

        def log_message(self, *args):
            pass

    return BitsformerServer((host, port), Handler, max_connections)


def serve(task: str, model, host: str = "127.0.0.1", port: int = 8000, api_key: str | None = None,
          **options) -> None:
    """Run until SIGTERM or Ctrl-C, then finish the running requests and stop."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    server = make_server(task, model, host, port, api_key, **options)

    def stop(signum, frame):
        if not server.draining.is_set():
            server.draining.set()
            log.info("stopping")
            threading.Thread(target=server.shutdown).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("serving %s on http://%s:%s", task, host, server.server_address[1])
    try:
        server.serve_forever()
    finally:
        server.server_close()
