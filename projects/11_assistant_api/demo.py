"""Demo: start the API on a local port, call it over real HTTP and print the SSE stream.

Run:  python projects/11_assistant_api/demo.py
"""

from __future__ import annotations

import json
import socket
import threading
import time

import httpx
import uvicorn
from assistant_api.app import create_app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(api_key=""), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)

    base = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base, timeout=10) as http:
            print("GET /health ->", http.get("/health").json())

            body = http.post("/v1/chat", json={"message": "How much does the Plus plan cost?"})
            reply = body.json()
            print("\nPOST /v1/chat")
            print("  answer   :", reply["answer"])
            print("  citations:", [c["title"] for c in reply["citations"]])

            print("\nPOST /v1/chat/stream (same session)")
            payload = {"message": "How often do notes sync?", "session_id": reply["session_id"]}
            with http.stream("POST", "/v1/chat/stream", json=payload) as stream:
                event = None
                for line in stream.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        data = json.loads(line[6:])
                        if event == "token":
                            print(data["text"], end="", flush=True)
                        elif event == "meta":
                            print("  sources:", [s["title"] for s in data["sources"]])
                            print("  tokens : ", end="")
                        elif event == "done":
                            print(f"\n  done   : grounded={data['grounded']}")

            turns = http.get(f"/v1/sessions/{reply['session_id']}").json()["turns"]
            print(f"\nGET /v1/sessions/... -> {len(turns)} turns")
            print("GET /v1/usage ->", http.get("/v1/usage").json())
    finally:
        server.should_exit = True
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
