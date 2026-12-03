"""
resnet_explorer_server.py — the network of the explorer of doc/final_mcts.html (section 3),
live: while it runs, the explorer's board can be edited, and every stage is computed by
the real network for the board drawn.

    ~/env/bin/python doc/resnet_explorer_server.py [--ft models/resnet_ft.pt] [--port 8765]

It listens on 127.0.0.1 only. GET /ping answers {"ok": true, "model": …}; POST /eval with
{"board": [8 rows, rank 8 first: B W # .], "to_move": "black" | "white"} answers the same
data as one position of build_resnet_explorer.py.
"""
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_resnet_explorer as BX                                         # noqa: E402

NET, MODEL = None, None


def board_position(rows, to_move):
    """A Yolah position from 8 rows (rank 8 first); the scores split the holes, the side to move
    from the ply's parity."""
    if len(rows) != 8 or any(len(r) != 8 or set(r) - set("BW#.") for r in rows):
        raise ValueError("8 rows of 8 characters among B W # .")
    y = BX.NA.Yolah()
    y.black = y.white = y.empty = 0
    for r, row in enumerate(rows):
        for f, ch in enumerate(row):
            bit = 1 << ((7 - r) * 8 + f)
            if ch == "B":
                y.black |= bit
            elif ch == "W":
                y.white |= bit
            elif ch == "#":
                y.empty |= bit
    holes = bin(y.empty).count("1")
    y.ply = holes + (1 if (to_move == "white") != (holes % 2 == 1) else 0)
    y.black_score, y.white_score = (y.ply + 1) // 2, y.ply // 2
    return y


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204, {})

    def do_GET(self):
        if self.path == "/ping":
            return self._send(200, {"ok": True, "model": MODEL})
        self._send(404, {"error": "unknown path"})

    def do_POST(self):
        if self.path != "/eval":
            return self._send(404, {"error": "unknown path"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            y = board_position(req["board"], req.get("to_move", "black"))
            side = "Black" if y.current_player() == 0 else "White"
            self._send(200, BX.position_data(NET, y, f"your board, {side} to move", "edited in the explorer"))
        except Exception as e:                                              # a bad board: say why
            self._send(400, {"error": str(e)})

    def log_message(self, fmt, *args):
        pass


def main():
    global NET, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", default=os.path.join(BX.ROOT, "models", "resnet_ft.pt"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    NET, MODEL = BX.load(args.ft)
    print(f"{MODEL['file']}: {MODEL['params'] / 1e6:.1f} M parameters; http://127.0.0.1:{args.port} (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
