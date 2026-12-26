#!/usr/bin/env python3
"""Label listening pairs in the browser; every click is saved to pairs.csv.

Works on any folder written by listen_pairs.py or listen_artist_pairs.py. It
serves its own page on this machine only, with players, y / p / n buttons and a
notes box per pair, and rewrites pairs.csv after each change. Stop with Ctrl-C
and start again whenever you like: existing labels are loaded back.

Alignment scores are not shown, so that they cannot influence the verdict.
Standard library only.

Example:
    python3 scripts/label_pairs.py data/results/listen-strict-pairs
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import unquote, urlparse

LABEL_COLUMNS = ("same_content", "same_style")
VERDICTS = ("y", "p", "n", "")

PAGE = """<!doctype html><meta charset="utf-8"><title>Label pairs</title>
<style>
body{font:15px system-ui;max-width:820px;margin:0 auto;padding:0 16px 4em}
header{position:sticky;top:0;background:#fff;padding:.8em 0;border-bottom:1px solid #ccc}
section{border-bottom:1px solid #ddd;padding:1em 0}
h2{font-size:1.05em;margin:0 0 .4em} audio{width:100%;max-width:560px;height:36px}
.row{display:flex;gap:.7em;align-items:center;margin:.35em 0}.row b{width:5.5em}
button{font-size:1em;padding:.4em 1.1em;border:1px solid #999;border-radius:6px;
background:#fff;cursor:pointer} button.on{background:#1a56c4;color:#fff;border-color:#1a56c4}
input{font:inherit;padding:.35em;width:100%;max-width:540px}
#state.bad{color:#b00020;font-weight:600}
</style>
<header><b id="count"></b> &middot; <span id="state">saved</span><br>
<small>y = yes &middot; p = partly &middot; n = no. Click a chosen button again to
clear it.</small></header>
<main>__SECTIONS__</main>
<script>
const state = document.getElementById('state');
let pending = Promise.resolve();
function count() {
  const all = document.querySelectorAll('section');
  const done = [...all].filter(s => s.querySelector('button.on')).length;
  document.getElementById('count').textContent = done + ' of ' + all.length + ' labelled';
}
function save(section) {
  const on = section.querySelector('button.on');
  const body = JSON.stringify({pair: section.dataset.pair,
    label: on ? on.dataset.v : '', notes: section.querySelector('input').value});
  state.textContent = 'saving'; state.className = '';
  pending = pending.then(() => fetch('/save', {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body}))
    .then(r => { if (!r.ok) throw new Error(r.status); state.textContent = 'saved'; })
    .catch(() => { state.textContent = 'NOT SAVED: is the script still running?';
                   state.className = 'bad'; });
}
document.querySelectorAll('section').forEach(section => {
  section.querySelectorAll('button').forEach(b => b.onclick = () => {
    const was = b.classList.contains('on');
    section.querySelectorAll('button').forEach(x => x.classList.remove('on'));
    if (!was) b.classList.add('on');
    count(); save(section);
  });
  section.querySelector('input').onchange = () => save(section);
});
// one player at a time
document.addEventListener('play', e => document.querySelectorAll('audio').forEach(
  a => { if (a !== e.target) a.pause(); }), true);
count();
</script>"""


class PairsFile:
    """pairs.csv in memory, rewritten atomically on every change."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / "pairs.csv"
        self.lock = Lock()
        with open(self.path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            self.columns = list(reader.fieldnames or [])
            self.rows = list(reader)
        label = next((c for c in LABEL_COLUMNS if c in self.columns), None)
        if label is None or "pair" not in self.columns:
            raise SystemExit(f"{self.path} is not a listening file (columns: {self.columns})")
        self.label = label
        if "notes" not in self.columns:
            self.columns.append("notes")

    def update(self, pair: str, label: str, notes: str) -> bool:
        with self.lock:
            row = next((r for r in self.rows if r["pair"] == pair), None)
            if row is None or label not in VERDICTS:
                return False
            row[self.label], row["notes"] = label, notes
            partial = self.path.with_name("pairs.csv.part")
            with open(partial, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.columns, restval="")
                writer.writeheader()
                writer.writerows(self.rows)
            os.replace(partial, self.path)
            return True


def render(pairs: PairsFile, folder: Path) -> str:
    sections = []
    for row in pairs.rows:
        # listen_pairs.py does not write file_ab to its CSV; the name is fixed
        file_ab = row.get("file_ab") or f"pair_{int(row['pair']):02d}_AB.wav"
        players = [("A then B", file_ab)]
        for side in ("A", "B"):
            name = file_ab.replace("_AB.", f"_{side}.")
            if name != file_ab and (folder / name).exists():
                players.append((side, name))
        about = ""
        if row.get("title_a"):  # content pairs; artist pairs are judged blind
            about = "<p>" + "<br>".join(
                f"{s.upper()}: {html.escape(row.get(f'artist_{s}') or '')} &mdash; "
                f"<i>{html.escape(row.get(f'title_{s}') or '')}</i>" for s in ("a", "b")
            ) + "</p>"
        audio = "".join(
            f'<div class="row"><b>{label}</b><audio controls preload="none" '
            f'src="/{html.escape(name)}"></audio></div>' for label, name in players
        )
        current = (row.get(pairs.label) or "").strip().lower()
        buttons = "".join(
            f'<button data-v="{v}"{" class=on" if v == current else ""}>{v}</button>'
            for v in ("y", "p", "n")
        )
        pair = html.escape(row["pair"])
        sections.append(
            f'<section data-pair="{pair}"><h2>Pair {pair}</h2>{about}{audio}'
            f'<div class="row"><b>{pairs.label.replace("_", " ")}</b>{buttons}</div>'
            f'<input placeholder="notes: different section, different melody, '
            f'only half matches..." value="{html.escape(row.get("notes") or "")}">'
            f"</section>"
        )
    return PAGE.replace("__SECTIONS__", "".join(sections))


def make_handler(pairs: PairsFile, folder: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def reply(self, status: int, kind: str, body: bytes, **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser stopped loading a clip

        def do_GET(self) -> None:
            name = unquote(urlparse(self.path).path).lstrip("/")
            if not name:
                page = render(pairs, folder).encode("utf-8")
                self.reply(200, "text/html; charset=utf-8", page, Cache_Control="no-store")
                return
            path = folder / name
            if Path(name).name != name or path.suffix != ".wav" or not path.is_file():
                self.reply(404, "text/plain", b"not found")
                return
            data = path.read_bytes()
            # Safari only plays audio from servers that answer Range requests
            wanted = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if wanted and int(wanted[1]) < len(data):
                first = int(wanted[1])
                last = min(int(wanted[2]) if wanted[2] else len(data) - 1, len(data) - 1)
                self.reply(206, "audio/wav", data[first : last + 1], Accept_Ranges="bytes",
                           Content_Range=f"bytes {first}-{last}/{len(data)}")
            else:
                self.reply(200, "audio/wav", data, Accept_Ranges="bytes")

        def do_POST(self) -> None:
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                self.reply(404, "text/plain", b"not found")
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(size))
                ok = pairs.update(str(data["pair"]), str(data["label"]), str(data["notes"]))
            except (ValueError, KeyError, TypeError):
                ok = False
            self.reply(200 if ok else 400, "text/plain", b"ok" if ok else b"bad request")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="folder holding pairs.csv and the clips")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not (args.folder / "pairs.csv").exists():
        raise SystemExit(f"no pairs.csv in {args.folder}")
    pairs = PairsFile(args.folder)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(pairs, args.folder))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"{len(pairs.rows)} pairs; labels go to {pairs.path}\nopen {url}  (Ctrl-C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
