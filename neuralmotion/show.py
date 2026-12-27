"""A page that shows movements on a character: served from this computer, or saved as one file that needs nothing else."""

import base64
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from .body import Body
from .convert import load
from .figure import load as character_of

PAGE = Path(__file__).with_name("show.html")


def pack(a, kind):
    return base64.b64encode(np.ascontiguousarray(a, kind).tobytes()).decode()


def character(c):
    """what the page needs of a character"""
    return dict(
        parent=[int(p) for p in c.parent],
        roles={r: int(j) for r, j in c.roles.items()},
        tall=float(c.tall),
        parts=[[str(n), int(a), int(b)] for n, a, b in c.parts],
        joints=pack(c.joints, "<f4"),
        file_joints=pack(c.file_joints, "<f4"),
        made=pack(c.made, "<f4"),
        points=pack(c.file_points, "<f4"),
        faces=pack(c.faces, "<u4"),
        bones=pack(c.bones, "<u2"),
        weights=pack(c.weights, "<f4"),
    )


def as_json(m):
    """the same as in a .motion.json file"""
    q = m.turns / np.linalg.norm(m.turns, axis=-1, keepdims=True)
    head = dict(name=m.name, fps=m.fps, loop=m.loop, frames=len(m.hips), bones=m.bones, parts=m.parts, about=m.about)
    return dict(head, turns=pack(np.round(q * 32767), "<i2"), hips=pack(m.hips, "<f4"))


def named(paths):
    out = {}
    for p in paths:
        own = Path(p).name.removesuffix(".json").removesuffix(".motion")
        while own in out:
            own += "'"
        out[own] = str(p)
    return out


def save(path, files, character_file=None, numbers=True):
    """one page with everything in it"""
    from .clean import report

    body = Body(character_of(character_file))
    files = named(files)
    data = {"character": character(body.c), "names": list(files)}
    for n, p in files.items():
        m = load(p)
        data["motion/" + n] = as_json(m)
        if numbers:
            data["report/" + n] = report(m, body)
    text = json.dumps(data).replace("</", "<\\/")
    Path(path).write_text(PAGE.read_text().replace("/*DATA*/ null", text), encoding="utf-8")


def serve(files, character_file=None, port=8137, open_page=True):
    """shows them until it is stopped with Ctrl+C. Only this computer can see the page"""
    from .clean import report

    body = Body(character_of(character_file))
    files, done = named(files), {}

    def answer(what):
        kind, _, name = what.partition("/")
        if what == "character":
            return character(body.c)
        if what == "names":
            return list(files)
        if name in files and kind == "motion":
            return as_json(load(files[name]))
        if name in files and kind == "report":
            return report(load(files[name]), body)
        raise KeyError(what)

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            what = unquote(self.path.split("?")[0].lstrip("/"))
            try:
                if what == "":
                    self.give(200, "text/html; charset=utf-8", PAGE.read_bytes())
                else:
                    if what not in done:
                        done[what] = json.dumps(answer(what)).encode()
                    self.give(200, "application/json", done[what])
            except KeyError:
                self.give(404, "text/plain; charset=utf-8", b"not here")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as problem:  # a file that cannot be read: the page says so
                self.give(500, "text/plain; charset=utf-8", str(problem).encode())

        def give(self, code, kind, data):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Page)
    except OSError:  # taken: any other
        server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(files)} movements at {address} (Ctrl+C ends it)", flush=True)
    if open_page:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
