"""python -m aerial_finder.iface {parse,serve,health,camera}"""
from __future__ import annotations

import argparse
import json
import sys

from .gateway import build_facade, serve
from .schema import ParseIn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rt-api")
    ap.add_argument("--config", default=None)
    ap.add_argument("--calib", default=None, help="D5 front-camera calib json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("text")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8100)
    sub.add_parser("health")
    cam = sub.add_parser("camera")
    cam_sub = cam.add_subparsers(dest="camera_cmd", required=True)
    cam_sub.add_parser("status")
    g = cam_sub.add_parser("grab")
    g.add_argument("--out", default="")
    t = cam_sub.add_parser("tune")
    t.add_argument("patch", help="JSON object with K, D, and/or metric_scale")
    args = ap.parse_args(argv)
    facade = build_facade(getattr(args, "config", None), load_parser=args.cmd in ("parse", "serve"),
                          calib=args.calib)
    if args.cmd == "parse":
        print(json.dumps(facade.parser.parse(ParseIn(args.text)).to_dict(), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "health":
        print(json.dumps(facade.health().to_dict(), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "camera":
        if facade.camera is None:
            raise SystemExit("camera offline")
        if args.camera_cmd == "status":
            print(json.dumps(facade.camera.status().to_dict(), ensure_ascii=False, indent=1))
            return 0
        if args.camera_cmd == "grab":
            rec = facade.camera.grab(args.out)
            print(json.dumps(rec.to_dict(), ensure_ascii=False, indent=1))
            return 0 if rec.ok else 1
        patch = json.loads(args.patch)
        if not isinstance(patch, dict):
            raise SystemExit("tune patch must be a JSON object")
        print(json.dumps(facade.camera.tune(patch).to_dict(), ensure_ascii=False, indent=1))
        return 0
    httpd = serve(facade, args.host, args.port)
    print(f"rt-api {args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
