import pathlib
p = pathlib.Path("fusion/fuse.py")
s = p.read_text(encoding="utf-8")
s = s.replace('def fuse(clip', '''def read_vlm(path, thr):
    out = {}
    for d in map(json.loads, pathlib.Path(path).read_text(encoding="utf-8").splitlines()):
        p = d.get("token_prob")
        out[d["image_id"]] = d["species"] if (p is None or p >= thr) else ""
    return out


def fuse(clip''', 1)
s = s.replace('    ap.add_argument("--compare"', '    ap.add_argument("--min-prob", type=float, default=0.5, help="VLM abstains below this token probability")\n    ap.add_argument("--compare"', 1)
s = s.replace('read(args.vlm))', 'read_vlm(args.vlm, args.min_prob))', 1)
p.write_text(s, encoding="utf-8")
