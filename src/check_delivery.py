"""Run the delivered commands exactly as a user would, on a folder of photos without labels. GPU, about 2 minutes.

  .\\py src\\check_delivery.py

Copies 24 val_v2 photos under new names, adds one broken file (named to come last, so that the batches of 8 hold the
same photos as in system.py: the VLM's token_prob moves slightly with the other photos of its batch), then runs
predict.py and fuse.py from the project folder. Checks: one line per file, the broken file is "not sure", and every answer is the one that system.py gave for
the same photo (results/combine/system_val_v2.jsonl).
"""
import json
import shutil
import subprocess
import sys
import time

from paths import DATA, IMAGES, RESULTS, ROOT, record


def main() -> None:
    folder = RESULTS / "delivery_check"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "images").mkdir(parents=True)
    system = {json.loads(l)["image_id"]: json.loads(l)["species"] for l in (RESULTS / "combine" / "system_val_v2.jsonl").read_text(encoding="utf-8").splitlines()}
    ids = (DATA / "val_v2_ids.txt").read_text(encoding="utf-8").split()[:24]
    names = {}
    for k, i in enumerate(ids):
        names[f"photo {k:02d}"] = i  # a new name with a space: the system must not depend on the ids
        shutil.copy(IMAGES / f"{i}.jpg", folder / "images" / f"photo {k:02d}.JPG")
    (folder / "images" / "zz_broken.jpg").write_bytes(b"not a photo")
    began = time.time()
    for command in (["predict.py", "--images", folder / "images", "--out", folder / "vlm.jsonl"],
                    ["fuse.py", "--vlm", folder / "vlm.jsonl", "--out", folder / "final.jsonl"]):
        subprocess.run([sys.executable, "-B", *map(str, command)], cwd=ROOT, check=True)
    final = {json.loads(l)["image_id"]: json.loads(l)["species"] for l in (folder / "final.jsonl").read_text(encoding="utf-8").splitlines()}
    same = sum(final.get(n) == system.get(i) for n, i in names.items())
    ok = len(final) == len(names) + 1 and final.get("zz_broken") == "" and same == len(names)
    summary = (f"delivery check: {len(final)} lines for {len(names) + 1} files, broken file -> {final.get('zz_broken')!r}, "
               f"same answer as system.py {same}/{len(names)}, {time.time() - began:.0f} s in all: {'PASSED' if ok else 'FAILED'}")
    record(summary)
    print(summary)


if __name__ == "__main__":
    main()
