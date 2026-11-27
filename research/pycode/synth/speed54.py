"""#54A learning-speed readout (2026-10-30). Reads liquid13 amendg logs (one JSON line per 250 steps) and reports, per
arm and seed, the first step where train loss < 0.1 (plateau exit) and < 0.01, plus final val/test post_amend_all.
A run that never crosses a threshold gets None (= slower than the budget). No compute, file read only.
Usage: speed54.py DIR [DIR ...]   (each DIR holds amendg/<arm>_lr<lr>_s<seed>.log + .json)"""
import glob
import json
import os
import sys
from collections import defaultdict


def first_below(rows, thr):
    for r in rows:
        if r.get("loss") is not None and r["loss"] < thr:
            return r["step"]
    return None


def main():
    table = defaultdict(list)
    for d in sys.argv[1:]:
        for lg in sorted(glob.glob(os.path.join(d, "amendg", "*.log"))):
            name = os.path.basename(lg)[:-4]
            arm, seed = name.split("_lr")[0], int(name.rsplit("_s", 1)[1])
            rows, res = [], None
            for line in open(lg):
                try:
                    j = json.loads(line)
                except ValueError:
                    continue
                if "step" in j:
                    rows.append(j)
                if "result" in j:
                    res = j["result"]
            table[arm].append({"seed": seed, "steps": rows[-1]["step"] if rows else 0,
                               "exit_0.1": first_below(rows, 0.1), "exit_0.01": first_below(rows, 0.01),
                               "val": res["val"][0] if res else None, "test_iid": res["test_iid"][0] if res else None})
    for arm in sorted(table):
        for r in sorted(table[arm], key=lambda r: r["seed"]):
            print(json.dumps({"arm": arm, **r}))


if __name__ == "__main__":
    main()
