"""Summarise the units.py battery (bytes vs Qwen-Coder tokens at equal FLOPs) and apply the pre-registered rule.

Rule (2026-10-22 analysis, before the run): leave bytes as the core if tokens need <= 0.5x the FLOPs to reach the
bytes arm's final test_a pass@1 AND beat bytes by >= 15 pp on test_b (longer names) in 2 of 3 seeds; keep bytes if
tokens are within 1.3x FLOPs and 5 pp; anything else is inconclusive.

Learned-alphabet arm (registered 2026-10-22 22:00, before its run, after seeing bytes_s0 final 1.8% and qwen_s0 34.6%
at 25%): a 256-symbol alphabet learned from the training text (line-bounded BPE, digits as slots, 6.48 bytes/unit).
Prediction: test_b >= qwen + 10 pp (shorter chains reach unseen length) and test_a >= qwen - 5 pp. Kill: test_b <=
qwen + 5 pp in 2 of 3 seeds -> its gain is only "shorter sequence", which generic BPE already gives.

Usage: units_report.py DIR   (reads units_{bytes,qwen}_s{seed}.json, writes DIR/units_rows.json for the panel)
"""

import glob
import json
import os
import sys

SPLITS = ["test_a", "test_num", "test_b"]


def load(d):
    runs = {}
    for p in sorted(glob.glob(f"{d}/units_*_s*.json")):
        r = json.load(open(p))
        runs[(r["info"]["unit"], r["info"]["seed"])] = r
    return runs


def flops_to_reach(log, split, target):
    """first FLOPs at which the curve reaches target, linear between milestones; None if never."""
    prev = (0, 0.0)
    for row in log:
        y = row[split]["pass@1"]
        if y >= target:
            x0, y0 = prev
            return x0 + (row["flops"] - x0) * ((target - y0) / (y - y0) if y > y0 else 1.0)
        prev = (row["flops"], y)
    return None


def main():
    d = sys.argv[1]
    runs = load(d)
    rows = []
    for (unit, seed), r in runs.items():
        steps = r["info"]["steps"]
        for row in r["log"]:
            for sp in SPLITS:
                e = row[sp]
                rows.append({"arm": unit, "seed": seed, "step": row["step"], "frac": round(row["step"] / steps, 3),
                             "flops": row["flops"], "flops_with_attn": row["flops_with_attn"],
                             "train_wall_s": row["train_wall_s"], "loss": row["loss"], "split": sp,
                             "pass1": e["pass@1"], "greedy_pass1": e["greedy_pass@1"],
                             "passk": e[f"pass@{e['k']}"], "mean_score": e["mean_score"],
                             "decode_wall_s": e["decode_wall_s"], "units_per_function": e["units_per_function"]})
    json.dump(rows, open(os.path.join(d, "units_rows.json"), "w"))

    verdicts, vrows = [], []
    for seed in sorted({s for _, s in runs}):
        if ("bytes", seed) not in runs or ("qwen", seed) not in runs:
            continue
        b, q = runs[("bytes", seed)]["log"], runs[("qwen", seed)]["log"]
        if b[-1]["step"] != runs[("bytes", seed)]["info"]["steps"] or q[-1]["step"] != runs[("qwen", seed)]["info"]["steps"]:
            continue                                          # unfinished run
        target = b[-1]["test_a"]["pass@1"]
        f = flops_to_reach(q, "test_a", target)
        ratio = f / b[-1]["flops"] if f is not None else None
        gap_b = q[-1]["test_b"]["pass@1"] - b[-1]["test_b"]["pass@1"]
        gap_a = q[-1]["test_a"]["pass@1"] - b[-1]["test_a"]["pass@1"]
        leave = ratio is not None and ratio <= 0.5 and gap_b >= 0.15
        # tokens not meaningfully cheaper (or never reaching bytes) and not better on long names -> keep bytes
        keep = (ratio is None or ratio >= 1 / 1.3) and gap_b <= 0.05 and gap_a <= 0.05
        verdicts.append("leave" if leave else "keep" if keep else "inconclusive")
        vrows.append({"seed": str(seed), "bytes_test_a": target, "flops_ratio": ratio and round(ratio, 2),
                      "gap_a_pp": round(100 * gap_a, 1), "gap_b_pp": round(100 * gap_b, 1),
                      "gap_b_greedy_pp": round(100 * (q[-1]["test_b"]["greedy_pass@1"] - b[-1]["test_b"]["greedy_pass@1"]), 1),
                      "decode_speedup": round(b[-1]["test_b"]["decode_wall_s"] / max(q[-1]["test_b"]["decode_wall_s"], 1e-9), 1),
                      "units_ratio": round(b[-1]["test_b"]["units_per_function"] / q[-1]["test_b"]["units_per_function"], 1),
                      "verdict": verdicts[-1]})
        print(json.dumps({"seed": seed, "bytes_final_test_a": target, "qwen_flops_ratio_to_reach_it": ratio and round(ratio, 3),
                          "final_pass1": {sp: {"bytes": b[-1][sp]["pass@1"], "qwen": q[-1][sp]["pass@1"]} for sp in SPLITS},
                          "final_greedy": {sp: {"bytes": b[-1][sp]["greedy_pass@1"], "qwen": q[-1][sp]["greedy_pass@1"]} for sp in SPLITS},
                          "decode_wall_s_test_b": {"bytes": b[-1]["test_b"]["decode_wall_s"], "qwen": q[-1]["test_b"]["decode_wall_s"]},
                          "units_per_function_test_b": {"bytes": b[-1]["test_b"]["units_per_function"],
                                                        "qwen": q[-1]["test_b"]["units_per_function"]},
                          "train_wall_s": {"bytes": b[-1]["train_wall_s"], "qwen": q[-1]["train_wall_s"]},
                          "verdict": verdicts[-1]}))
    if verdicts:
        n = len(verdicts)
        final = ("leave bytes" if verdicts.count("leave") >= 2 else "keep bytes" if verdicts.count("keep") >= 2
                 else "inconclusive") if n >= 3 else f"provisional ({n} seed(s)): {verdicts}"
        print(json.dumps({"seeds": n, "verdicts": verdicts, "decision": final}))
        mean = lambda k: round(sum(r[k] for r in vrows) / n, 2) if all(r[k] is not None for r in vrows) else None  # noqa: E731
        vrows.append({"seed": "all", **{k: mean(k) for k in vrows[0] if k not in ("seed", "verdict")},
                      "verdict": final})
    lv = []
    for seed in sorted({s for _, s in runs}):
        if ("learned", seed) not in runs or ("qwen", seed) not in runs:
            continue
        l, q = runs[("learned", seed)], runs[("qwen", seed)]
        if l["log"][-1]["step"] != l["info"]["steps"] or q["log"][-1]["step"] != q["info"]["steps"]:
            continue
        l, q = l["log"][-1], q["log"][-1]
        gb = l["test_b"]["pass@1"] - q["test_b"]["pass@1"]
        ga = l["test_a"]["pass@1"] - q["test_a"]["pass@1"]
        lv.append("win" if gb >= 0.10 and ga >= -0.05 else "kill" if gb <= 0.05 else "inconclusive")
        row = {"seed": f"learned-{seed}", "gap_a_pp": round(100 * ga, 1), "gap_b_pp": round(100 * gb, 1),
               "gap_num_pp": round(100 * (l["test_num"]["pass@1"] - q["test_num"]["pass@1"]), 1),
               "decode_speedup": round(q["test_b"]["decode_wall_s"] / max(l["test_b"]["decode_wall_s"], 1e-9), 1),
               "units_ratio": round(q["test_b"]["units_per_function"] / l["test_b"]["units_per_function"], 1),
               "verdict": lv[-1]}
        vrows.append(row)
        print(json.dumps({"learned_vs_qwen": row, "final_pass1": {sp: {"learned": l[sp]["pass@1"], "qwen": q[sp]["pass@1"]}
                                                                  for sp in SPLITS}}))
    if lv:
        n = len(lv)
        dec = (("learned wins" if lv.count("win") >= 2 else "learned killed" if lv.count("kill") >= 2 else "inconclusive")
               if n >= 3 else f"provisional ({n} seed(s)): {lv}")
        print(json.dumps({"learned_seeds": n, "verdicts": lv, "decision": dec}))
        vrows.append({"seed": "learned-all", "verdict": dec})
    json.dump(vrows, open(os.path.join(d, "units_verdicts.json"), "w"))


if __name__ == "__main__":
    main()
