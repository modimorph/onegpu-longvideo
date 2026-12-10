"""Node-by-node table of ComfyUI API graphs (one column per graph, one row per node class); prompt text and file names are left out.
usage: graph_diff.py NAME=graph.json [NAME=graph.json ...] [--all]"""
import json
import sys

SKIP = {"prompt", "image", "audio", "file", "filename_prefix"}


def settings(node: dict) -> str:
    vals = [f"{k}={v}" for k, v in sorted(node["inputs"].items()) if k not in SKIP and not (isinstance(v, list) and len(v) == 2 and isinstance(v[1], int))]
    links = sorted(k for k, v in node["inputs"].items() if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int) and k.startswith("ref_"))
    if links:
        vals.append(f"refs={len(links)} ({', '.join(sorted({k.split('.')[0] for k in links}))})")
    return "; ".join(vals) or "(no settings)"


def by_class(g: dict) -> dict:
    out: dict = {}
    for n in g.values():
        out.setdefault(n["class_type"], []).append(settings(n))
    return {k: " / ".join(sorted(v)) if len(v) == 1 else f"{len(v)}x: " + " / ".join(sorted(set(v))) for k, v in out.items()}


def main(argv):
    show_all = "--all" in argv
    named = [a.split("=", 1) for a in argv if not a.startswith("--")]
    cols = [(name, by_class(json.load(open(path)))) for name, path in named]
    classes = sorted({c for _, g in cols for c in g})
    print("| Node class | " + " | ".join(n for n, _ in cols) + " | Same |")
    print("|---|" + "---|" * len(cols) + "---|")
    for c in classes:
        cells = [g.get(c, "absent") for _, g in cols]
        same = len(set(cells)) == 1
        if same and not show_all:
            continue
        print(f"| {c} | " + " | ".join(x.replace("|", "/") for x in cells) + f" | {'yes' if same else 'NO'} |")


if __name__ == "__main__":
    main(sys.argv[1:])
