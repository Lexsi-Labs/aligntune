"""Remove local paths from the stream outputs of executed notebooks before they are committed.

Library warnings (transformers, peft, nbformat) print the full path of the file that raised them, e.g.
/home/<user>/.../site-packages/..., to stderr; those outputs carry no result and are dropped. Library log lines on
stdout (Unsloth prints its cache folder and where it saved a merge) keep their text with each local path replaced by
"<local path>". The case-study tests reject any local absolute path in a saved notebook. Display outputs (tables,
plots) are left alone: if one of them holds a local path, the test still fails and the cell needs a real fix.

  python scripts/clean_notebook_outputs.py notebooks/case_studies/*.ipynb
"""
import json
import re
import sys

LOCAL_PATH = re.compile(r"/Users/|/home/[a-z]|/private/var/|/private/tmp/|/content/drive|[A-Z]:\\\\Users")
PATH_TOKEN = re.compile(r"(?:/Users/|/home/[a-z]|/private/var/|/private/tmp/|/content/drive)[^\s`'\"]*")


def clean(nb):
    dropped = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        kept = []
        for out in cell.get("outputs", []):
            text = "".join(out.get("text", [])) if isinstance(out.get("text"), list) else out.get("text", "")
            if out.get("output_type") == "stream" and LOCAL_PATH.search(text):
                if out.get("name") == "stderr":
                    dropped += 1
                    continue
                out["text"] = PATH_TOKEN.sub("<local path>", text)
            kept.append(out)
        cell["outputs"] = kept
    return dropped


def main(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            nb = json.load(f)
        dropped = clean(nb)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(f"{path}: dropped {dropped} stderr output(s) with a local path")


if __name__ == "__main__":
    assert clean({"cells": [{"cell_type": "code", "outputs": [
        {"output_type": "stream", "name": "stderr", "text": ["/home/u/venv/lib/x.py:1: FutureWarning\n"]},
        {"output_type": "stream", "name": "stdout", "text": ["accuracy 0.8\n"]}]}]}) == 1
    demo = {"cells": [{"cell_type": "code", "outputs": [
        {"output_type": "stream", "name": "stdout", "text": ["Saved to `/home/u/work/merged`.\n"]}]}]}
    clean(demo)
    assert demo["cells"][0]["outputs"][0]["text"] == "Saved to `<local path>`.\n", demo
    main(sys.argv[1:])
