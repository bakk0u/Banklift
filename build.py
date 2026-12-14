import json
import subprocess
from pathlib import Path

import pandas as pd


def build():
    def cmd(*args):
        subprocess.run(args, cwd="ui", check=True)

    cmd(
        "./node_modules/.bin/tsc",
        "--jsx",
        "react",
        "--target",
        "es2022",
        "--moduleResolution",
        "bundler",
        "--module",
        "esnext",
        "--noEmit",
        "--skipLibCheck",
        "main.tsx",
    )
    cmd(
        "./node_modules/.bin/esbuild",
        "main.tsx",
        "--bundle",
        "--minify",
        "--outfile=app.js",
        "--legal-comments=inline",
    )
    d = {}
    for path in [
        *Path("outputs").glob("*.json"),
        *Path("outputs").glob("*.csv"),
        Path("results/capacity.csv"),
        Path("results/scores.csv"),
    ]:
        if path.stem in [
            "examples",
            "service",
            "load_stats",
            "load_stats_history",
            "load_failures",
            "load_exceptions",
        ]:
            continue
        d[path.stem] = (
            json.loads(path.read_text())
            if path.suffix == ".json"
            else json.loads(pd.read_csv(path).to_json(orient="records"))
        )
    ui = Path("ui")
    js = "\n".join(
        (ui / f).read_text()
        for f in ["node_modules/plotly.js-basic-dist-min/plotly-basic.min.js", "app.js"]
    ).replace("</script", "<\\/script")
    Path("BankLift2.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>BankLift · Decision study</title><meta name="viewport" content="width=device-width, initial-scale=1"><style>'
        + (ui / "style.css").read_text()
        + '</style><div id="root"></div><script>const D='
        + json.dumps(d)
        + ";\n"
        + js
        + "</script></html>"
    )


if __name__ == "__main__":
    build()
