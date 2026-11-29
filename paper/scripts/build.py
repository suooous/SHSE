"""Build the paper from any working directory using a user-local TeX engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

PAPER = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only cached Tectonic packages")
    args = parser.parse_args()
    subprocess.run([sys.executable, str(PAPER / "scripts/prepare_tables.py")], check=True)
    subprocess.run([sys.executable, str(PAPER / "scripts/prepare_distance_sensitivity.py")], check=True)
    subprocess.run([sys.executable, str(PAPER / "scripts/prepare_statistics95.py")], check=True)
    subprocess.run([sys.executable, str(PAPER / "scripts/prepare_visual_restructure.py")], check=True)
    subprocess.run([sys.executable, str(PAPER / "scripts/prepare_fixed_goal_continuation.py")], check=True)
    requested = os.environ.get("TECTONIC")
    engine = requested or shutil.which("tectonic")
    if not engine:
        local = Path.home() / ".local/bin/tectonic"
        if local.is_file():
            engine = str(local)
    if not engine:
        raise SystemExit("Tectonic not found. Run: python scripts/install_tex.py")
    out = PAPER / "build"
    out.mkdir(exist_ok=True)
    command = [engine, "--keep-logs", "--keep-intermediates", "--synctex", "--outdir", "build"]
    if args.offline:
        command.append("--only-cached")
    command.append("main.tex")
    # Respect a caller-provided reproducibility timestamp; use a stable draft date otherwise.
    env = os.environ.copy()
    env.setdefault("SOURCE_DATE_EPOCH", "1795363200")
    with (out / "build_console.log").open("w") as log:
        process = subprocess.Popen(command, cwd=PAPER, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = process.wait()
    if code:
        raise SystemExit(code)
    pdf = out / "main.pdf"
    if not pdf.is_file() or not pdf.read_bytes().startswith(b"%PDF-"):
        raise SystemExit("Compilation returned without a valid PDF")
    source_paths = [PAPER / "main.tex", PAPER / "statistical_details.tex",
                    PAPER / "template/llncs.cls", PAPER / "REPRODUCIBILITY.md",
                    *sorted((PAPER / "data").glob("*")),
                    *sorted((PAPER / "sections").glob("*.tex")),
                    *sorted((PAPER / "tables").glob("*.tex")),
                    *sorted((PAPER / "figures").glob("*.pdf")),
                    *sorted((PAPER / "figures").glob("*.png")),
                    *sorted((PAPER / "figures").glob("*.svg")),
                    *sorted((PAPER / "figures").glob("*.json")),
                    *sorted((PAPER / "scripts").glob("*.py"))]
    metadata = {
        "built_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "engine": subprocess.check_output([engine, "--version"], text=True).strip(),
        "offline": args.offline, "pdf": "build/main.pdf", "pdf_bytes": pdf.stat().st_size,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "source_sha256": {str(p.relative_to(PAPER)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_paths},
    }
    (out / "BUILD_INFO.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
