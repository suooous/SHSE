"""Install the pinned Tectonic binary under ~/.local without administrator access."""
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import urllib.request

VERSION = "0.17.0"
URL = ("https://github.com/tectonic-typesetting/tectonic/releases/download/"
       "tectonic%400.17.0/tectonic-0.17.0-x86_64-unknown-linux-musl.tar.gz")
SHA256 = "8533d07f9ccbd7a65824b9e0459041bca34af1eb33daba48f59215593753a3b7"


def main():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("This pinned installer targets Linux x86_64 only.")
    base = Path.home() / ".local/share/tectonic" / VERSION
    binary = base / "tectonic"
    link = Path.home() / ".local/bin/tectonic"
    base.mkdir(parents=True, exist_ok=True)
    if binary.is_file():
        output = subprocess.check_output([str(binary), "--version"], text=True).strip()
        if output != f"Tectonic {VERSION}":
            raise SystemExit(f"Unexpected existing binary: {output}")
    else:
        print(f"Downloading Tectonic {VERSION} from the official release", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != SHA256:
            raise SystemExit("Release archive checksum mismatch")
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            member = tar.getmember("tectonic")
            if not member.isfile():
                raise SystemExit("Unexpected release member")
            data = tar.extractfile(member).read()
        temporary = base / "tectonic.new"
        temporary.write_bytes(data)
        temporary.chmod(0o755)
        os.replace(temporary, binary)
        (base / "INSTALL.json").write_text(json.dumps({
            "version": VERSION, "source": URL, "archive_sha256": SHA256,
            "binary_sha256": hashlib.sha256(data).hexdigest(), "install_prefix": str(base),
        }, indent=2) + "\n")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and link.resolve() == binary.resolve():
        pass
    elif link.exists() or link.is_symlink():
        raise SystemExit(f"Existing command left intact: {link}. Set TECTONIC={binary} to use this installation.")
    else:
        link.symlink_to(binary)
    print(subprocess.check_output([str(binary), "--version"], text=True).strip())
    print(f"Installed: {link}")
    print("The first build downloads TeX resources; later builds can use --offline.")


if __name__ == "__main__":
    main()
