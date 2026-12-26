"""Select the host's NVIDIA EGL driver before loading OpenGL or MuJoCo.

Mesa software rasterization can change policy inputs, even with identical
physics states. Driver libraries are host dependencies and are not redistributed.
"""
from pathlib import Path
import os
import re
import sys


def configure(argv):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    configured = os.environ.get("SHSE_EGL_LIBRARY_DIR")
    candidates = [Path(configured)] if configured else []
    version_file = Path("/proc/driver/nvidia/version")
    version = re.search(r"Kernel Module\s+(\d+(?:\.\d+){1,2})", version_file.read_text()) if version_file.is_file() else None
    if version:
        candidates.append(Path.home() / ".cache/shse/nvidia-egl" / version.group(1))
    selected = next((path for path in candidates if (path / "10_nvidia.json").is_file()
                     and (path / "libEGL_nvidia.so.0").is_file()), None)
    if configured and selected is None:
        raise ValueError("SHSE_EGL_LIBRARY_DIR needs 10_nvidia.json and matching NVIDIA EGL shared libraries.")
    system = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if selected:
        paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
        changes = str(selected) not in paths
        os.environ["SHSE_EGL_LIBRARY_DIR"] = str(selected)
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(selected / "10_nvidia.json")
        os.environ["LD_LIBRARY_PATH"] = ":".join([str(selected)] + [p for p in paths if p and p != str(selected)])
        # The dynamic linker reads LD_LIBRARY_PATH at process startup.
        if changes:
            os.execve(sys.executable, [sys.executable, "-m", "shse", *argv], os.environ)
    elif system.is_file():
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(system))


def renderer_info():
    from OpenGL import GL
    def read(name):
        value = GL.glGetString(name)
        return value.decode() if value else "unknown"
    return {"vendor": read(GL.GL_VENDOR), "renderer": read(GL.GL_RENDERER), "version": read(GL.GL_VERSION)}
