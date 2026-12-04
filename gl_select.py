"""
A helper that automatically sets the MUJOCO_GL environment variable to suit the situation.

MuJoCo picks its rendering backend (GLFW/EGL/OSMesa) at import time, so this module
must be imported in each script before `import mujoco`:

    import gl_select  # noqa: F401  (must come before import mujoco)
    import mujoco

Behavior:
- If MUJOCO_GL is already set (specified by the user), it is left as is.
- If DISPLAY is set (local desktop, remote desktop, etc.), nothing is touched - the
  default backend (GLFW) works fine, so there is no reason to change it.
- If DISPLAY is not set (headless environments such as Colab), it is set automatically
  to "egl" (hardware acceleration) when a GPU is visible, or to "osmesa" (software
  rendering, slow but works anywhere) when not.
"""
import os
import shutil
import subprocess


def _has_nvidia_gpu():
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, check=True, timeout=5)
        return True
    except Exception:
        return False


if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    backend = "egl" if _has_nvidia_gpu() else "osmesa"
    os.environ["MUJOCO_GL"] = backend
    print(f"[gl_select] headless environment detected -> MUJOCO_GL={backend}")