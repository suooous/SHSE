"""Encode observations or render a saved integration-state trajectory.

Offline state rendering calls mj_setState and mj_forward, never mj_step.
"""
from pathlib import Path
import json
import os


def font(size):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def observation_video(frames, output, fps=20):
    import imageio.v2 as imageio
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output, fps=fps, codec="libx264", pixelformat="yuv420p",
                            macro_block_size=2, ffmpeg_params=["-movflags", "+faststart"], quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)


def export(trajectory, output, case="rescue", fps=20):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import numpy as np
    with np.load(trajectory, allow_pickle=False) as saved:
        if "frames" in saved:
            observation_video(saved["frames"], output, fps)
            return
        arrays = {key: saved[key] for key in saved.files}
    scene = Path(trajectory).with_name("antmaze_scene.mjb")
    if not scene.is_file():
        raise FileNotFoundError(f"Missing rendering scene: {scene}")
    import mujoco
    from PIL import Image, ImageDraw
    import imageio.v2 as imageio
    from ..assets import sha256

    model = mujoco.MjModel.from_binary_path(str(scene))
    model.body_pos[:] = arrays[f"{case}_body_pos"]
    model.site_pos[:] = arrays[f"{case}_site_pos"]
    model.vis.global_.offwidth = 560
    model.vis.global_.offheight = 420
    data = mujoco.MjData(model)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    labels = ("Native H-JEPA", "SHSE-P")
    methods = ("native", "shse_p")
    states = [arrays[f"{case}_{method}_states"] for method in methods]
    count = max(map(len, states))
    task = int(arrays[f"{case}_native_task"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    goal = np.asarray(arrays[f"{case}_goal"]).reshape(-1)
    frame_hashes = []
    # Keep the same original back camera for both methods; render at higher resolution.
    camera = "back"
    renderer = mujoco.Renderer(model, height=420, width=560)
    from ..graphics import renderer_info
    graphics = renderer_info()
    try:
        with imageio.get_writer(output, fps=fps, codec="libx264", pixelformat="yuv420p", quality=8,
                                macro_block_size=2, ffmpeg_params=["-movflags", "+faststart"]) as writer:
            for step in range(count + fps):
                canvas = Image.new("RGB", (1200, 624), "#f8f7f3")
                draw = ImageDraw.Draw(canvas)
                draw.text((32, 18), "SHSE / Visual AntMaze", fill="#17243b", font=font(25))
                draw.text((32, 53), f"Task {task}  ·  checkpoint 42  ·  saved-state rendering  ·  {fps} physical steps / playback second",
                          fill="#627083", font=font(15))
                for column, (method, label, trajectory_states) in enumerate(zip(methods, labels, states)):
                    index = min(step, len(trajectory_states) - 1)
                    mujoco.mj_setState(model, data, trajectory_states[index], state_type)
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera)
                    # A goal marker is a display annotation; it is not fed to the policy.
                    scene_object = renderer.scene
                    if scene_object.ngeom < scene_object.maxgeom:
                        geometry = scene_object.geoms[scene_object.ngeom]
                        mujoco.mjv_initGeom(geometry, mujoco.mjtGeom.mjGEOM_SPHERE,
                                           np.array([.32, .32, .32]), np.array([goal[0], goal[1], .4]),
                                           np.eye(3).reshape(-1), np.array([.1, .8, .55, .9], dtype=np.float32))
                        scene_object.ngeom += 1
                    frame = renderer.render().copy()
                    x = 32 + column * 576
                    canvas.paste(Image.fromarray(frame), (x, 118))
                    draw.text((x, 88), label, fill="#17243b" if column == 0 else "#235ee8", font=font(21))
                    success = bool(arrays[f"{case}_{method}_success"])
                    endpoint = index == len(trajectory_states) - 1
                    status = ("SUCCESS" if success else "BUDGET EXHAUSTED") if endpoint else "EXECUTING"
                    draw.text((x, 550), f"Step {index:03d}   /   {status}", fill="#167651" if endpoint and success else "#43536b", font=font(17))
                draw.text((32, 592), "Same task and playback timeline. Completed episodes hold their final frame. Green marker: navigation goal.",
                          fill="#627083", font=font(14))
                if step == 0:
                    canvas.save(output.with_suffix(".jpg"), quality=92)
                if step in (0, 100, count - 1):
                    canvas.save(output.with_name(output.stem + f"_step{min(step, count - 1):03d}.jpg"), quality=92)
                writer.append_data(np.asarray(canvas))
    finally:
        renderer.close()
    metadata = {
        "case": case, "task": task, "checkpoint_seed": 42, "fps": fps,
        "frame_count": count + fps, "source_sha256": sha256(trajectory),
        "scene_sha256": sha256(scene), "video_sha256": sha256(output),
        "method": "Existing integration states restored with mj_setState + mj_forward; no policy calls or mj_step.",
        "graphics": graphics, "camera": camera, "display": "560x420 per panel; goal sphere overlay; equal physical-step playback; one-second final hold.",
        "outcomes": {method: {"success": bool(arrays[f"{case}_{method}_success"]),
                               "last_step": len(arrays[f"{case}_{method}_states"]) - 1} for method in methods},
        "scope": "Post-hoc qualitative case. See docs/VIDEOS.md; not a representative sample or planning-speed measurement.",
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {output} ({count + fps} frames)")
