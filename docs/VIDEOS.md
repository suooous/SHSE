# Video assets and regeneration

The project page contains two paired Visual AntMaze comparisons from the existing checkpoint42 trajectories:

| Case | Task | Native | SHSE-P |
| --- | ---: | --- | --- |
| Rescue | 8 | No success within 350 steps | First success at step 222 |
| Loss | 26 | First success at step 219 | No success within 350 steps |

These are post-hoc qualitative cases, selected by the first audited seed/task within each rescue/loss stratum. They illustrate both behaviors and are not representative samples. Source SHA256 and selection evidence remain in `paper/data/CASE_PROVENANCE.json`.

`examples/trajectories/antmaze_comparison.npz` contains the existing MuJoCo integration state sequences, model body/site positions, goals and endpoint labels. `antmaze_scene.mjb` stores the matching medium-stitch model geometry/camera from the frozen environment. The scene uses MuJoCo 3.14.0. The video renderer restores states with `mj_setState`, runs `mj_forward` to update geometry, and renders; it never calls `mj_step` or a policy. The original back camera is retained at a larger display resolution. A green goal sphere is a presentation annotation.

```bash
python -m pip install -e '.[video]'
shse video --trajectory examples/trajectories/antmaze_comparison.npz \
  --case rescue --output outputs/antmaze-rescue.mp4
shse video --trajectory examples/trajectories/antmaze_comparison.npz \
  --case loss --output outputs/antmaze-loss.mp4
```

Both panels use one physical step per video frame at 20 fps; this defines a presentation rate, not a claim about real-time control speed. A completed episode holds its final frame; the video adds a one-second final hold. No generated/interpolated frames or music are used. Each MP4 has a JPEG poster and a JSON manifest with hashes, settings and outcomes. Video compression means decoded video pixels are not original 64x64 policy inputs.

Fresh evaluations can use `--record-video` to save actual observation frames and encode an MP4. These outputs are distinct from the archived demonstrations. Export a fresh `observations.npz` with `shse video --trajectory PATH/observations.npz --output PATH/rollout.mp4`.
