# Live-game clips: A01 at +300 ms action delay

Recorded 2026-12-03 on the Windows-on-ARM laptop: the real game (TMNF under TMInterface), real time, A01, sampled
policy, +300 ms injected action delay (measured realized delay 30.0 ticks on every decision). Both clips cover race
time 0:07-0:17 of one episode. Screen capture is ffmpeg `ddagrab` (desktop duplication); `gdigrab` only sees the menu
because the race is drawn with DirectX. The teal box top-left is the TMInterface console.

| File | Policy | Episode outcome |
| --- | --- | --- |
| `a01_nominal_300ms_swerve.mp4` | `exp1_a01_s2_fast20m_eps02_best.zip` (trained at 0 ms, hist 8) | climbs the banked wall, weaves at 20-150 km/h, hits the outer wall at 0:14 and flips at 0:15, off the track by 0:17 (stuck at 15% of the route) |
| `a01_latency_dr_300ms.mp4` | `exp1_a01_s2_h2dr30_best.zip` (latency DR 0-300 ms, hist 8) | holds its line at 250-380 km/h; finishes in 26.80 s |
| `a01_300ms_nominal_vs_dr_side_by_side.mp4` | both, same race-time window | |

The episodes are reproducible: two separate sessions (`results/tm_sim/live_video_a01_s2_300ms.json`, `..._take2.json`)
gave exactly the round-4 live outcomes for these seeds at 300 ms (nominal: stuck at 0.15, 0.06, 0.78 of the route;
DR: finished in 30.44, 26.80, 27.54 s). Nominal s2 failed all 10 round-4 live episodes at 300 ms; DR s2 finished all 10.

Reproduce: `bash tm_sim/runs/live_round4.sh a01 --name video --episodes 3 --delays-ms 300 --models <zip(s)>`, with
the game window in front, while recording `ffmpeg -f lavfi -i "ddagrab=framerate=30,hwdownload,format=bgra"`.

GIF versions (same clips, 12 fps, 640 px wide; side by side 960 px) sit next to each MP4 with a `.gif` extension.
Made with ffmpeg `palettegen`/`paletteuse` (192 colours, Bayer dither).

`a01_nominal_300ms_straightaway_15s.{mp4,gif}`: no caption, 15 s loop (GIF 720 px, 12 fps). Same nominal seed 2 at
+300 ms, a later episode (round-4 episode 3, stuck at 78% of the route), race time 0:42.2-0:57.2: skids and swerves
toward the left edge, runs the long straightaway up to 284 km/h, clips the right wall at 0:51, wobbles into the loop
crooked, flies off and backflips onto the grass.
