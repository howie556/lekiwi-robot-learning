"""Extra-credit video v2: new title + the Dec 16 cut (trials 14/15, reused) + the Dec 18 residual-PPO real run.
Run: .venv_gpu/Scripts/python.exe report/make_video_v2.py      Originals are only read.
Output: report/video/real_stacking_v2_h264.mp4 (1280x720, 30 fps, H.264, no audio)."""
import json
import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'video'); os.makedirs(OUT, exist_ok=True)
FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')
OLD = os.path.join(HERE, '..', 'docs', 'assets', 'real_stacking_h264.mp4')   # v1 cut; keep 4.0-85.2 s (no title, no old summary)
PHONE = os.environ.get('PHONE_VIDEO', 'phone_video.mp4')   # operator's phone recording
LOG = os.environ.get('RUN_LOG_DIR', 'act_gc_skills_1797561393303172700')   # logged run folder
PHONE_OFFSET = 0.0       # phone t = log t (grasp close 18.6 s, release 29.6 s match the footage)
W, H, FPS, VW, PX = 1280, 720, 30, 405, 60
TX = PX + VW + 50
F = 'C:/Windows/Fonts/'
def font(sz, bold=False): return ImageFont.truetype(F + ('segoeuib.ttf' if bold else 'segoeui.ttf'), sz)
BG, INK, DIM, ACC, OK, WARN, RL = (24, 26, 30), (236, 236, 236), (130, 134, 140), (80, 160, 255), (40, 200, 140), (255, 170, 40), (220, 110, 255)

PHASES = ['Approach (ACT policy)', 'Wrist-camera visual servo', 'Grasp', 'Lift', 'Carry + align over target   [residual PPO]',
          'Roll, descend, release   [residual PPO]', 'Retreat']
MODE2PH = {None: 0, 'None': 0, 'align': 0, 'w_servo': 1, 'down': 2, 'close': 2, 'lift': 3, 'p_align': 4, 'p_roll': 5,
           'p_down': 5, 'p_open': 5, 'p_up': 6, 'done': 6}
DESC = {0: 'Both cubes are located once from the front camera; ACT drives the arm toward the left (source) cube.',
        1: 'Hover: the wrist camera measures the marker; one correction (roll, then x-y), then the servos settle.',
        2: 'IK skill descends and closes the jaw; the gripper encoder confirms the hold.',
        3: 'Lift straight up with the cube.',
        4: 'Carry to the target. The residual PPO policy now adds a bounded Cartesian correction to the IK place target, '
           'using the target marker seen by the wrist camera.',
        5: 'Wrist roll, descend and open. The residual stays bounded and is forced to zero once the jaw opens.',
        6: 'Retreat: the cube is stacked.'}
# phone-time segments (s): (start, end, playback speed)
SEGS = [(0, 3, 1), (3, 16.5, 2), (16.5, 34.3, 1)]


def wrap(s, n):
    out, cur = [], ''
    for w in s.split():
        if len(cur) + len(w) + 1 > n: out.append(cur); cur = w
        else: cur = (cur + ' ' + w).strip()
    return out + [cur]


def card(lines, secs, wr):
    img = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(img)
    tot = sum(sz + gap for _, sz, _, _, gap in lines); y = (H - tot) // 2
    for txt, sz, bold, col, gap in lines:
        f = font(sz, bold); d.text(((W - d.textlength(txt, font=f)) / 2, y), txt, font=f, fill=col); y += sz + gap
    fr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    for _ in range(int(secs * FPS)): wr.write(fr)


def load_log():
    rows = [json.loads(l) for l in open(os.path.join(LOG, 'samples.jsonl'), encoding='utf-8')]
    t0 = rows[0]['timestamp_ns']; ts = np.array([(r['timestamp_ns'] - t0) / 1e9 for r in rows])
    return rows, ts


def frame(phone_bgr, row, speed):
    ph = MODE2PH.get(row['mode'], 0)
    canvas = Image.new('RGB', (W, H), BG)
    v = cv2.resize(phone_bgr, (VW, H), interpolation=cv2.INTER_AREA)
    canvas.paste(Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)), (PX, 0))
    d = ImageDraw.Draw(canvas)
    d.text((TX, 30), 'Real run with residual PPO in the loop', font=font(28, True), fill=INK)
    d.text((TX, 70), 'Dec 18, 2026  |  SO-101 on LeKiwi  |  ACT-GC + IK skills + residual PPO', font=font(17), fill=DIM)
    if speed != 1:
        d.rounded_rectangle([W - 140, 30, W - 50, 64], 8, fill=(60, 62, 70)); d.text((W - 125, 32), f'{speed}x speed', font=font(18, True), fill=WARN)
    y = 112
    for i, p in enumerate(PHASES):
        cur = i == ph; col = ACC if cur else (OK if i < ph else DIM)
        d.text((TX, y), '>' if cur else ('+' if i < ph else ' '), font=font(20, True), fill=col)
        d.text((TX + 28, y), p, font=font(20, cur), fill=col); y += 30
    y += 8; d.rectangle([TX, y, W - 50, y + 1], fill=(70, 72, 78)); y += 12
    for line in wrap(DESC[ph], 68):
        d.text((TX, y), line, font=font(18), fill=INK); y += 25
    # residual readout + wrist camera thumbnail
    by = H - 270
    rl = row.get('residual_log')
    active = bool(rl) and (any(rl[1]) or any(rl[2]))
    d.text((TX, by), 'Residual PPO', font=font(20, True), fill=RL if active else DIM)
    if active:
        (dx, dy, dz), (pitch, roll, grip) = rl[1], rl[2]
        d.text((TX, by + 30), f'ACTIVE  (phase {rl[0]})', font=font(18, True), fill=RL)
        d.text((TX, by + 58), f'dx {dx:+.1f}  dy {dy:+.1f}  dz {dz:+.1f} mm', font=font(18), fill=INK)
        d.text((TX, by + 84), f'pitch {pitch:+.1f}  roll {roll:+.1f} deg', font=font(18), fill=INK)
        d.text((TX, by + 110), 'target marker seen' if rl[3] else 'target marker not seen', font=font(16), fill=OK if rl[3] else WARN)
    else:
        d.text((TX, by + 30), 'gated off in this phase', font=font(18), fill=DIM)
    wimg = cv2.imread(os.path.join(LOG, 'wrist', f"{row['frame_index']:06d}.jpg"))
    if wimg is not None:
        tw, th = 320, 240
        canvas.paste(Image.fromarray(cv2.cvtColor(cv2.resize(wimg, (tw, th)), cv2.COLOR_BGR2RGB)), (W - 50 - tw, H - 40 - th))
        d.text((W - 50 - tw, H - 40 - th - 24), 'robot wrist camera (logged)', font=font(15), fill=DIM)
    d.text((TX, H - 30), 'Unedited real-time footage except where marked', font=font(15), fill=DIM)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def main():
    rows, ts = load_log()
    act = [r for r in rows if r['residual_log'] and (any(r['residual_log'][1]) or any(r['residual_log'][2]))]
    dyv = np.array([r['residual_log'][1][1] for r in act]); rollv = np.array([r['residual_log'][2][1] for r in act])
    p1, p3 = os.path.join(OUT, '_v2_title.mp4'), os.path.join(OUT, '_v2_residual.mp4')
    wr = cv2.VideoWriter(p1, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    card([('Learning to Stack Cubes on a Real SO-101 Arm', 44, True, INK, 18),
          ('ACT + gated IK skills + wrist visual servo + residual PPO', 26, False, ACC, 40),
          ('Haowen Zheng  |  ROB-GY 6003 Extra Credit  |  NYU Tandon', 22, False, DIM, 10),
          ('Real-robot runs, unedited speed except where marked', 20, False, DIM, 0)], 4, wr)
    wr.release()
    wr = cv2.VideoWriter(p3, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    card([('Dec 18: residual PPO on the real robot', 40, True, INK, 16),
          ('Same pipeline, now with the learned residual active during placement', 24, False, RL, 0)], 2.5, wr)
    cap = cv2.VideoCapture(PHONE); fps = cap.get(5); last = None
    for s, e, spd in SEGS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps)); n = int((e - s) * fps)
        for k in range(n):
            ok, fr = cap.read()
            if not ok: break
            last = fr
            if k % spd: continue
            t = s + k / fps - PHONE_OFFSET; row = rows[int(np.clip(np.searchsorted(ts, t), 0, len(rows) - 1))]
            wr.write(frame(fr, row, spd))
    for _ in range(int(2 * FPS)):
        wr.write(frame(last, rows[-1], 1))
    card([('Results', 40, True, INK, 24),
          ('Real robot, Dec 16 and 18: 6 autonomous stacks', 26, False, OK, 12),
          ('trials 14 and 15  +  4 stacks on Dec 18, one with the residual PPO in the loop', 21, False, INK, 30),
          (f'Residual PPO on the real run: active {len(act)} control steps during placement,', 21, False, RL, 8),
          (f'mean y correction {dyv.mean():+.1f} mm (max {np.abs(dyv).max():.1f} mm), roll up to {np.abs(rollv).max():.1f} deg', 21, False, RL, 30),
          ('Simulation, 150 held-out scenes (residual C):', 22, True, WARN, 12),
          ('ACT 2.0%   |   ACT + IK 39.3%   |   + selective residual PPO 60.7%   |   scripted expert 70.7%', 21, False, INK, 0)], 7, wr)
    wr.release()
    final = os.path.join(OUT, 'real_stacking_v2_h264.mp4')
    cmd = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-i', p1, '-i', OLD, '-i', p3, '-filter_complex',
           '[0:v]setpts=PTS-STARTPTS,fps=30,format=yuv420p[a];[1:v]trim=start=4.0:end=85.2,setpts=PTS-STARTPTS,fps=30,format=yuv420p[b];'
           '[2:v]setpts=PTS-STARTPTS,fps=30,format=yuv420p[c];[a][b][c]concat=n=3:v=1:a=0[v]',
           '-map', '[v]', '-c:v', 'libx264', '-crf', '20', '-preset', 'medium', '-movflags', '+faststart', final]
    subprocess.run(cmd, check=True)
    for p in (p1, p3):
        os.remove(p)        # intermediate files this script just wrote
    print(final, os.path.getsize(final) // 1024, 'KB')


if __name__ == '__main__':
    main()
