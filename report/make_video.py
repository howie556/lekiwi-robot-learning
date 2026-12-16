"""Annotated cut of the two real stacking videos. Run: .venv_gpu/Scripts/python.exe report/make_video.py
Originals are only read. Output: report/video/real_stacking_annotated.mp4 (1280x720, 30 fps, no audio)."""
import os
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = 'D:/xwechat_files/wxid_xqsh7ir5w6wv32_5f98/temp/RWTemp/2026-12/9e20f478899dc29eb19741386f9343c8/'
V1, V2 = SRC + '65439ecff44811f9ea4ad30572f8e458.mp4', SRC + '77ab40498953ee2e1381996875915252.mp4'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'video'); os.makedirs(OUT, exist_ok=True)
W, H, FPS = 1280, 720, 30
VW = 405                                  # 720x1280 portrait -> 405x720
PX = 60                                   # video x offset
TX = PX + VW + 50                         # text panel x
F = 'C:/Windows/Fonts/'
def font(sz, bold=False): return ImageFont.truetype(F + ('segoeuib.ttf' if bold else 'segoeui.ttf'), sz)
BG, INK, DIM, ACC, OK, WARN = (24, 26, 30), (236, 236, 236), (130, 134, 140), (80, 160, 255), (40, 200, 140), (255, 170, 40)

PHASES = ['Approach (ACT policy)', 'Wrist-camera visual servo', 'Grasp', 'Lift', 'Carry + align over target', 'Place + release', 'Retreat']

# (start s, end s, speed, phase index, description)
SEG1 = [(0, 2, 1, 0, 'Two ArUco cubes are located once from the front camera at t = 0.'),
        (2, 9, 2, 0, 'ACT (trained on real teleop + sim demos) drives the arm toward the left cube.'),
        (9, 14, 1, 1, 'Hover + wrist servo: measure marker, correct roll then x-y, let servos settle.'),
        (14, 16.5, 1, 2, 'IK skill descends to 22 mm and closes the jaw; gripper encoder confirms a hold.'),
        (16.5, 18.5, 1, 3, 'Lift straight up from the grasp point.'),
        (18.5, 22, 1, 4, 'Carry to the target and hover over it before descending.'),
        (22, 24.5, 1, 5, 'Descend and open: the cube is stacked.'),
        (24.5, 31.5, 2, 6, 'Retreat command issued, but the arm did not rise (see notes).'),
        (31.5, 41.3, 1, 6, 'Close-up of the final stack.')]
SEG2 = [(0, 2, 1, 0, 'Cubes located once from the front camera at t = 0.'),
        (2, 13, 2, 0, 'ACT drives the arm toward the left cube.'),
        (13, 16.5, 1, 1, 'Hover + wrist visual servo over the source cube.'),
        (16.5, 18.5, 1, 2, 'First close is EMPTY: the gripper encoder reads 0.8 % (fully shut).'),
        (18.5, 24.5, 1, 1, 'Automatic regrasp: re-open, re-measure with the wrist camera, descend again.'),
        (24.5, 26.5, 1, 3, 'Second grasp holds (encoder 15.5 %), lift.'),
        (26.5, 33.5, 1, 4, 'Carry and hover over the target cube.'),
        (33.5, 35.5, 1, 5, 'Descend and open: the cube is stacked.'),
        (35.5, 45.4, 1, 6, 'Stack stays upright. Retreat again did not rise (see notes).')]
NOTE1 = ['Stacked on the target cube.', 'Top cube yaw ~30 deg off the bottom cube', '(visual estimate): wrist roll before release', 'needs work.', 'Retreat stalled: the 0.5 mm/frame lift step', 'was inside the servo deadband.']
NOTE2 = ['Stacked after an automatic regrasp.', 'Empty grasp detected from the gripper', 'encoder alone, no human intervention.', 'Yaw offset still visible; retreat still', 'stalled after release.']

def text_panel(img, title, sub, seg, notes, speed, done):
    d = ImageDraw.Draw(img)
    d.text((TX, 36), title, font=font(30, True), fill=INK)
    d.text((TX, 78), sub, font=font(18), fill=DIM)
    y = 130
    for i, p in enumerate(PHASES):
        cur = i == seg[3]
        col = ACC if cur else (OK if i < seg[3] or (done and i <= seg[3]) else DIM)
        mark = '>' if cur else ('+' if i < seg[3] else ' ')
        d.text((TX, y), mark, font=font(22, True), fill=col); d.text((TX + 30, y), p, font=font(22, cur), fill=col); y += 34
    y += 12
    d.rectangle([TX, y, W - 50, y + 1], fill=(70, 72, 78)); y += 14
    for line in wrap(seg[4], 62):
        d.text((TX, y), line, font=font(20), fill=INK); y += 28
    if speed != 1:
        d.rounded_rectangle([W - 140, 36, W - 50, 70], 8, fill=(60, 62, 70)); d.text((W - 125, 38), f'{speed}x speed', font=font(18, True), fill=WARN)
    if notes:
        y = H - 40 - 28 * len(notes) - 34
        d.text((TX, y), 'Notes', font=font(20, True), fill=WARN); y += 32
        for n in notes: d.text((TX, y), n, font=font(19), fill=INK); y += 28
    d.text((TX, H - 32), 'Real robot  |  SO-101 on LeKiwi  |  ACT-GC + gated IK skills, no RL residual', font=font(15), fill=DIM)

def wrap(s, n):
    out, cur = [], ''
    for w in s.split():
        if len(cur) + len(w) + 1 > n: out.append(cur); cur = w
        else: cur = (cur + ' ' + w).strip()
    return out + [cur]

def compose(frame, title, sub, seg, notes, speed, done=False, ring=None):
    canvas = Image.new('RGB', (W, H), BG)
    v = cv2.resize(frame, (VW, H), interpolation=cv2.INTER_AREA)
    canvas.paste(Image.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)), (PX, 0))
    if ring:
        d = ImageDraw.Draw(canvas); cx, cy, r = ring
        d.ellipse([PX + cx - r, cy - r, PX + cx + r, cy + r], outline=WARN, width=4)
    text_panel(canvas, title, sub, seg, notes, speed, done)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

def card(lines, secs, writer):
    img = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(img)
    tot = sum(sz + gap for _, sz, _, _, gap in lines); y = (H - tot) // 2
    for txt, sz, bold, col, gap in lines:
        f = font(sz, bold); w = d.textlength(txt, font=f); d.text(((W - w) / 2, y), txt, font=f, fill=col); y += sz + gap
    fr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    for _ in range(int(secs * FPS)): writer.write(fr)

def clip(path, segs, title, sub, notes_end, writer, freeze=None):
    cap = cv2.VideoCapture(path); fps = cap.get(5)
    last = None
    for si, seg in enumerate(segs):
        s, e, spd = seg[0], seg[1], seg[2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps)); n = int((e - s) * fps); k = 0
        final = si == len(segs) - 1
        while k < n:
            ok, fr = cap.read()
            if not ok: break
            if k % spd == 0:
                writer.write(compose(fr, title, sub, seg, notes_end if final else None, spd, done=final))
            last = fr; k += 1
        if freeze and abs(e - freeze[0]) < 1e-6 and last is not None:   # hold + highlight after this segment
            img = compose(last, title, sub, (0, 0, 1, seg[3], freeze[1]), notes_end, 1, done=True, ring=freeze[2])
            for _ in range(int(freeze[3] * FPS)): writer.write(img)

if __name__ == '__main__':
    path = os.path.join(OUT, 'real_stacking_annotated.mp4')
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    card([('Learning to Stack Cubes on a Real SO-101 Arm', 44, True, INK, 18),
          ('ACT + gated IK skills + wrist visual servo', 26, False, ACC, 40),
          ('Haowen Zheng  |  ROB-GY 6003 Extra Credit  |  NYU Tandon', 22, False, DIM, 10),
          ('Real-robot runs, unedited speed except where marked', 20, False, DIM, 0)], 4, wr)
    card([('Real trial 14', 40, True, INK, 16), ('First autonomous stack', 26, False, OK, 0)], 2, wr)
    clip(V1, SEG1, 'Real trial 14', 'First autonomous stack  |  Dec 16, 2026', NOTE1, wr,
         freeze=(41.3, 'Freeze frame: the top cube is rotated about 30 deg relative to the bottom cube (visual estimate).', (282, 505, 88), 3.5))
    card([('Real trial 15', 40, True, INK, 16), ('Second stack, with automatic regrasp', 26, False, OK, 0)], 2, wr)
    clip(V2, SEG2, 'Real trial 15', 'Second stack, automatic regrasp  |  Dec 16, 2026', NOTE2, wr)
    card([('Summary', 40, True, INK, 24),
          ('Real robot: 2 autonomous stacks (trials 14 and 15) in 16 logged trials', 24, False, INK, 14),
          ('Each trial changed one module: start pose, goal conditioning, grasp height,', 20, False, DIM, 8),
          ('wrist servo, regrasp, place servo, retreat', 20, False, DIM, 30),
          ('Simulation, 150 held-out scenes (not verified on the real robot):', 22, True, WARN, 12),
          ('ACT 2.0%   |   ACT + IK 39.3%   |   + selective residual PPO 60.7%   |   scripted expert 70.7%', 21, False, INK, 30),
          ('Next: wrist-roll alignment before release, a retreat that clears the servo deadband,', 20, False, DIM, 8),
          ('and a real-robot success rate for the residual policy', 20, False, DIM, 0)], 7, wr)
    wr.release(); print(path, os.path.getsize(path) // 1024, 'KB')
