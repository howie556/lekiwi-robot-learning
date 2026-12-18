"""Fig. 7 for report v2: the Dec 18 real run with the residual PPO in the loop.
(a) four frames of the operator's phone video, (b) residual output from the run log, with phases.
Run: .venv_gpu/Scripts/python.exe report/make_fig7.py   (inputs are only read)"""
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
PHONE = os.environ.get('PHONE_VIDEO', 'phone_video.mp4')   # operator's phone recording
LOG = os.environ.get('RUN_LOG_DIR', 'act_gc_skills_1797561393303172700')   # logged run folder
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .5, 'savefig.dpi': 300})
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'

rows = [json.loads(l) for l in open(os.path.join(LOG, 'samples.jsonl'), encoding='utf-8')]
t = np.array([(r['timestamp_ns'] - rows[0]['timestamp_ns']) / 1e9 for r in rows])
res = np.zeros((len(rows), 5))
for i, r in enumerate(rows):
    if r['residual_log']:
        res[i, :3] = r['residual_log'][1]; res[i, 3:] = r['residual_log'][2][:2]
starts = {}
for r, tt in zip(rows, t):
    starts.setdefault(r['mode'], tt)

cap = cv2.VideoCapture(PHONE); fps = cap.get(5)
shots = [(18.4, 'grasp', .3), (23.5, 'carry (residual on)', .3), (28.6, 'place (residual on)', .3), (31.0, 'stacked', .15)]
fig = plt.figure(figsize=(7.16, 2.45))
gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=.35, wspace=.05)
for k, (s, lab, top) in enumerate(shots):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps)); ok, fr = cap.read()
    h, w = fr.shape[:2]; crop = fr[int(h * top):int(h * (top + .5)), :]            # keep the arm and the cubes
    ax = fig.add_subplot(gs[0, k]); ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); ax.axis('off')
    ax.set_title(f'({chr(97 + k)}) {s:.0f} s: {lab}', fontsize=7.5, pad=2)
ax = fig.add_subplot(gs[1, :])
ax.plot(t, res[:, 0], color=BLUE, lw=1, label='dx (mm)'); ax.plot(t, res[:, 1], color=ORANGE, lw=1, label='dy (mm)')
ax.plot(t, res[:, 2], color=AQUA, lw=1, label='dz (mm)'); ax.plot(t, res[:, 4], color=VIOLET, lw=1, ls='--', label='roll (deg)')
for m, lab in (('w_servo', 'wrist servo'), ('close', 'grasp'), ('p_align', 'carry + align'), ('p_open', 'release'), ('p_up', '      retreat')):
    if m in starts:
        ax.axvline(starts[m], color='#999', lw=.6, ls=':'); ax.text(starts[m] + .3, 2.75 if m != 'p_up' else 2.2, lab, fontsize=6.5, color='#555')
on = np.any(res != 0, axis=1)
ax.axvspan(t[on].min(), t[on].max(), color=VIOLET, alpha=.07, lw=0)
ax.set_xlim(0, t[-1]); ax.set_ylim(-2.2, 3.3); ax.set_xlabel('time since start (s)'); ax.set_ylabel('residual output')
ax.legend(ncol=2, fontsize=6.5, loc='lower right', frameon=False)
fig.savefig(os.path.join(OUT, 'fig7_real_residual.png'), bbox_inches='tight')
print('active steps', int(on.sum()), 'dy mean %.2f max %.2f' % (res[on, 1].mean(), np.abs(res[on, 1]).max()))
