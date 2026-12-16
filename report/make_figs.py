"""Figures for the extra-credit IEEE report. Run: CUDA_VISIBLE_DEVICES=-1 .venv_gpu/Scripts/python.exe report/make_figs.py"""
import json, os, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image

OUT = os.path.join(os.path.dirname(__file__), 'figs')
os.makedirs(OUT, exist_ok=True)
T14 = 'D:/RL-Practice/so101_real_datasets/act_gc_skills_20261216/act_gc_skills_1797378512652739100'
S = [json.loads(l) for l in open(T14 + '/samples.jsonl')]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555',
                     'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .5, 'savefig.dpi': 300})
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GREEN = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#ec4647', '#008a17'
INK, INK2 = '#222222', '#666666'
ARMS = [('A  ACT only', BLUE), ('B  ACT + IK skills', ORANGE), ('C  B + selective PPO', AQUA), ('D  V8 scripted expert', YELLOW)]
t = np.array([(s['timestamp_ns'] - S[0]['timestamp_ns']) * 1e-9 for s in S])

# ---------------------------------------------------------------- Fig 1: system architecture
def box(ax, x, y, w, h, txt, fc, ec, fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.02', fc=fc, ec=ec, lw=.9))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=INK, weight='bold' if bold else 'normal', linespacing=1.15)

def arrow(ax, p, q, c='#444', ls='-', rad=0.):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, color=c, lw=.9, ls=ls, connectionstyle=f'arc3,rad={rad}'))

fig, ax = plt.subplots(figsize=(7.16, 2.05)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
box(ax, .005, .66, .13, .26, 'Front RGB\n+ wrist RGB\n(2 cameras)', '#eef4fc', BLUE)
box(ax, .005, .36, .13, .22, '6 joint\nencoders', '#eef4fc', BLUE)
box(ax, .005, .06, .13, .22, 'ArUco cube\nlocator (t=0)', '#eef4fc', BLUE)
box(ax, .19, .56, .17, .36, 'ACT policy\n(transformer, chunk 50)\nlearned from real\nteleop + sim demos', '#fff3ea', ORANGE, bold=False)
box(ax, .41, .56, .19, .36, 'Phase gate\napproach / grasp / lift\ncarry / place / release\n/ retreat', '#f4f4f4', '#777')
box(ax, .41, .08, .19, .36, 'IK skills (DLS)\nhover-dwell-descend\nwrist visual servo\nregrasp, slow retreat', '#fff3ea', ORANGE)
box(ax, .65, .08, .17, .36, 'Selective residual\nPPO: 2-D offset of\nIK target, active only\nin hover window', '#e6f8f4', AQUA)
box(ax, .65, .56, .17, .36, 'Safety layer\n60 deg/s clip, joint\nlimits, wheel check,\nGPU/serial locks', '#f4f4f4', '#777')
box(ax, .865, .30, .13, .40, 'SO-101 arm\non LeKiwi\n(real or\nMuJoCo)', '#eeeeee', '#444', bold=True)
arrow(ax, (.135, .79), (.19, .76)); arrow(ax, (.135, .47), (.19, .66)); arrow(ax, (.135, .17), (.41, .22))
arrow(ax, (.36, .74), (.41, .74)); ax.text(.385, .80, 'a$_{ACT}$', ha='center', fontsize=6.5, color=INK2)
arrow(ax, (.505, .56), (.505, .44)); ax.text(.515, .50, 'skill trigger', fontsize=6.5, color=INK2)
arrow(ax, (.6, .26), (.65, .26)); ax.text(.625, .31, 'target', ha='center', fontsize=6.5, color=INK2)
arrow(ax, (.735, .44), (.735, .56)); ax.text(.745, .50, 'q$^*$', fontsize=6.5, color=INK2)
arrow(ax, (.6, .80), (.65, .80)); arrow(ax, (.82, .74), (.865, .62))
arrow(ax, (.865, .38), (.82, .30), c=AQUA, ls='--'); ax.text(.83, .20, 'wrist ArUco\noffset (sensor)', fontsize=6, color=INK2, ha='left')
fig.savefig(f'{OUT}/fig1_system.png', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig 2: SO-101 kinematic chain from real joint logs
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
import mujoco
from stage08.stack_env import StackEnv
env = StackEnv(); env.reset(seed=810005); m = env.model
b0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'so101/base')
names = ['so101/shoulder', 'so101/upper_arm', 'so101/lower_arm', 'so101/wrist', 'so101/gripper']
def chain(q):
    p = env.fk(np.asarray(q, float)); d = env.fk_data; R = d.xmat[b0].reshape(3, 3); o = d.xpos[b0]
    pts = [np.zeros(3)] + [R.T @ (d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)] - o) for n in names] + [R.T @ (p - o)]
    return np.array(pts) * 1000
off = np.array(S[144]['ee_fk_mm']) - chain(S[144]['follower_state'])[-1]   # base frame -> logged task frame
POSES = [(144, 'hover + wrist servo', BLUE), (299, 'grasp (jaw closes)', ORANGE), (504, 'release on target', AQUA)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={'width_ratios': [1.45, 1]})
pan = None
for f, lab, c in POSES:
    P = chain(S[f]['follower_state']) + off
    if pan is None: pan = P[1, :2].copy()
    r = np.hypot(P[:, 0] - pan[0], P[:, 1] - pan[1]); r[0] = 0; z = P[:, 2]
    a1.plot(r, z, '-', color=c, lw=2.2, solid_capstyle='round', zorder=3, label=f'{lab} (frame {f})')
    a1.scatter(r[1:-1], z[1:-1], s=26, fc='white', ec=c, lw=1.4, zorder=4)
    a1.scatter(r[-1], z[-1], s=34, marker='D', fc=c, ec='white', lw=.8, zorder=5)
Pf = chain(S[299]['follower_state']) + off; rf = np.hypot(Pf[:, 0] - pan[0], Pf[:, 1] - pan[1]); rf[0] = 0
for k, lab in zip(range(1, 6), ['$\\theta_1$ pan', '$\\theta_2$ shoulder lift', '$\\theta_3$ elbow flex', '$\\theta_4$ wrist flex', '$\\theta_5$ wrist roll']):
    a1.annotate(lab, (rf[k], Pf[k, 2]), xytext={1: (6, -16), 2: (8, -12), 3: (22, 26), 4: (8, 6), 5: (8, -10)}[k], textcoords='offset points', fontsize=6.5, color=INK2, arrowprops=dict(arrowstyle='-', color='#aaa', lw=.5) if k == 3 else None)
a1.add_patch(Rectangle((rf[-1] - 15, 0 - 15), 30, 30, fc='#f2d8c9', ec=ORANGE, lw=.8, zorder=1))
a1.axhline(-15, color='#999', lw=.8); a1.text(5, -27, 'table', fontsize=6.5, color=INK2)
a1.set_xlabel('radial distance from pan axis (mm)'); a1.set_ylabel('height z (mm)')
a1.set_aspect('equal'); a1.set_xlim(-20, 440); a1.set_ylim(-40, 335)
a1.legend(loc='upper right', fontsize=6, frameon=False, handlelength=1.5)
a1.set_title('(a) Side view, FK of logged encoders, real trial 14', fontsize=7.5)
a1.text(262, 62, r'$\Delta q=J^{\top}(JJ^{\top}+\lambda I)^{-1}e$' + '\n' + r'$e=[\,p^*-p(q);\ w(\hat z^*-\hat z(q))\,]$, $\lambda=10^{-4}$',
        fontsize=6.5, color=INK, va='top', bbox=dict(fc='white', ec='#ccc', lw=.5, boxstyle='round,pad=0.3'))
# (b) top view of ee path, coloured by phase
ee = np.array([s['ee_fk_mm'] for s in S]); mode = [s['mode'] for s in S]
seg = [('approach', 0, 144, '#9c9c9c'), ('servo+grasp', 144, 333, ORANGE), ('lift+carry', 333, 488, BLUE), ('place+release', 488, 531, AQUA), ('retreat (stalled)', 531, len(S), VIOLET)]
for lab, i0, i1, c in seg:
    a2.plot(ee[i0:i1 + 1, 1], ee[i0:i1 + 1, 0], color=c, lw=2, label=lab, solid_capstyle='round')
ep = json.load(open(T14 + '/episode.json'))
for key, lab, c in [('source_t0_mm', 'source cube', ORANGE), ('target_t0_mm', 'target cube', AQUA)]:
    x, y = ep[key][0], ep[key][1]
    a2.add_patch(Rectangle((y - 15, x - 15), 30, 30, fc='none', ec=c, lw=1, ls='--'))
    a2.text(y, x + 19, lab, ha='center', fontsize=6.5, color=INK2)
a2.scatter(ee[0, 1], ee[0, 0], s=20, c=INK, zorder=5); a2.text(ee[0, 1] + 4, ee[0, 0] - 4, 'start', fontsize=6.5, color=INK2)
a2.set_xlabel('y (mm)'); a2.set_ylabel('x, forward (mm)'); a2.invert_xaxis(); a2.set_aspect('equal')
a2.legend(loc='lower left', fontsize=6, frameon=False, ncol=1)
a2.set_title('(b) Top view, end-effector path', fontsize=7.5)
fig.tight_layout(w_pad=1.0); fig.savefig(f'{OUT}/fig2_kinematics.png', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: real photos, trial 14
FR = [(60, 'approach (ACT)'), (200, 'wrist servo'), (310, 'grasp'), (420, 'carry'), (505, 'release'), (831, 'stacked')]
fig, axs = plt.subplots(2, 6, figsize=(7.16, 1.85))
for j, (f, lab) in enumerate(FR):
    for i, cam in enumerate(['front', 'wrist']):
        im = Image.open(f'{T14}/{cam}/{f:06d}.jpg'); axs[i, j].imshow(im); axs[i, j].axis('off')
    axs[0, j].set_title(f'{lab}\nt = {t[f]:.1f} s', fontsize=6.5)
axs[0, 0].text(-12, 120, 'front', rotation=90, fontsize=7, va='center', ha='right')
axs[1, 0].text(-12, 120, 'wrist', rotation=90, fontsize=7, va='center', ha='right')
fig.subplots_adjust(wspace=.03, hspace=.04); fig.savefig(f'{OUT}/fig3_real_frames.png', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: real trial-14 time series
fig, axs = plt.subplots(3, 1, figsize=(3.5, 2.45), sharex=True)
cmd = np.array([s['sent_action'] for s in S]); meas = np.array([s['follower_state'] for s in S])
for lab, i0, i1, c in seg:
    for a in axs: a.axvspan(t[i0], t[min(i1, len(S) - 1)], color=c, alpha=.09, lw=0)
for k, (lab, c) in enumerate([('x', BLUE), ('y', ORANGE), ('z', AQUA)]):
    axs[0].plot(t, ee[:, k], color=c, lw=1.4, label=lab)
axs[0].set_ylabel('EE (mm)'); axs[0].legend(ncol=3, fontsize=6, frameon=False, loc='center right', bbox_to_anchor=(1, .42))
axs[1].plot(t, cmd[:, 1], color=BLUE, lw=1.2, label='commanded'); axs[1].plot(t, meas[:, 1], color=ORANGE, lw=1.2, ls='--', label='measured')
axs[1].set_ylabel('lift (deg)'); axs[1].legend(fontsize=6, frameon=False, loc='lower right')
axs[2].plot(t, cmd[:, 5], color=BLUE, lw=1.2); axs[2].plot(t, meas[:, 5], color=ORANGE, lw=1.2, ls='--')
axs[2].set_ylabel('grip (%)'); axs[2].set_xlabel('time (s)')
for lab, i0, i1, c in seg:
    axs[0].text((t[i0] + t[min(i1, len(S) - 1)]) / 2, 1.03, lab.replace('+', '+\n').replace(' (', '\n('), ha='center', va='bottom', fontsize=5.2, color=INK2, transform=matplotlib.transforms.blended_transform_factory(axs[0].transData, axs[0].transAxes))
axs[0].set_ylim(-120, 400)
fig.align_ylabels(axs); fig.tight_layout(h_pad=.3); fig.savefig(f'{OUT}/fig4_real_timeseries.png', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: real-trial progression
LV = ['no contact', 'reached cube', 'grasped + lifted', 'carried + released', 'on target, unstable', 'stacked']
TR = [(1, 0, 'folded start pose'), (2, 0, 'ACT drifts to target'), (3, 1, 'jaw hits cube top'), (4, 1, 'hits floor'),
      (5, 2, 'carry jitter'), (6, 3, 'open-loop place miss'), (7, 0, 'base shift, far reach'), (8, 4, 'slips off'),
      (9, 1, 'rotated cube: empty'), (10, 1, 'empty, regrasp bug'), (11, 1, 'roll oscillation'), (12, 3, 'place servo axes'),
      (13, 4, 'dragged on retreat'), (14, 5, 'stacked (retreat stalled)'), (15, 5, 'stacked after regrasp'), ('15b', 3, 'serial write timeout')]
fig, ax = plt.subplots(figsize=(7.16, 1.55))
xs = np.arange(len(TR)); ys = [r[1] for r in TR]
ax.plot(xs, ys, color='#bbbbbb', lw=1, zorder=1)
ax.scatter(xs, ys, s=[60 if y == 5 else 34 for y in ys], c=[GREEN if y == 5 else BLUE for y in ys], ec='white', lw=1, zorder=3)
for x, (n, y, why) in zip(xs, TR):
    ax.text(x, y + .3, why, rotation=90, fontsize=5.6, color=INK2, ha='center', va='bottom')
FIX = {2: 'raise start pose', 4: '+wrist servo', 8: '+relative place', 9: '+roll servo, regrasp', 13: '+slow retreat'}
ax.set_xticks(xs, [f'T{r[0]}' for r in TR], fontsize=6.5); ax.set_yticks(range(6), LV, fontsize=6.5)
ax.set_ylim(-.4, 9.6); ax.set_xlim(-.5, len(TR) + .6); ax.grid(axis='x', visible=False)
ax.set_ylabel('furthest stage'); ax.set_xlabel('real trial (Dec 16, 2026), each changes one module of the pipeline')
fig.savefig(f'{OUT}/fig5_real_trials.png', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: simulation results (150 held-out scenes)
ST = ['grasp', 'lift', 'place', 'release', 'retreat\n= success']
V = {'A': [66.0, 46.7, 6.7, 4.0, 2.0], 'B': [97.3, 87.3, 44.0, 39.3, 39.3], 'C': [96.0, 88.0, 63.3, 61.3, 60.7], 'D': [96.7, 87.3, 79.3, 73.3, 70.7]}
WINS = {'A': 3, 'B': 59, 'C': 91, 'D': 106}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 1.85), gridspec_kw={'width_ratios': [1.6, 1]})
for (lab, c), k in zip(ARMS, 'ABCD'):
    a1.plot(range(5), V[k], '-o', color=c, lw=2, ms=4.5, mec='white', mew=.8, label=lab)
    a1.text(4.1, V[k][-1], f'{V[k][-1]:.1f}%', va='center', fontsize=6.5, color=INK)
a1.set_xticks(range(5), ST); a1.set_ylabel('episodes reaching stage (%)'); a1.set_ylim(0, 103); a1.set_xlim(-.2, 4.7)
a1.legend(fontsize=6, frameon=False, loc='lower left'); a1.set_title('(a) Stage funnel, n = 150 per arm, same scenes', fontsize=7.5)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * c, 100 * h
for i, ((lab, c), k) in enumerate(zip(ARMS, 'ABCD')):
    ctr, h = wilson(WINS[k], 150); val = 100 * WINS[k] / 150
    a2.bar(i, val, width=.62, color=c, ec='white', lw=1); a2.errorbar(i, ctr, yerr=h, color=INK, lw=.9, capsize=2.5)
    a2.text(i, ctr + h + 2, f'{WINS[k]}/150', ha='center', fontsize=6.5, color=INK)
a2.set_xticks(range(4), ['A', 'B', 'C', 'D']); a2.set_ylabel('full-stack success (%)'); a2.set_ylim(0, 92); a2.grid(axis='x', visible=False)
a2.set_title('(b) Success, Wilson 95% CI', fontsize=7.5)
a2.annotate('', xy=(1.72, 64), xytext=(1.05, 50), arrowprops=dict(arrowstyle='->', color=INK2, lw=.8, connectionstyle='arc3,rad=-.3'))
a2.text(-.35, 80, '+21.3 pp (C vs B)\nMcNemar p = 3.3e-6', fontsize=6, color=INK2)
fig.tight_layout(w_pad=1.2); fig.savefig(f'{OUT}/fig6_sim_results.png', bbox_inches='tight'); plt.close(fig)
print('ok', sorted(os.listdir(OUT)))
