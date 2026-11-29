"""Draw publication vector graphics from the v21 checked evidence bundle."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
import numpy as np

PAPER = Path(__file__).resolve().parent.parent
NOTE = PAPER / 'notes/polish_v23_20261126'
SOURCE_NOTE = PAPER / 'notes/visual_restructure_v21_20261126'
OUT = PAPER / 'figures'
BLUE, ORANGE, DARK, GREY = '#245A81', '#B55C29', '#24343E', '#737E85'
TEAL, PALE, LIGHT = '#387E74', '#EEF4F7', '#E9EDF0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
                     'svg.fonttype': 'none', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.labelsize': 10,
                     'xtick.labelsize': 9, 'ytick.labelsize': 9})
SAVED = []


def save(fig, name, pad_inches=.045):
    for ext in ['pdf', 'svg', 'png']:
        path = OUT / f'{name}.{ext}'
        fig.savefig(path, dpi=230, bbox_inches='tight', pad_inches=pad_inches)
        SAVED.append(path)
    plt.close(fig)


def arrow(ax, start, end, color=DARK, style='-', lw=1.1):
    ax.annotate('', xy=end, xytext=start,
                arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': lw,
                            'linestyle': style, 'shrinkA': 0, 'shrinkB': 0})


def box(ax, xy, w, h, text, color=BLUE, fill=PALE, fontsize=10):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle='round,pad=0.025,rounding_size=0.045',
                              facecolor=fill, edgecolor=color, linewidth=1))
    ax.text(xy[0]+w/2, xy[1]+h/2, text, ha='center', va='center',
            fontsize=fontsize, color=DARK, linespacing=1.25)


def framework():
    fig, ax = plt.subplots(figsize=(7, 2.85))
    ax.set(xlim=(0, 10), ylim=(0, 4.8)); ax.axis('off')
    ax.text(.05, 4.57, '(a) Native: plan two, execute one', color=BLUE, weight='bold', fontsize=11)
    ax.text(5.18, 4.57, '(b) SHSE: plan the next segment', color=ORANGE, weight='bold', fontsize=11)
    for left, color in [(0.08, BLUE), (5.20, ORANGE)]:
        box(ax, (left+.80, 3.53), 2.80, .58, 'Frozen L3 subgoal', color)
        arrow(ax, (left+2.2, 3.50), (left+2.2, 3.19), color)
        if left < 1:
            box(ax, (left, 2.05), 4.42, 1.1,
                'L2 search: two macro-actions\n'+r'$z_t^{(2)}\ \rightarrow\ \hat z_{t+1}^{(2)}\ \rightarrow\ \hat z_{t+2}^{(2)}$'+'\nOrdinary L3 projection (stride 2)', color, fontsize=10)
        else:
            box(ax, (left, 2.05), 4.42, 1.1,
                'L2 search: one macro-action\n'+r'$z_t^{(2)}\ \rightarrow\ \hat z_{t+1}^{(2)}$'+'\nDense L3 endpoint cost (stride 1)', color, '#FCF2EB', fontsize=10)
        arrow(ax, (left+2.2, 2.02), (left+2.2, 1.63), color)
        ax.text(left+2.2, 1.84, 'First predicted state + macro-action', ha='center', fontsize=8.8, color=GREY, bbox={'facecolor':'white','edgecolor':'none','pad':.2})
        box(ax, (left+.42, .88), 3.58, .69, 'Unchanged L1 solve + action cache\n10 physical steps before replanning', color, '#F6F7F8', 9.2)
        arrow(ax, (left+2.2, .85), (left+2.2, .65), color)
    ax.text(5, .22, 'Current observation initializes each solve  •  All model weights frozen',
            ha='center', va='center', fontsize=9.3, color=GREY)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(fig, 'framework_v21', pad_inches=.08)


def projection_timing():
    fig = plt.figure(figsize=(7, 2.85))
    a = fig.add_axes([0, .08, .48, .84]); a.axis('off'); a.set(xlim=(0, 4.7), ylim=(0, 4))
    a.text(.0, 3.88, '(a) Keep the one-step endpoint visible', weight='bold', fontsize=10.4)
    for x, label in [(1.0, r'$z_t^{(2)}$'), (2.35, r'$\hat z_{t+1}^{(2)}$'), (3.8, r'$\hat z_{t+2}^{(2)}$')]:
        a.text(x, 3.35, label, ha='center', va='center', fontsize=12, color=DARK if x < 3 else GREY)
    a.text(.0, 2.48, 'Native\nstride 2', va='center', fontsize=9, color=BLUE)
    a.text(.0, 1.28, 'SHSE\nstride 1', va='center', fontsize=9, color=ORANGE)
    a.plot([1,3.8], [2.48,2.48], color=BLUE, lw=1.4)
    a.scatter([1,3.8], [2.48]*2, color=BLUE, s=28, zorder=3)
    a.scatter([2.35], [2.48], marker='x', color=GREY, s=50, zorder=4)
    a.plot([1,2.35], [1.28,1.28], color=ORANGE, lw=1.6)
    a.scatter([1,2.35], [1.28]*2, color=ORANGE, s=30, zorder=4)
    for x in [1,2.35]:
        arrow(a, (x,3.08), (x,2.72), BLUE, '--')
        arrow(a, (x,2.16), (x,1.52), ORANGE)
    a.text(2.45, 2.01, 'Not sampled', ha='center', fontsize=8.6, color=GREY)
    a.text(2.38, .84, r'$E_3(\hat z_{t+1}^{(2)})\ \leftrightarrow\ g_t^{(3)}$', ha='center', fontsize=11.2, color=ORANGE)
    a.text(2.35, .33, 'Reuse frozen '+r'$E_3$'+'; no padding or new weights', ha='center', fontsize=8.4, color=GREY)
    b = fig.add_axes([.53, .08, .47, .84]); b.axis('off'); b.set(xlim=(-.35,3.32), ylim=(0,4))
    b.text(-.35, 3.88, '(b) Target time and execution window', weight='bold', fontsize=10.4)
    for x, label in [(0,r'$t_0$'), (1,r'$t_0+10$'),(2,r'$t_0+20$'),(3,r'$t_0+30$')]:
        b.plot([x,x], [.7,3.25], color=LIGHT, lw=.9, zorder=0)
        b.text(x,3.41,label,ha='center',fontsize=9.3)
    b.add_patch(Rectangle((0,2.85),1,.28,fc='#C5CFD6',ec='none'))
    b.add_patch(Rectangle((1,2.85),1,.28,fc=ORANGE,ec='none',alpha=.8))
    b.text(.5,2.58,'Native prefix',ha='center',fontsize=8.4,color=GREY)
    b.text(1.5,2.58,'SHSE segment',ha='center',fontsize=8.4,color=ORANGE)
    arrow(b,(0,1.94),(2,1.94),BLUE)
    b.plot(2,1.94,'o',color=BLUE,ms=4)
    b.text(.0,2.13,'Persistent: stored target',fontsize=9.3,color=BLUE)
    arrow(b,(1,1.14),(3,1.14),ORANGE)
    b.plot(3,1.14,'o',color=ORANGE,ms=4)
    b.text(.0,1.40,'Refreshed: new target at midpoint',fontsize=9.0,color=ORANGE, bbox={'facecolor':'white','edgecolor':'none','pad':.2})
    b.plot([2,2],[.68,3.17],ls='--',lw=1,color=DARK)
    b.text(1.98,.40,'Both execute to '+r'$D=t_0+20$',ha='center',fontsize=8.4,color=DARK)
    b.text(1.49,.08,'Target arrows show nominal prediction times',ha='center',fontsize=8.0,color=GREY)
    save(fig, 'projection_timing_v21')


def main_results(e):
    fig = plt.figure(figsize=(7.0,2.8))
    a=fig.add_axes([.075,.24,.37,.60]); b=fig.add_axes([.65,.24,.325,.60])
    fig.text(.015,.96,'(a) Success across environments',weight='bold',fontsize=10.5)
    fig.text(.505,.96,'(b) Paired rescues and losses',weight='bold',fontsize=10.5)
    colors={'B':GREY,'FIXED':BLUE,'N1':ORANGE}
    names={'B':'Native','FIXED':'SHSE-P','N1':'SHSE-R'}
    for j,arm in enumerate(['B','FIXED','N1']):
        rows=[r for r in e['main'] if r['arm']==arm]
        xpos=np.arange(3)+(j-1)*.24
        a.bar(xpos,[r['rate'] for r in rows],width=.21,color=colors[arm],alpha=.62,label=names[arm],zorder=2)
        for i,row in enumerate(rows):
            for k,(count,marker) in enumerate(zip(row['counts'],['o','s','D'])):
                a.scatter(xpos[i]+(k-1)*.045,100*count/50,marker=marker,s=15,
                          edgecolors=DARK,facecolors='white',lw=.6,zorder=4)
    a.set(xticks=range(3),xticklabels=['AntMaze','FourRoom','Push-T'],ylim=(0,108),ylabel='Success (%)')
    a.set_yticks([0,25,50,75,100]); a.grid(axis='y',lw=.5,color=LIGHT); a.set_axisbelow(True)
    markers=[Line2D([],[],marker=m,linestyle='',color=DARK,mfc='white',ms=4,label=str(seed)) for m,seed in zip(['o','s','D'],[42,43,44])]
    a.legend(handles=markers,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,
             fontsize=8,title='Fixed checkpoints (50 tasks each)',title_fontsize=8,
             handletextpad=.2,columnspacing=.9)
    # Put the method color key above the panels independently of checkpoint legend.
    fig.legend(handles=[Patch(fc=colors[k],alpha=.62,label=names[k]) for k in colors],
               loc='upper left',bbox_to_anchor=(.038,.925),ncol=3,frameon=False,
               fontsize=8,handlelength=1,columnspacing=.9)
    pairs=[r for r in e['main'] if r['arm']!='B']
    for y,row in enumerate(pairs):
        b.barh(y,-row['loss'],color='#A6AFB4',height=.57)
        b.barh(y,row['rescue'],color=TEAL,height=.57)
        small=row['loss']<=3
        b.text(-row['loss']-1 if small else -row['loss']/2,y,str(row['loss']),
               va='center',ha='right' if small else 'center',fontsize=9,color=DARK if small else 'white')
        b.text(row['rescue']/2,y,str(row['rescue']),va='center',ha='center',fontsize=8.5,color='white' if row['rescue']>3 else DARK)
    b.axvline(0,color=DARK,lw=.8)
    b.set(yticks=range(6),yticklabels=[r['env']+' '+('P' if r['arm']=='FIXED' else 'R') for r in pairs],
          xlim=(-21,27),ylim=(5.7,-.7),xlabel='Matched outcomes')
    b.set_xticks([-20,-10,0,10,20]);b.set_xticklabels(['20','10','0','10','20'])
    b.tick_params(axis='y',length=0,labelsize=8,pad=3); b.spines['left'].set_visible(False)
    b.text(.05,1.06,'Loss',transform=b.transAxes,fontsize=8,color=GREY)
    b.text(.54,1.06,'Rescue',transform=b.transAxes,fontsize=8,color=TEAL)
    save(fig,'main_results_v21')


def ablation_results(e):
    fig=plt.figure(figsize=(7,3.2))
    a=fig.add_axes([.075,.22,.34,.64]); b=fig.add_axes([.70,.22,.255,.64])
    fig.text(.015,.96,'(a) Horizon / projection × target policy',fontsize=10.3,weight='bold',va='top')
    fig.text(.49,.96,'(b) Paired effects of alternatives',fontsize=10.3,weight='bold',va='top')
    lookup={r['arm']:r for r in e['ablations']}
    for arms,label,color in [(['N2','O2'],'Long / ordinary',BLUE),(['N1','FIXED'],'Short / dense',ORANGE)]:
        ys=[lookup[k]['rate'] for k in arms]
        a.plot([0,1],ys,'o-',color=color,lw=1.7,ms=5,label=label)
        for x,y in enumerate(ys):
            a.annotate(f'{y:.2f}',(x,y),xytext=(0,8 if color==ORANGE else -15),textcoords='offset points',ha='center',fontsize=9,color=color)
    a.axhline(74,color=GREY,ls='--',lw=.9,label='Native (74.00)')
    a.set(xlim=(-.22,1.22),ylim=(62,83),xticks=[0,1],xticklabels=['Refresh','Persist'],ylabel='AntMaze success (%)')
    a.legend(loc='lower left',frameon=False,fontsize=8,handlelength=1.5)
    a.set_yticks([65,70,75,80]);a.grid(axis='y',color=LIGHT,lw=.5);a.set_axisbelow(True)
    # Display CIs on the contrast scale, never on absolute success percentages.
    arms=['A1','A2','FEEDBACK','R1','P1']
    for y,arm in enumerate(arms):
        row=lookup[arm];lo,hi=row['ci'];color=BLUE if y<2 else ORANGE
        b.plot([lo,hi],[y,y],color=color,lw=1.5)
        b.plot([lo,hi],[y,y],ls='',marker='|',color=color,ms=5)
        b.plot(row['mean'],y,'o',color=color,ms=4)
        ref='R' if y<2 else 'P'
        b.text(-.07,y,row['label']+'\n'+f"{row['rate']:.2f}% · ref SHSE-{ref}",
               transform=b.get_yaxis_transform(),va='center',ha='right',fontsize=8.8,linespacing=1.3)
    b.axvline(0,color=GREY,lw=.9,ls='--'); b.spines['left'].set_visible(False)
    b.set(xlim=(-58,7),ylim=(4.65,-.75),yticks=[],xlabel=r'Variant $-$ reference (pp)')
    b.set_xticks([-50,-25,0]);b.grid(axis='x',color=LIGHT,lw=.5);b.set_axisbelow(True)
    save(fig,'ablation_results_v21',pad_inches=.08)


def execution_diagnostics(e):
    # Draw saved maps and original observations without regenerating legacy assets.
    case_pin=json.loads((PAPER/'data/CASE_PROVENANCE.json').read_text())
    frame_pin=json.loads((PAPER/'data/CASE_FRAMES_PROVENANCE.json').read_text())
    for filename,pin in [('case_trajectories.npz',case_pin),('case_frames.npz',frame_pin)]:
        assert hashlib.sha256((PAPER/'data'/filename).read_bytes()).hexdigest()==pin['snapshot_sha256']
    data=np.load(PAPER/'data/case_trajectories.npz')
    frames=np.load(PAPER/'data/case_frames.npz')
    meta=json.loads((PAPER/'data/CASE_FRAMES_PROVENANCE.json').read_text())
    frame_lookup={r['key']:r for r in meta['frames']}
    sel=json.loads((OUT/'CASE_FRAME_SELECTION.json').read_text())
    assert hashlib.sha256((PAPER/sel['image']).read_bytes()).hexdigest()==sel['image_sha256']
    geo=json.loads((OUT/'MAZE_GEOMETRY.json').read_text())
    goal,start=data['rescue_goal'],data['rescue_start'];unit=geo['maze_unit']
    assert np.array_equal(data['rescue_B_xy'][:11],data['rescue_FIXED_xy'][:11])
    shown=np.concatenate([data[f'rescue_{arm}_xy'] for arm in ['B','FIXED']]+[goal[None]])
    lo,hi=shown.min(0),shown.max(0);center=(lo+hi)/2;half=(hi-lo).max()/2+.55*unit
    interventions=json.loads((SOURCE_NOTE/'CASE_INTERVENTIONS.json').read_text())
    fig=plt.figure(figsize=(7,4.0))
    for col,(arm,color,title) in enumerate([('B',BLUE,'(a) H-JEPA: failure at 350'),('FIXED',ORANGE,'(b) SHSE-P: success at 222')]):
        left=.015+.325*col
        fig.text(left,.97,title,fontsize=9.4,weight='bold',color=color)
        ax=fig.add_axes([left+.025,.43,.272,.48])
        for i,j in np.argwhere(np.asarray(geo['maze_map'])==1):
            ax.add_patch(Rectangle((j*unit-geo['offset_x']-unit/2,i*unit-geo['offset_y']-unit/2),unit,unit,fc=LIGHT,ec='white',lw=.6))
        xy=data[f'rescue_{arm}_xy']
        ax.plot(xy[:,0],xy[:,1],color=color,lw=1.5,ls='--' if arm=='B' else '-',zorder=3)
        ax.scatter(*start,facecolors='white',edgecolors=DARK,s=23,zorder=6)
        ax.scatter(*goal,marker='*',color=DARK,s=70,zorder=6)
        ax.plot(*xy[-1],marker='s',ms=4,color=color,zorder=6)
        if arm=='FIXED':
            times=[t for t in interventions['physical_steps'] if 10<t<len(xy)]
            ax.scatter(xy[times,0],xy[times,1],s=14,facecolors='white',edgecolors=color,linewidths=.85,zorder=5)
        ax.scatter(*xy[10],marker='D',facecolors='white',edgecolors=DARK,s=28,zorder=7)
        ax.annotate('t = 10',xy[10],xytext=(5,-12),textcoords='offset points',fontsize=8,color=DARK)
        ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),aspect='equal',xticks=[],yticks=[])
        for sp in ax.spines.values():sp.set_visible(False)
        for k in range(3):
            key=f'rescue_{arm}_{k}'
            f=fig.add_axes([left+k*.104,.18,.097,.19])
            frame=plt.imread(PAPER/sel['image']) if key==sel['frame_key'] else frames[key]
            step=sel['physical_step'] if key==sel['frame_key'] else frame_lookup[key]['physical_step']
            f.imshow(frame,interpolation='nearest');f.set(xticks=[],yticks=[])
            for sp in f.spines.values():sp.set_color(color);sp.set_linewidth(.7)
            f.set_title(f't = {step}',fontsize=7.5,pad=3,color=GREY)
    fig.text(.69,.97,'(c) Tracking vs. outcome',weight='bold',fontsize=9.4)
    ax=fig.add_axes([.735,.40,.24,.45])
    for delta,label,color,marker in [(1,'Rescue (19)',TEAL,'o'),(-1,'Loss (12)',ORANGE,'x')]:
        rows=[r for r in e['tracking'] if int(r['delta'])==delta]
        x=[r['native_error'] for r in rows];y=[r['shse_error'] for r in rows]
        assert all(v>0 for v in x+y)
        ax.scatter(x,y,c=color,marker=marker,s=20,linewidths=.9,label=label,zorder=3)
    vals=[r[k] for r in e['tracking'] for k in ['native_error','shse_error']]
    bounds=(min(vals)*.65,max(vals)*1.5)
    ax.plot(bounds,bounds,color=GREY,lw=.9,ls='--')
    ax.set(xscale='log',yscale='log',xlim=bounds,ylim=bounds,xlabel='Native L3 MSE',ylabel='SHSE-P L3 MSE')
    ax.xaxis.label.set_size(8.5);ax.yaxis.label.set_size(8.5);ax.tick_params(labelsize=7)
    ax.legend(loc='lower right',bbox_to_anchor=(1.05,-.51),frameon=False,fontsize=8,handletextpad=.2)
    save(fig,'execution_diagnostics_v21')


def main():
    from prepare_visual_restructure import main as prepare
    prepare()
    e=json.loads((NOTE/'PLOT_EVIDENCE.json').read_text())
    framework();projection_timing();main_results(e);ablation_results(e);execution_diagnostics(e)
    record={'source_script':'scripts/draw_visual_restructure.py',
            'evidence_sha256':hashlib.sha256((NOTE/'PLOT_EVIDENCE.json').read_bytes()).hexdigest(),
            'case_inputs_sha256':{str(p.relative_to(PAPER)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [PAPER/'data/case_trajectories.npz',PAPER/'data/case_frames.npz',
                          OUT/'MAZE_GEOMETRY.json',OUT/'CASE_FRAME_SELECTION.json',
                          SOURCE_NOTE/'CASE_INTERVENTIONS.json']},
            'palette':{'native_or_long':BLUE,'shse_or_short':ORANGE,'rescue':TEAL,'loss':GREY},
            'outputs':{str(p.relative_to(PAPER)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SAVED},
            'scope':'Saved data only. All tracking-stratum cases shown. No extra rollout, model forward or simulator rendering.'}
    (OUT/'VISUAL_RESTRUCTURE_PROVENANCE.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Wrote five vector figures (PDF/SVG/PNG); existing continuation figure retained.')


if __name__=='__main__':
    main()
