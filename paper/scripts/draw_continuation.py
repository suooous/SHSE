"""Draw frozen continuation estimates and their branch protocol; no simulation."""
import json
import hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
PAPER = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GREY, DARK = '#245A81','#B55C29','#73797E','#24343E'

def main():
    audit=json.loads((PAPER/'data/e046_audit.json').read_text())
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False}):
        fig=plt.figure(figsize=(7,4.0),facecolor='white')
        ax=fig.add_axes([.02,.58,.96,.37]); ax.set(xlim=(-4.5,20.5),ylim=(-.4,3.3));ax.axis('off')
        ax.text(-4.5,3.15,'(a) Same-state continuation protocol',weight='bold',fontsize=10.5)
        for y,name,first,tail,color in [(2.05,'H1R','One-step solve','Native refresh',BLUE),
                (1.05,'H2R','Two-step solve','Native refresh',ORANGE),
                (.05,'H2T','Shared H2 prefix','Original second request',ORANGE)]:
            ax.text(-.7,y+.32,name,ha='right',va='center',color=color,weight='bold')
            for x,label,face in [(0,first,'#EDF3F7'),(10,tail,'#F7F2EC')]:
                ax.add_patch(FancyBboxPatch((x,y),9.5,.65,boxstyle='round,pad=.02,rounding_size=.08',
                                            facecolor=face,edgecolor=color,lw=.9))
                ax.text(x+4.75,y+.325,label,ha='center',va='center',fontsize=8.3,color=DARK)
        ax.plot([9.75,9.75],[-.02,2.8],ls=':',color=GREY,lw=.7)
        ax.text(0,2.85,'0',fontsize=8);ax.text(10,2.85,'10',fontsize=8)
        ax.text(19.5,2.85,'20 physical steps',ha='right',fontsize=8)
        fig.text(.02,.50,'(b) Paired effect on twenty-step progress',weight='bold',fontsize=10.5)
        ax=fig.add_axes([.21,.13,.53,.32])
        specs=[('H1R-H2R@20','H1R − H2R',BLUE),('H2T-H2R@20','H2T − H2R',ORANGE),
               ('H2PLUS_R-H2R@20_descriptive','H2+ − H2R',GREY),
               ('H2T-H1R@20_posthoc_descriptive','H2T − H1R',GREY)]
        for y,(key,name,color) in zip([3,2,1,0],specs):
            stat=audit['comparisons_recomputed'][key];lo,hi=stat['ci'];mean=stat['mean']
            ax.plot([lo,hi],[y,y],color=color,lw=1.6,ls='-' if y>1 else '--')
            ax.plot([lo,hi],[y,y],ls='',marker='|',color=color,ms=5)
            ax.plot(mean,y,'o',color=color,ms=4.5)
            ax.text(1.04,y,f'{mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]',
                    transform=ax.get_yaxis_transform(),fontsize=7.7,color=color,va='center')
        ax.axvline(0,color=GREY,lw=.8)
        ax.set(yticks=[3,2,1,0],yticklabels=[v[1] for v in specs],xlim=(-.04,.07),ylim=(-.55,3.55),
               xlabel='Progress difference (maze cells)')
        ax.set_xticks([-.04,-.02,0,.02,.04,.06]);ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False);ax.grid(axis='x',color='#E5E9EC',lw=.6)
        ax.set_axisbelow(True)
        for suffix in ('pdf','svg','png'):
            fig.savefig(PAPER/'figures'/f'continuation_effects.{suffix}',dpi=220,bbox_inches='tight',pad_inches=.05)
        plt.close(fig)
    provenance_path = PAPER/'figures/PROVENANCE.json'
    provenance = json.loads(provenance_path.read_text())
    provenance['continuation_source_script'] = 'scripts/draw_continuation.py'
    provenance['figures']['figures/continuation_effects.pdf'] = hashlib.sha256((PAPER/'figures/continuation_effects.pdf').read_bytes()).hexdigest()
    provenance_path.write_text(json.dumps(provenance, indent=2)+'\n')
if __name__=='__main__':main()
