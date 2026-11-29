"""Retain the supplied branch diagram and draw all estimates at 95%."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

PAPER = Path(__file__).resolve().parent.parent


def main():
    source = PAPER / 'figures/Figue3_v1.png'
    stats_path = PAPER / 'data/statistics95_v19.json'
    pin = json.loads((PAPER / 'data/STATISTICS95_PROVENANCE.json').read_text())
    assert hashlib.sha256(stats_path.read_bytes()).hexdigest() == pin['sha256']
    stats = json.loads(stats_path.read_text())['continuation_cells']
    original = Image.open(source).convert('RGB')
    # The original top panel ends at y=411; no old interval labels enter the crop.
    protocol = original.crop((0, 0, original.width, 414))
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False}):
        fig = plt.figure(figsize=(7, 3.60), facecolor='white')
        top = fig.add_axes([.005, .535, .99, .465])
        top.imshow(protocol)
        top.axis('off')
        fig.text(.025, .49, 'Twenty-step progress: paired 95% confidence intervals',
                 fontsize=9.5, weight='bold', color='#24343E')
        axis = fig.add_axes([.20, .19, .48, .26])
        specs = [('H1R-H2R@20', 'H1R − H2R', '#245A81'),
                 ('H2T-H2R@20', 'H2T − H2R', '#B55C29'),
                 ('H2PLUS_R-H2R@20_descriptive', 'H2+ − H2R', '#767676'),
                 ('H2T-H1R@20', 'H2T − H1R', '#767676')]
        for y, (key, label, color) in zip([3, 2, 1, 0], specs):
            result = stats[key]
            lo, hi = result['ci']
            axis.plot([lo, hi], [y, y], color=color, lw=1.6,
                      ls='-' if y > 1 else '--')
            axis.plot([lo, hi], [y, y], ls='', marker='|', color=color, ms=6)
            axis.plot(result['mean'], y, 'o', color=color, ms=4.5)
            axis.text(1.035, y, f'{result["mean"]:+.3f} [{lo:+.3f}, {hi:+.3f}]',
                      transform=axis.get_yaxis_transform(), va='center', fontsize=7.7)
        axis.axvline(0, color='#555555', lw=.8)
        axis.set(yticks=[3, 2, 1, 0], yticklabels=[s[1] for s in specs],
                 xlim=(-.04, .065), ylim=(-.5, 3.5),
                 xlabel='Progress difference (maze cells)')
        axis.set_xticks([-.04, -.02, 0, .02, .04, .06])
        axis.tick_params(axis='y', length=0, pad=7)
        axis.spines['left'].set_visible(False)
        axis.grid(axis='x', color='#e7e7e7', lw=.5)
        axis.set_axisbelow(True)
        fig.text(.20, .025, 'H2+: matched ten-task subset. H2T − H1R: same full panel.',
                 fontsize=7.2, color='#444444')
        for suffix in ['pdf', 'png', 'svg']:
            fig.savefig(PAPER / f'figures/continuation95.{suffix}', dpi=250)
        plt.close(fig)
    metadata = {'protocol_source': str(source.relative_to(PAPER)),
                'protocol_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'source_crop': [0, 0, original.width, 414],
                'statistics_sha256': pin['sha256'], 'confidence_level': .95,
                'outputs': {f'figures/continuation95.{suffix}': hashlib.sha256(
                    (PAPER / f'figures/continuation95.{suffix}').read_bytes()).hexdigest()
                    for suffix in ['pdf', 'png', 'svg']}}
    (PAPER / 'figures/CONTINUATION95_PROVENANCE.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
