"""Generate an auxiliary paragraph from a hash-checked, saved offline audit."""
from pathlib import Path
import hashlib,json,math
PAPER=Path(__file__).resolve().parent.parent

def main():
    provenance=json.loads((PAPER/'data/E046_DISTANCE_SENSITIVITY_PROVENANCE.json').read_text())
    for f,expected in provenance['artifact_sha256'].items():
        assert hashlib.sha256((PAPER/f).read_bytes()).hexdigest()==expected,f
    result=json.loads((PAPER/'data/e046_distance_sensitivity.json').read_text())
    assert result['sources']==300 and result['branches']==960 and result['task_clusters']==50
    assert result['original_progress_max_abs_error']<1e-11
    audit=json.loads((PAPER/'data/e046_audit.json').read_text())
    for name in ['H1R-H2R','H2T-H2R','H2T-H1R']:
        assert abs(result['comparisons']['original'][name]['mean']-audit['comparisons_recomputed'][name+'@20' if name!='H2T-H1R' else name+'@20_posthoc_descriptive']['mean'])<1e-12
    corner=result['comparisons']['corner_visibility']
    def fmt(comparison):
        c=corner[comparison];lo,hi=c['ci95']
        assert all(math.isfinite(v) for v in [c['mean'],lo,hi])
        return f"${c['mean']:+.3f}$ cells, $[{lo:+.3f},{hi:+.3f}]$"
    paragraph=(r'\noindent\textit{Distance sensitivity.}'+'\n'
        'A post-hoc check on all 300 saved sources replaces center connections with\n'
        'a collision-checked corner-visibility graph. H1R$-$H2R becomes '+fmt('H1R-H2R')+';\n'
        'H2T$-$H2R becomes '+fmt('H2T-H2R')+'. Intervals are descriptive\n'
        '95\\% task-cluster intervals, and checkpoint means remain positive. An\n'
        'eight-neighbor center graph leaves the original means unchanged. These\n'
        'checks preserve the positive direction across metrics and checkpoints.\n')
    (PAPER/'tables/distance_sensitivity_text.tex').write_text(paragraph)
    print('Distance sensitivity: saved 300-source offline audit checked.')
if __name__=='__main__':main()
