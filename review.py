"""Build a self-contained, local side-by-side review of two runs."""
import argparse, json, html
from pathlib import Path
from compare import compare

def esc(value):
    return html.escape(str(value),quote=True)

def build(left,right):
    changes=compare(left,right)
    gate=left['mode']=='gate'
    field='correct' if gate else 'exact'
    byid={r['id']:r for r in left['rows']}
    gains=set(changes['gains'][field])
    losses=set(changes['losses'][field])
    risk={k for k,_ in changes['risks']}
    cards=[]
    for row in right['rows']:
        k=row['id']
        b=byid[k]
        status='lost' if k in losses else 'gained' if k in gains else 'pass' if row[field] else 'miss'
        def trace(item):
            if gate:
                content=[(w,v,top,gap) for w,v,top,gap in item['trace']]
                cols=['Words heard','Raw winner','Best action','Wait gap']
            else:
                content=item['trace']
                cols=['Words heard','Decided by','Choice']
            head=''.join('<th>'+s+'</th>' for s in cols)
            body=''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in r)+'</tr>' for r in content)
            return '<table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table>'
        criterion=' · '.join(row['target'])
        if not gate:criterion+=' '+json.dumps(row['expected_slots'])
        msg=' · '.join([row['source']]+row['tags']+(['similar wording in training pool'] if row['near'] else []))
        cond='new risk' if k in risk else ''
        cards.append(f"""<details class="{status}" data-risk="{int(k in risk)}" data-kind="{esc(row['source'])}">
          <summary><span class="badge">{status}</span><b>{esc(row['text'])}</b><small>{esc(k)} {cond}</small></summary>
          <div class="detail"><small>{esc(msg)}</small><p>Expected &nbsp; <code>{esc(criterion)}</code></p>
          <h3>Before &nbsp; {esc(b['pred'])} {esc(b.get('slots',''))}</h3>{trace(b)}
          <h3>After &nbsp; {esc(row['pred'])} {esc(row.get('slots',''))}</h3>{trace(row)}</div>
        </details>""")
    title='Gate decisions' if gate else 'First actions'
    description=('Raw winners include wait, handoff and none. The gap is the wait score minus the best action score. '
                 'A lower gap makes a call to the action model more likely. No actions are run.' if gate else
                 'The first selected action and its arguments are compared against the label. No actions are run.')
    label='final-word matches' if gate else 'exact matches'
    sources=sorted({r['source'] for r in right['rows']})
    options=''.join(f'<option>{esc(src)}</option>' for src in sources)
    right_ok=sum(r[field] for r in right['rows'])
    left_ok=sum(r[field] for r in left['rows'])
    n=len(cards)
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hands Free · Review</title><style>
*{box-sizing:border-box}body{background:#f6f5f0;color:#162f31;font:16px/1.5 system-ui;margin:0 auto;max-width:970px;padding:4vw 18px}
header{font:700 12px ui-monospace,monospace;color:#206357;letter-spacing:.12em}h1{font:500 clamp(34px,6vw,54px)/1 Georgia;margin:14px 0} p{max-width:720px}
nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:22px 0 12px}select,input{font:inherit;color:inherit;background:white;padding:9px;border:1px solid #a2b7ad;border-radius:6px;max-width:100%}
input{flex:1;min-width:175px}small{color:#586966}details{border-top:1px solid #cfd7cf}summary{padding:15px 0;cursor:pointer;display:flex;gap:12px;align-items:center;overflow-wrap:anywhere}summary b{font-weight:550;flex:1}
summary small{font:12px/1.5 monospace;text-align:right;max-width:25%}.badge{display:inline-block;color:#215a50;text-transform:uppercase;background:#d7eae0;width:72px;text-align:center;font:700 11px/26px monospace;letter-spacing:.08em;border-radius:5px}
.lost .badge{background:#f6cec2;color:#8b2e1c}.miss .badge{background:#f2e6c4;color:#775306}.pass .badge{background:#e5e9e5;color:#4b605c}
.detail{background:#fff;border-radius:8px;padding:16px;margin:0 0 20px;overflow:auto}table{width:100%;border-collapse:collapse;text-align:left;font:13px/1.5 monospace}th,td{border-bottom:1px solid #e2e8e3;padding:7px 10px}th{color:#32685c;background:#f0f5f1}
h3,code{font:600 14px/1.65 monospace;overflow-wrap:anywhere}h3{margin:20px 0 6px}#count{display:block;margin-bottom:10px}
</style>""" + f"""
<header>HANDS FREE &nbsp; / &nbsp; OFFLINE EVALUATION</header><h1>{title}</h1>
<strong>{left_ok} → {right_ok} of {n} {label}</strong> &nbsp; · &nbsp; {len(gains)} gained &nbsp; · &nbsp; {len(losses)} lost
<p>{description}</p><small>Gates &nbsp; {esc(left['gate'])} → {esc(right['gate'])}</small>
<nav><select id="view" aria-label="Decision filter"><option value="all">All commands</option><option value="lost" selected>Regressions</option>
<option value="gained">Improvements</option><option value="miss">Both missed</option><option value="pass">Both passed</option>
<option value="risk">New risks</option></select><select id="src" aria-label="Data source"><option value="">All sources</option>{options}</select>
<input id="q" type="search" aria-label="Search" placeholder="Search commands, tags or action IDs"></nav>
<small id="count" aria-live="polite"></small><main>{''.join(cards)}</main>""" + """
<script>
const cards=[...document.querySelectorAll('details')], mode=document.getElementById('view'), query=document.getElementById('q'), src=document.getElementById('src');
if(!cards.some(c=>c.className==='lost'))mode.value='all';
function refresh(){
  const f=mode.value, text=query.value.toLowerCase().trim();
  let n=0;
  for (const c of cards){
    c.hidden=!((f==='all'||f===c.className||(f==='risk'&&c.dataset.risk==='1'))&&(!src.value||src.value===c.dataset.kind)&&c.textContent.toLowerCase().includes(text));
    if(!c.hidden)n++;
  }
  document.getElementById('count').textContent=n+' shown. Select any row to see each word and both predictions.';
}
for(const control of [mode,query,src])control.addEventListener('input',refresh);refresh();
</script></html>"""

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('--out',type=Path,default=Path('results/review.html'))
    a=p.parse_args()
    report=build(json.loads(a.before.read_text()),json.loads(a.after.read_text()))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(report,encoding='utf-8')
    print(a.out)
