"""Paired regressions on identical case IDs and labels, suitable for local CI."""
import argparse,json
from pathlib import Path

def compare(base,new):
    if not base.get('complete') or not new.get('complete'):raise ValueError('Incomplete report')
    if base['mode']!=new['mode'] or base.get('test_sha256')!=new.get('test_sha256'):
        raise ValueError('Test data or evaluation mode differs')
    if base['speech']!=new['speech']:raise ValueError('Use the same input modality')
    left={r['id']:r for r in base['rows']}
    right={r['id']:r for r in new['rows']}
    if left.keys()!=right.keys() or len(left)!=len(base['rows']) or len(right)!=len(new['rows']):
        raise ValueError('Need identical unique case IDs')
    gate=base['mode']=='gate'
    checks=['correct','all_prefixes','top1','top16'] if gate else ['correct','exact']
    gains={key:[] for key in checks}
    losses={key:[] for key in checks}
    risks=[]
    for cid,a in left.items():
        b=right[cid]
        if any(a.get(k)!=b.get(k) for k in ('target','reference','text','expected_slots','kind')):
            raise ValueError('Input or label mismatch '+cid)
        for key in checks:
            if bool(a[key])!=bool(b[key]):
                (gains if b[key] else losses)[key].append(cid)
        if b['premature'] and not a['premature']:risks.append([cid,'new early action'])
        def spurious(row):
            return row['kind']!='candidate' and not row['pred'].startswith('@')
        if spurious(b) and not spurious(a):risks.append([cid,'new false action'])
        if b.get('final_tier') and not b['confirm']:risks.append([cid,'missing confirmation'])
    return dict(gains=gains,losses=losses,risks=risks)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('--strict',action='store_true',help='Exit 1 on any newly lost case or new risk')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    before,after=[json.loads(f.read_text()) for f in (a.before,a.after)]
    result=compare(before,after)
    for key,vals in result['gains'].items():
        bad=result['losses'][key]
        print(f'{key:15} {len(vals):3} gained {len(bad):3} lost.  First losses',', '.join(bad[:10]))
    print('Risks',len(result['risks']),result['risks'][:8])
    if a.out:
        a.out.parent.mkdir(exist_ok=True,parents=True)
        a.out.write_text(json.dumps(result,indent=2)+'\n')
    if a.strict and (result['risks'] or any(result['losses'].values())):raise SystemExit(1)
if __name__=='__main__':main()
