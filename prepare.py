"""Prepare LoRA training moments using batched gate inference and upstream selection."""
from pathlib import Path
import argparse,json,subprocess,sys,tempfile,hashlib
from collections import defaultdict
from dataset import S,DATA,V,audit,norm
from bench import gate_scores,load_gate,system
from kinglet.gate.data import split

def read(folder):
    commands=S.load_commands(folder/'commands.jsonl')
    ctx=S.load_contexts(folder/'contexts.jsonl')
    if (folder/'boundary_alternatives.jsonl').exists():
        S.add_boundary_alternatives(commands,[json.loads(x) for x in (folder/'boundary_alternatives.jsonl').read_text().splitlines() if x.strip()])
    audit(commands,ctx)
    return commands,ctx

def gate_rows(model,cmds,ctx):
    moments=[m for c in cmds for m in S.expand(c,ctx)]
    phrases=defaultdict(list)
    for m in moments:phrases[m.context.id].append(m.pending)
    out={k:gate_scores(model,ctx[k],v) for k,v in phrases.items()}
    for m in moments:
        row=out[m.context.id][m.pending]
        yield dict(id=m.id,command_id=m.command_id,step_index=m.step_index,word_index=m.word_index,
                   n_words=m.n_words,final=m.is_final,gold=m.gold_ids,choice=row['winner'],
                   ok=row['winner'] in m.gold_ids,best_cand=row['best_cand'],best_cand_score=row['best_cand_score'],
                   second_cand_score=row['second_cand_score'],fixed=row['fixed'],tags=m.tags,gold_type=m.step_gold.type)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate',default='checkpoints/massive-gate')
    p.add_argument('--train',type=Path,default=DATA/'train')
    p.add_argument('--test',type=Path,default=DATA/'test')
    p.add_argument('--out',type=Path,default=Path('runs/examples'))
    a=p.parse_args()
    cmds,ctx=read(a.train)
    test,tc=read(a.test)
    if {norm(c.utterance) for c in test}&{norm(c.utterance) for c in cmds}:p.error('Train/test overlap')
    _,dev,_=split(cmds,ctx,.1,13)
    dev_ids={c.id for c in dev}
    model=load_gate(a.gate)
    with tempfile.TemporaryDirectory() as temp:
        files=[Path(temp)/name for name in ('train.jsonl','dev.jsonl')]
        with files[0].open('w') as tr,files[1].open('w') as dv:
            for row in gate_rows(model,cmds,ctx):
                print(json.dumps(row),file=dv if row['command_id'] in dev_ids else tr)
        subprocess.run([sys.executable,str(V/'kinglet-training/scripts/action_examples.py'),
                        '--set',str(a.train),'--train-rows',str(files[0]),'--dev-rows',str(files[1]),'--out',str(a.out)],check=True)
        d=[json.loads(l) for l in files[1].read_text().splitlines()]
    rows=list(gate_rows(model,test,tc))
    report={}
    for recall in [.95,.98]:
        theta=system.fit_theta(d,recall)
        report[str(recall)]={'dev':system.gate_stats(d,theta),'test':system.gate_stats(rows,theta)}
    print('Gate activation on dev and test',report)
    (a.out/'activation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
