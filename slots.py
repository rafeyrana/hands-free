"""Train and score the exact-span component against known correct routes, CPU only."""
import argparse, os, json, random, copy
from pathlib import Path
import torch
from torch.nn import functional as F
from fastcu.slots import model as M
from kinglet.gate.data import split
from dataset import S, DATA, norm, audit
from bench import MINI, published

def samples(cmds,ctx):
    for c in cmds:
        for i,s in enumerate(c.steps):
            if s.gold.slots:
                yield (c.id,i,ctx[s.context_id].by_id()[s.gold.candidate_ids[0]],s.text,s.gold.slots)

def span_rows(items):
    for cid,i,cand,text,gold in items:
        words=text.split()
        for key,val in gold.items():
            target=val.split()
            hits=[k for k in range(len(words)) if words[k:k+len(target)]==target]
            if not hits or not 1<=len(target)<=M.MAX_WORDS:
                raise ValueError(f"{cid} step {i}: {key} must be an exact word span, 1 to {M.MAX_WORDS} words")
            yield M.seg_a(cand,key),words,hits[0],hits[0]+len(target)-1

def loss(model,tok,batch):
    enc,first,last=M.encode(tok,[(a,b) for a,b,_,_ in batch])
    if any(-1 in l for l in last):
        raise ValueError('Truncated input. Shorten the slot training example.')
    logits=model(**{k:v for k,v in enc.items() if k in ('input_ids','attention_mask','token_type_ids')})
    st,en=M.word_logits(logits,first,last)
    return torch.stack([(F.cross_entropy(x,torch.tensor(a))+F.cross_entropy(y,torch.tensor(b)))/2
                        for x,y,(_,_,a,b) in zip(st,en,batch)]).mean()

def evaluate(filler,items):
    rows=[]
    for cid,i,cand,text,expected in items:
        got=filler.fill(cand,text)
        rows.append(dict(id=cid,step=i,text=text,target=cand.id,expected=expected,pred=got,exact=got==expected))
    return dict(n=len(rows),correct=sum(r['exact'] for r in rows),rows=rows)

def train(train_set,dev_set,folder,epochs):
    from transformers import AutoTokenizer,AutoModel
    train_data=list(span_rows(train_set))
    dev=list(span_rows(dev_set))
    if not train_data or not dev: raise ValueError('Need slots in train and dev')
    if folder.exists(): raise FileExistsError(f'Choose a fresh output path instead of {folder}')
    seed=29
    rng=random.Random(seed)
    torch.manual_seed(seed)
    base=os.environ.get('MINILM',M.BASE)
    tok=AutoTokenizer.from_pretrained(base,revision=MINI)
    model=M.SpanFiller(AutoModel.from_pretrained(base,revision=MINI))
    opt=torch.optim.AdamW([dict(params=model.enc.parameters(),lr=5e-5),dict(params=model.head.parameters(),lr=1e-3)])
    history=[]
    best=None
    best_loss=float('inf')
    for epoch in range(1,epochs+1):
        rng.shuffle(train_data)
        model.train()
        for j in range(0,len(train_data),16):
            opt.zero_grad(set_to_none=True)
            error=loss(model,tok,train_data[j:j+16])
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            dev_loss=sum(float(loss(model,tok,dev[j:j+16]))*len(dev[j:j+16]) for j in range(0,len(dev),16))/len(dev)
            correct=evaluate(M.Filler(model,tok),dev_set)['correct']
        history.append(dict(epoch=epoch,loss=dev_loss,exact=correct,n=len(dev_set)))
        print(history[-1],flush=True)
        if dev_loss<best_loss:
            best_loss=dev_loss
            best=copy.deepcopy(model.state_dict())
            winner=epoch
    model.load_state_dict(best)
    M.save(model,tok,str(folder),dict(base=M.BASE,revision=MINI,seed=seed,epochs=epochs,best_epoch=winner,
            history=history,train_rows=len(train_data),dev_rows=len(dev),selection='minimum development loss'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,default=DATA/'train')
    p.add_argument('--test',type=Path,default=DATA/'test')
    p.add_argument('--model',default='runs/slots')
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--fit',action='store_true')
    p.add_argument('--out',type=Path,default=Path('results/slots.json'))
    a=p.parse_args()
    ctx=S.load_contexts(a.train/'contexts.jsonl')
    cmds=S.load_commands(a.train/'commands.jsonl')
    test=S.load_commands(a.test/'commands.jsonl')
    tc=S.load_contexts(a.test/'contexts.jsonl')
    audit(cmds,ctx)
    audit(test,tc)
    if {norm(c.utterance) for c in cmds}&{norm(c.utterance) for c in test}:p.error('Train/test overlap')
    tr,dv,_=split(cmds,ctx,0.1,13)
    if a.fit:
        if a.model=='released' or a.epochs<1:p.error('Choose a new folder and a positive epoch count')
        train(list(samples(tr,ctx)),list(samples(dv,ctx)),Path(a.model),a.epochs)
    filler=M.load(str(published('text')/'text' if a.model=='released' else a.model))
    report=evaluate(filler,samples(test,tc))
    if not report['n']:p.error('No test rows with slots')
    report.update(model=a.model)
    print(f"Known correct routes, all arguments exactly correct on {report['correct']} of {report['n']} steps")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
