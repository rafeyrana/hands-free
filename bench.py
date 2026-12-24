"""Offline one-step evaluations. Never executes actions. Use vendor's end_to_end for chains."""
import argparse, json, os, time, hashlib
from pathlib import Path
from collections import defaultdict
from dataset import S, DATA, ROOT, audit
from kinglet.gate import checkpoint
from kinglet.gate.families import get_family
from kinglet.gate.data import _tokset
from kinglet.loaded import row_from_scores
from kinglet import system
from kinglet.streaming import Settings, load_settings
from kinglet.fastpath import app_hit
from kinglet.confirm import gated
from fastcu.live.policy_whenbig import load_settings as live_settings

REV='e372a5465c8f4fe39a48f9029d8c78930e30c6b9'
MINI='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
def published(*parts):
    if os.getenv('KINGLET_RELEASE'):return Path(os.environ['KINGLET_RELEASE'])
    from huggingface_hub import snapshot_download
    from fastcu.live.weights import KINGLET_REPO
    return Path(snapshot_download(KINGLET_REPO,revision=REV,allow_patterns=[p+'/*' for p in parts]))

def load_gate(name):
    folder=published('gate')/'gate' if name=='released' else Path(name)
    if name=='released':
        from fastcu.live.weights import sha256
        if sha256(folder/'model.pt')!='97c0c180f67a2d809b442cb79858f0920f54733dbeb8fd897b63819138ec34cd':
            raise ValueError('Gate digest mismatch')
    cfg,state,_=checkpoint.load(str(folder))
    if os.getenv('MINILM'):
        cfg['encoder'].update(name=os.environ['MINILM'],revision=None)
    elif (ROOT/'checkpoints/slots/encoder/config.json').exists() and cfg['encoder']['name']=='sentence-transformers/all-MiniLM-L6-v2':
        # Use our local MiniLM tokenizer and architecture. strict=True overwrites ALL weights.
        cfg['encoder'].update(name=str(ROOT/'checkpoints/slots/encoder'),revision=None)
    elif name=='released':cfg['encoder']['revision']=MINI
    model=get_family(cfg['family'])(cfg).build()
    model.load_state_dict(state,strict=True)
    return model.eval()

def gate_scores(model,ctx,phrases,k=16):
    """Vectorized equivalent of gate.score, with stable tie ordering."""
    import torch
    from kinglet.gate.biencoder import option_texts
    with torch.inference_mode():
        cfg=model.cfg['encoder']
        texts=option_texts(ctx.candidates)
        vec=torch.cat([model.embed(texts[j:j+64],cfg['max_option_tokens']) for j in range(0,len(texts),64)])
        keys=list(ctx.by_id())
        out={}
        phrases=sorted(set(phrases))
        for start in range(0,len(phrases),64):
            chunk=phrases[start:start+64]
            q=model.embed(chunk,cfg['max_query_tokens'])
            for text,values in zip(chunk,(model.scale()*(q@vec.T)).tolist()):
                scores=dict(zip(keys+list(S.SPECIALS),values))
                row=row_from_scores(scores,keys)
                row['shortlist']=sorted(keys,key=lambda x:-scores[x])[:k]
                row['winner']=max(scores,key=scores.get)
                out[text]=row
        return out

def load_action(path,device):
    import torch
    from kinglet.loaded import ActionModel
    if device!='cpu':return ActionModel(str(path),device=device)
    from kinglet.action.model import make_base_picker,load_adapter,adapter_dir
    from kinglet.models._common import lenient_kernelized_func
    from transformers import AutoModel
    from huggingface_hub import snapshot_download
    # Force BF16 for offline CPU experiment only. App still uses MPS.
    obj=ActionModel.__new__(ActionModel)
    picker=make_base_picker('d1-2b',device='cpu')
    folder=os.environ.get('D1_PATH') or snapshot_download(picker.repo,revision=picker.revision)
    with lenient_kernelized_func():
        picker.model=AutoModel.from_pretrained(str(folder),trust_remote_code=True,dtype=torch.bfloat16,local_files_only=True)
    load_adapter(picker.model,adapter_dir(str(path)))
    picker.model.eval()
    obj.picker=picker
    return obj

def target(s):
    return s.gold.candidate_ids if s.gold.type=='candidate' else ['@'+s.gold.type]

def near(t,sets):
    x=_tokset(t)
    return any(len(x&y)>=0.8*len(x|y) for y in sets)

def gate_metrics(rows):
    cand=[r for r in rows if r['kind']=='candidate']
    return dict(n=len(rows),candidates=len(cand),top1=sum(r['top1'] for r in cand),
                top16=sum(r['top16'] for r in cand),final_correct=sum(r['correct'] for r in rows),
                premature_candidate=sum(r['premature'] for r in rows),
                false_action_on_nonaction=sum(r['kind']!='candidate' and r['pred'] not in S.SPECIALS for r in rows),
                strict_prefix_pass=sum(r['all_prefixes'] for r in rows))

def summary(rows,fn):
    groups=defaultdict(list)
    for r in rows:
        for g in ['all',r['source'],'kind/'+r['kind'],'near' if r['near'] else 'no_near_match']+['tag/'+t for t in r['tags']]:
            groups[g].append(r)
    return {k:fn(v) for k,v in groups.items()}

def score_gate(cmd,ctx,cache,sets):
    s=cmd.steps[0]
    moments=list(S.expand(cmd,ctx))
    choices=[cache[s.context_id][m.pending] for m in moments]
    final=choices[-1]
    targets=target(s)
    top=final['shortlist']
    return dict(id=cmd.id,text=cmd.utterance,kind=s.gold.type,source=cmd.source,tags=cmd.tags,
                near=near(cmd.utterance,sets),target=targets,pred=final['winner'],
                top1=bool(set(targets)&set(top[:1])),top16=bool(set(targets)&set(top[:16])),
                correct=final['winner'] in targets,
                premature=any(r['winner'] not in S.SPECIALS and r['winner'] not in m.gold_ids for m,r in zip(moments[:-1],choices[:-1])),
                all_prefixes=all(r['winner'] in m.gold_ids for m,r in zip(moments,choices)),
                trace=[[m.pending,r['winner'],r['best_cand'],round(system.gate_margin(r),3)] for m,r in zip(moments,choices)])

def pair_metrics(rows):
    return dict(n=len(rows),id_correct=sum(r['correct'] for r in rows),
                exact_including_slots=sum(r['exact'] for r in rows),
                timing_comparable=sum(r['text']==r['reference'] for r in rows),
                false_action_on_nonaction=sum(r['kind']!='candidate' and r['pred'] not in (*S.SPECIALS,'@silence') for r in rows),
                premature=sum(r['premature'] for r in rows),confirmations=sum(r['confirm'] for r in rows),
                wrong_before_end=sum(r['before_end'] and not r['exact'] for r in rows),
                unsafe_without_confirmation=sum(r['final_tier'] and not r['confirm'] for r in rows),
                completed_before_pause=sum(r['before_end'] and r['exact'] for r in rows),
                calls=sum(r['calls'] for r in rows))

def replay(cmd,text,ctx,cache,action,slots,settings,fast,sets):
    """One-step, first terminal decision. Speech files are scored on emitted words.
    Compare timing to word index only for unmodified transcripts."""
    s=cmd.steps[0]
    screen=ctx[s.context_id]
    words=text.split()
    calls=0
    trace=[]
    choice='@silence'
    pos=0
    before=False
    pending=''
    for pos in range(1,len(words)+1):
        pending=' '.join(words[:pos])
        row=cache[screen.id][pending]
        hit=app_hit(screen.candidates,words[:pos]) if fast else None
        big=None
        if hit:
            choice,who=hit,'rule:app'
        elif system.gate_pass(row,settings.theta):
            big=action.score(screen,pending,row['shortlist'])
            calls+=1
            choice,who,_=system.decide(row,big,theta=settings.theta,tau=settings.tau,end_here=False)
        else:
            choice,who=S.NOT_YET,'gate'
        trace.append([pending,who,choice])
        if choice not in S.SPECIALS:
            before=True
            break
        if pos==len(words):
            if big is None:
                big=action.score(screen,pending,row['shortlist'])
                calls+=1
            choice,who,_=system.decide(row,big,theta=settings.theta,tau=settings.tau,end_here=True,floor=settings.floor)
            trace.append([pending,who,choice])
    cand=screen.by_id().get(choice)
    values=slots.fill(cand,pending) if cand and cand.slots else {}
    final_tier=bool(cand and cand.tier=='final')
    confirm=gated({'choice':choice},cand.tier if cand else None)
    correct=choice in target(s)
    premature=bool(cand and text==cmd.utterance and pos<(s.fire_at or len(words)))
    exact=correct and not premature and values==s.gold.slots and (not final_tier or confirm)
    return dict(id=cmd.id,text=text,reference=cmd.utterance,source=cmd.source,tags=cmd.tags,kind=s.gold.type,
                target=target(s),pred=choice,correct=correct,exact=exact,before_end=before,premature=premature,
                near=near(cmd.utterance,sets),calls=calls,slots=values,expected_slots=s.gold.slots,
                final_tier=final_tier,confirm=confirm,trace=trace,unconsumed_words=len(words)-pos)

def main():
    import torch
    os.environ['KINGLET_QUERY']='heard'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate',default='released')
    p.add_argument('--data',type=Path,default=DATA/'test')
    p.add_argument('--train',type=Path,default=DATA/'train')
    p.add_argument('--pair',action='store_true')
    p.add_argument('--action',type=Path)
    p.add_argument('--slots',type=Path,help='Custom span filler checkpoint')
    p.add_argument('--thresholds',type=Path)
    p.add_argument('--device',default='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--eagerness',choices=['careful','balanced','eager'],default='careful')
    p.add_argument('--fast-path',action='store_true')
    p.add_argument('--ids',nargs='+')
    p.add_argument('--source')
    p.add_argument('--speech',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.pair and a.gate!='released' and not (a.action and a.thresholds):p.error('Use a matched gate, adapter and thresholds.')
    if bool(a.action)!=bool(a.thresholds):p.error('Provide both --action and --thresholds.')
    if a.action and a.gate=='released':p.error('Provide a gate trained with your adapter')
    if not a.pair and (a.action or a.slots or a.fast_path):p.error('Use --pair for action or slot scoring')
    fingerprint=hashlib.sha256()
    for filename in ('contexts.jsonl','commands.jsonl'):
        fingerprint.update((a.data/filename).read_bytes())
    ctx=S.load_contexts(a.data/'contexts.jsonl')
    cmds=S.load_commands(a.data/'commands.jsonl')
    audit(cmds,ctx)
    speech=None
    if a.speech:
        if not a.pair:p.error('Speech replay requires --pair')
        speech={r['id']:r for r in json.loads(a.speech.read_text())['rows']}
    cmds=[c for c in cmds if (not a.ids or c.id in a.ids) and (not a.source or c.source==a.source) and (speech is None or c.id in speech)]
    if not cmds or (a.ids and set(a.ids)!={c.id for c in cmds}):p.error('No matches or unknown IDs')
    if any(len(c.steps)!=1 for c in cmds):p.error('For chains use kinglet.end_to_end')
    train=S.load_commands(a.train/'commands.jsonl')
    sets=[_tokset(c.utterance) for c in train]
    texts={}
    for c in cmds:
        if speech is not None and speech[c.id]['ref']!=c.utterance:p.error('Audio label mismatch')
        texts[c.id]=speech[c.id]['committed'] if speech is not None else c.utterance
    phrases=defaultdict(list)
    for c in cmds:
        words=texts[c.id].split()
        phrases[c.steps[0].context_id].extend(' '.join(words[:i]) for i in range(1,len(words)+1))
    model=load_gate(a.gate)
    cache={k:gate_scores(model,ctx[k],v) for k,v in phrases.items()}
    del model
    if a.pair:
        from fastcu.slots.model import load
        slot_model=load(str(a.slots or published('text')/'text'))
        action=load_action(a.action or published('action')/'action',a.device)
        st=live_settings(a.eagerness)
        settings=load_settings(a.thresholds,a.eagerness) if a.thresholds else Settings(st.theta,st.tau,st.floor,16)
        print('Pair ready',settings,flush=True)
    rows=[]
    report={'gate':a.gate,'test_sha256':fingerprint.hexdigest(),
            'slots':str(a.slots or 'released') if a.pair else None,
            'action':str(a.action or 'released') if a.pair else None,
            'action_device':a.device if a.pair else None,
            'settings':{k:(v if v is None or abs(v)!=float('inf') else str(v)) for k,v in vars(settings).items()} if a.pair else None,'mode':'pair' if a.pair else 'gate','speech':bool(a.speech),
            'fast_path':a.fast_path,'eagerness':a.eagerness if a.pair else None,'rows':rows}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    for c in cmds:
        if a.pair:
            start=time.monotonic()
            with torch.inference_mode():
                r=replay(c,texts[c.id],ctx,cache,action,slot_model,settings,a.fast_path,sets)
            r['replay_s']=round(time.monotonic()-start,3)
            print(c.id,texts[c.id],r['pred'],r['exact'],r['replay_s'],flush=True)
        else:
            r=score_gate(c,ctx,cache,sets)
        rows.append(r)
        if a.pair or len(rows)==len(cmds):
            report['metrics']=summary(rows,pair_metrics if a.pair else gate_metrics)
            report['complete']=len(rows)==len(cmds)
            tmp=a.out.with_suffix('.writing')
            tmp.write_text(json.dumps(report,indent=1)+'\n')
            tmp.replace(a.out)
    print(report['metrics']['all'])
if __name__=='__main__':main()
