"""Browse a screen, compile labels, and collect private recordings for evaluation."""
import argparse, os
from pathlib import Path
from dataset import DATA,S,audit,load_cases,write_set,norm,safeid
from fastcu.live.screen import with_routes

def contexts(folder):
    src=S.load_contexts(folder/'contexts.jsonl')
    return {key:with_routes(c,{})[0] for key,c in src.items()}

def compile_set(folder,labels,out,extend,against):
    ctx=contexts(folder)
    cases=load_cases(labels)
    if not cases:raise ValueError('No labels')
    for c in cases:
        safeid(c.id)
        c.source='local'
        if c.utterance!=' '.join(c.utterance.split()):
            raise ValueError(f'Use one space between words in {c.id}')
        if not norm(c.utterance):
            raise ValueError('Expected English text')
        for s in c.steps:
            if not isinstance(s.fire_at,int):raise ValueError(f'{c.id} needs integer fire_at')
            if any(' '+v+' ' not in ' '+s.text+' ' or not v.strip() for v in s.gold.slots.values()):
                raise ValueError(f'{c.id} slot values must occur verbatim in the utterance as whole words')
    audit(cases,ctx)
    ctx={s.context_id:ctx[s.context_id] for c in cases for s in c.steps}
    if extend:
        merged=S.load_contexts(extend/'contexts.jsonl')
        for k,v in ctx.items():
            if k in merged and merged[k].candidates!=v.candidates:
                raise ValueError(f'Context ID conflict {k}, use a fresh ID')
            merged.setdefault(k,v)
        ctx=merged
        cases=S.load_commands(extend/'commands.jsonl')+cases
    audit(cases,ctx)
    control=S.load_commands(against/'commands.jsonl')
    if {c.id for c in cases}&{c.id for c in control} or {norm(c.utterance) for c in cases}&{norm(c.utterance) for c in control}:
        raise ValueError(f'Command id or text overlaps {against}')
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    write_set(out,cases,ctx)
    print(f'{len(cases)} commands and {len(ctx)} contexts written to {out}')

def record(args):
    import sounddevice as sd, soundfile as sf
    data=S.load_commands(args.data/'commands.jsonl')
    keyed={c.id:c for c in data}
    if not 0.5<=args.seconds<=14:raise ValueError('Length must be between 0.5 and 14 seconds')
    args.folder.mkdir(parents=True,mode=0o700,exist_ok=True)
    for name in args.ids:
        dest=args.folder/(safeid(name)+'.wav')
        if dest.exists():raise FileExistsError(f'{dest} exists, choose another recording directory')
        if name not in keyed:raise ValueError('Unknown command ID '+name)
        rate=int(sd.query_devices(kind='input')['default_samplerate'])
        input(f'{name}   {keyed[name].utterance}\nPress Return to record for {args.seconds:g} seconds ')
        print('Recording…',flush=True)
        raw=sd.rec(int(args.seconds*rate),samplerate=rate,channels=1,dtype='float32',blocking=True)
        with dest.open('xb') as f:sf.write(f,raw,rate,format='WAV')
        print('Saved',dest)

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='op',required=True)
    for name in ('list','compile','record'):
        sp=subs.add_parser(name)
        sp.add_argument('--data',type=Path,default=DATA/'test',help='Folder with contexts.jsonl or compiled set')
        if name=='list':
            sp.add_argument('--screen')
            sp.add_argument('--find',default='')
        if name=='compile':
            sp.add_argument('--labels',type=Path,required=True)
            sp.add_argument('--out',type=Path,required=True)
            sp.add_argument('--extend',type=Path,help='Include existing set, for instance corpus/train')
            sp.add_argument('--against',type=Path,default=DATA/'train',help='Refuse overlap with this split')
        if name=='record':
            sp.add_argument('--folder',type=Path,default=Path('private/voice'))
            sp.add_argument('--seconds',type=float,default=4)
            sp.add_argument('ids',nargs='+')
    a=p.parse_args()
    if a.op=='list':
        for k,c in contexts(a.data).items():
            if a.screen and k!=a.screen: continue
            print(k,c.front_app,len(c.candidates))
            if a.screen or a.find:
                for v in c.candidates:
                    if a.find.lower() in (v.id+' '+v.render()).lower():print('  ',v.id,v.tier,v.render())
    if a.op=='compile':compile_set(a.data,a.labels,a.out,a.extend,a.against)
    if a.op=='record':record(a)
if __name__=='__main__':main()
