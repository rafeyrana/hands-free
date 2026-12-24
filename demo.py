"""Trace the local MiniLM gate and predicted slots without operating the computer."""
import argparse
from pathlib import Path
from dataset import DATA, ROOT, V
from bench import gate_scores, load_gate, system
from cases import contexts
from fastcu.slots.model import load

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen',default='finder')
    parser.add_argument('--data',type=Path,default=DATA/'test')
    parser.add_argument('--gate',default=str(ROOT/'checkpoints/massive-gate'))
    parser.add_argument('--slots',type=Path,default=ROOT/'checkpoints/slots')
    inp=parser.add_mutually_exclusive_group()
    inp.add_argument('--text')
    inp.add_argument('--wav',type=Path)
    inp.add_argument('--interactive',action='store_true')
    a=parser.parse_args()
    ctx=contexts(a.data)
    if a.screen not in ctx:parser.error('Screens available: '+', '.join(ctx))
    screen=ctx[a.screen]
    model=load_gate(a.gate)
    filler=load(str(a.slots))
    print(f'{screen.front_app}, {len(screen.candidates)} choices. Preview only. No action model or execution.')
    def preview(text):
        w=text.split()
        if not w:
            print('No words emitted.')
            return
        phrases=[' '.join(w[:i]) for i in range(1,len(w)+1)]
        scores=gate_scores(model,screen,phrases)
        print('  wait gap   raw winner                         words')
        for q in phrases:
            row=scores[q]
            print(f"  {system.gate_margin(row):8.2f}   {row['winner']:32}   {q}")
        last=scores[phrases[-1]]
        print('Highest ranked actions',', '.join(last['shortlist'][:4]))
        cand=screen.by_id().get(last['winner'])
        if cand:
            print('Candidate',cand.render(),f'({cand.tier})')
            if cand.slots:print('Extracted arguments',filler.fill(cand,phrases[-1]))
        else:print('Gate chose',last['winner'])
    if a.wav:
        from speech import voice,listen
        rec=voice.EarlybirdRecognizer(str(V/'earlybird/release/earlybird'),local_only=True).load()
        x=voice.read_audio(str(a.wav))
        if len(x)>voice.SR*15:parser.error('Use a single command, up to 15 seconds')
        r=listen(rec,x)
        print('Final transcript',r['final'])
        preview(r['committed'])
    elif a.interactive:
        while True:
            try:t=input('Command (blank to end) > ')
            except EOFError:break
            if not t:break
            preview(t)
    else:
        preview(a.text or 'find files called summer budget')
if __name__=='__main__':main()
