"""Offline transcription and comparison of the committed stream with a labelled test set."""
from dataset import *
import argparse, time
from fastcu.live import voice
import numpy as np

def research_sample(file,commands,out):
    import duckdb, soundfile as sf, io
    expected='ef8f212b86cd14d1d2fcb0df7335771fdffc02bb036f046c794996d44bf9abe0'
    with open(file,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError('Unexpected SLURP test shard')
    c=duckdb.connect(config={'threads':1,'memory_limit':'400MB'})
    c.read_parquet(str(file)).create_view('recordings')
    test={norm(cmd.utterance):cmd for cmd in commands if cmd.source=='massive'}
    groups={}
    for n,t,p in c.sql('select slurp_id,sentence,audio.path from recordings order by slurp_id,audio.path').fetchall():
        if norm(t) in test:
            groups.setdefault(test[norm(t)].id,(test[norm(t)],n,p))
    selected=[]
    for kind,limit in [('candidate',20),('none',4),('handoff',4)]:
        selected += [(cmd.id,n,p) for cmd,n,p in groups.values() if cmd.steps[0].gold.type==kind][:limit]
    paths={p:key for key,n,p in selected}
    out.mkdir(exist_ok=True,parents=True)
    rows=c.execute('select audio.path,audio.bytes from recordings where audio.path in (select unnest(?))',[list(paths)]).fetchall()
    for p,blob in rows:
        x,sr=sf.read(io.BytesIO(blob),dtype='float32')
        sf.write(out/(safeid(paths[p])+'.wav'),x,sr)
    assert len(rows)==len(selected)
    (out/'sources.json').write_text(json.dumps(selected,indent=2))
    print(f'{len(groups)} matching utterances, {len(rows)} recordings selected',flush=True)

def error_count(a,b):
    v=list(range(len(b)+1))
    for i,w in enumerate(a):
        u=[i+1]
        for j,q in enumerate(b):u.append(min(u[-1]+1,v[j+1]+1,v[j]+int(w!=q)))
        v=u
    return v[-1]

def listen(rec,x):
    listener=voice.Listener(rec)
    listener.begin() # one clip per utterance, like push-to-talk
    events=listener.push(x)+listener.close()
    info=[e.info for e in events if e.kind==voice.END]
    if len(info)>1: raise ValueError('Audio must be one utterance under 15 seconds')
    return {'committed':' '.join(e.text for e in events if e.kind==voice.WORD),
            'final':' '.join(info[-1]['final']) if info else '',
            'emissions':[[e.text,round(e.t,3)] for e in events if e.kind==voice.WORD]}

def run(commands,folder,model):
    rec=voice.EarlybirdRecognizer(str(model),local_only=True).load()
    rows=[]
    for cmd in commands:
        path=folder/(safeid(cmd.id)+'.wav')
        if not path.exists():continue
        x=voice.read_audio(str(path))
        if len(x)>voice.SR*15:raise ValueError(f'{cmd.id} is longer than 15 seconds')
        t=time.monotonic()
        r=listen(rec,x)
        ref=voice.normalize(cmd.utterance)
        r.update(id=cmd.id,ref=cmd.utterance,seconds=len(x)/voice.SR,compute_s=round(time.monotonic()-t,3),words=len(ref))
        for k in ('committed','final'):r[k+'_errors']=error_count(ref,r[k].split())
        print(cmd.id,cmd.utterance,'=>',r['committed'],flush=True)
        rows.append(r)
    if not rows:raise SystemExit('No matching WAV files. Name each recording <command id>.wav.')
    words=sum(r['words'] for r in rows)
    summary={'clips':len(rows),'words':words}
    for k in ('committed','final'):
        summary[k+'_wer']=round(sum(r[k+'_errors'] for r in rows)/max(1,words),4)
        summary[k+'_exact']=sum(r[k+'_errors']==0 for r in rows)
    print(summary)
    return dict(summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path('private/voice'))
    p.add_argument('--data',type=Path,default=DATA/'test')
    p.add_argument('--slurp-test-parquet',type=Path,help='Optional CC BY-NC 4.0 research only')
    p.add_argument('--out',type=Path,default=Path('results/speech.json'))
    p.add_argument('--model',default=V/'earlybird/release/earlybird')
    a=p.parse_args()
    commands=S.load_commands(a.data/'commands.jsonl')
    if a.slurp_test_parquet: research_sample(a.slurp_test_parquet,commands,a.folder)
    report=run(commands,a.folder,a.model)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(report,indent=2)+'\n')
