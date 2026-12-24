"""Build local Kinglet-format screens and commands. No API calls."""
import re, json, hashlib, os
from collections import Counter
from pathlib import Path
from kinglet import schema as S
from fastcu.live.routes import overlay

ROOT=Path(__file__).resolve().parent
V=Path(os.getenv('HANDS_FREE_DEPS', Path.home()/'.cache/hands-free/v1'))
DATA=ROOT/'corpus'
def norm(text):
    return ' '.join(re.findall(r"[a-z0-9]+",text.lower()))
def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:14]
def screens():
    ctx=S.load_contexts(V/'kinglet-training/examples/train/contexts.jsonl')
    system=json.loads((V/'opendive/fastcu/mac/system_actions.json').read_text())['actions']
    for c in ctx.values():
        by=c.by_id()
        for a in system:
            key='sys:'+a['slug']
            by[key]=S.Candidate(key,'system',a['text'],detail=a.get('detail',''),tier=a['tier'])
        for key,text,app,slots,tier,detail in overlay(c.front_app):
            by[key]=S.Candidate(key,'route',text,app,detail,tier,list(slots))
        c.candidates=list(by.values())
        c.source='OpenDive system + routes over example UI'
    return ctx

def command(text,ctx,target,src,fire=0,slots=None,ident=None,tag=''):
    gold=S.Gold(target) if target in ('none','handoff') else S.Gold('candidate',[target],slots or {})
    return S.Command(ident or src+'-'+digest(text),text,[S.Step(text,ctx,gold,fire)],src,[tag] if tag else [])

def massive():
    # Use original text as-is. Reject wake words, restricted scopes and ambiguous directions.
    for line in (DATA/'massive/data/en-US.jsonl').read_text().splitlines():
        x=json.loads(line)
        t,i,a=x['utt'],x['intent'],x['annot_utt']
        if x['partition'] not in ('train','test') or re.search(r'\b(olly|alexa|google|siri)\b',t):continue
        target=None
        ctx=['finder','mail','spotify','notes'][int(x['id'])%4]
        slots={}
        if i.startswith('audio_volume_') and '[' not in a and not re.search(r"\b(when|until|repeat|later|after|unless|for|then|if|bass|just|delay|alarm|tv|television|phone|bedroom|max|maximum|minimum|percent|negate|not|don't|never|settings|times|tonight)\b",t):
            if i=='audio_volume_up' and re.search(r'\b(louder|turn .{0,30}up|turn up|raise|increase|higher|volume up)\b',t) and not re.search('decrease|down|low|quiet|soft',t):
                target='sys:volume_up'
            if i=='audio_volume_down' and re.search(r'\b(lower|quieter|softer|down|decrease|reduce|too loud)\b',t) and t!='down' and not re.search(r'\b(up|louder|increase|slow)\b',t):
                target='sys:volume_down'
            if i=='audio_volume_mute' and re.fullmatch(r"(?:please |can you |could you |will you please |please can you )?(?:mute|unmute)(?: (?:the |my )?(?:sound|speakers|volume|music|audio))?(?: please| now)?",t):
                target='sys:mute'
        if i=='play_music':
            m=re.fullmatch(r"(?:please |can you |could you |i want to |i'd like to )?(?:play|play me|put on|listen to|hear|start playing|turn on)(?: some| the song| a song by| songs by)? \[(?:song_name|artist_name|music_genre|playlist_name) : ([^\]]+)\](?: please)?",a)
            if m and m[1] in t and m[1] not in ('last song','this song','a song','music'):
                target,ctx,slots='route:spotify.play','spotify',{'query':m[1]}
        if i in ('general_greet','iot_coffee','iot_cleaning','iot_hue_lightoff','iot_hue_lighton','iot_wemo_on','iot_wemo_off') and re.search(r'\b(coffee|espresso|clean|vacuum|lights?|lamps?|plug|socket|hello|hi)\b',t):
            target='none'
        if i in ('qa_definition','cooking_recipe','transport_query','transport_ticket','recommendation_movies') and len(t.split())>=6 and int(x['id'])%4==0:
            target='handoff'
        if target:
            yield x['partition'],command(t,ctx,target,'massive',slots=slots,ident='massive-'+x['id'],tag=i)

def templates():
    screens_cache=screens()
    for c in screens_cache.values():
        for cand in c.candidates:
            if cand.kind=='app':
                forms=['open '+cand.text.lower(),'bring up '+cand.text.lower(),'switch to '+cand.text.lower()]
            elif cand.kind=='menu' and not cand.slots:
                forms=[cand.text.split('>')[-1].strip().lower()]
            else:continue
            for form in forms:
                for prefix,suffix in [('',''),('please ',''),('can you ',' for me'),('could you ',' please')]:
                    core=prefix+form
                    yield command(core+suffix,c.id,cand.id,'template',len(core.split()) if suffix and cand.tier!='final' else 0,tag=cand.kind)
    for key,forms in {
        'volume_up':['turn the volume up','make it louder','increase the volume'],
        'volume_down':['turn the volume down','make it quieter','decrease the volume'],
        'mute':['mute the speakers','toggle mute'],
        'brightness_up':['brighten my screen','increase screen brightness'],
        'brightness_down':['dim my screen','decrease screen brightness'],
        'next_track':['next track','skip this song'],'previous_track':['previous track','go back one song'],
        'play_pause':['toggle playback','play or pause'],'scroll_down':['scroll down'],'scroll_up':['scroll up'],
        'show_desktop':['show my desktop'],'screenshot':['take a screenshot'],
        'lock_screen':['lock my screen'],'empty_trash':['empty the trash']
    }.items():
        for form in forms:
            for prefix in ('','please ','could you ','um ','hey can you '):
                for suffix in ('',' please',' for me'):
                    if prefix.strip()=='please' and suffix.strip()=='please':continue
                    t=prefix+form+suffix
                    cid=list(screens_cache)[int(digest(t),16)%4]
                    yield command(t,cid,'sys:'+key,'template',len((prefix+form).split()) if suffix and key not in ('lock_screen','empty_trash') else 0,tag='system')
    for q in ('budget','london','coffee beans','release notes','new york','milk and eggs','project schedule','music','blue train','family photos','tickets','shopping list'):
        for cid,verb,key,slot in [('finder','find files called','finder.search','query'),('notes','find notes about','notes.search','query'),('notes','type','type','text'),('spotify','search spotify for','spotify.search','query'),('mail','search the web for','web.search','query')]:
            yield command(verb+' '+q,cid,'route:'+key,'template',slots={slot:q},tag='slots')
    for t in ('thanks','thank you','okay','great','sure','for me','please','never mind','actually cancel','stop listening','nothing else','forget it','no thanks','do nothing','that is all','all right','um','sorry'):
        yield command(t,'finder','none','template',tag='filler')
    for action in ('open notes','send this','open mail','click send','empty the trash','delete this','open finder','change the volume','mute the speakers','open spotify','play music','print'):
        for prefix in ('do not ',"don't ",'please do not '):
            yield command(prefix+action,'mail','none','template',tag='negation')

# Keep the user-written cases separate from source datasets and model selection.
def load_cases(file):
    out=[]
    for x in jsonlines(file):
        out.append(command(x['text'],x['screen'],x['target'],'challenge',x.get('fire_at',0),x.get('slots'),x['id'],x.get('tag','')))
    return out
def jsonlines(file):
    return [json.loads(line) for line in Path(file).read_text().splitlines() if line.strip()]
def safeid(value):
    if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}',value):
        raise ValueError('Use letters, numbers, underscores, dots and hyphens for recording IDs')
    return value

def audit(cmds,ctx):
    errors=S.validate(cmds,ctx)
    for c in cmds:
        if not c.utterance.strip() or not c.steps:errors.append(c.id+' empty')
        for s in c.steps:
            if s.context_id not in ctx:continue
            if s.fire_at and s.fire_at<len(s.text.split()) and any(ctx[s.context_id].by_id()[k].tier=='final' for k in s.gold.candidate_ids if k in ctx[s.context_id].by_id()):
                errors.append(c.id+' final actions cannot be early')
    if errors:raise ValueError(errors[:10])
def write_set(path,cmds,ctx):
    audit(cmds,ctx)
    path.mkdir(parents=True,exist_ok=True)
    S.dump_jsonl(path/'contexts.jsonl',ctx.values())
    S.dump_jsonl(path/'commands.jsonl',cmds)
def build():
    screens_cache=screens()
    raw=list(massive())
    tests=load_cases(ROOT/'evals/challenge.jsonl')
    seen={norm(c.utterance) for c in tests}
    for p,c in raw:
        if p=='test' and norm(c.utterance) not in seen:
            tests.append(c)
            seen.add(norm(c.utterance))
    train=[]
    examples=S.load_commands(V/'kinglet-training/examples/train/commands.jsonl')
    for c in [x for p,x in raw if p=='train']+[e for e in examples if len(e.steps)==1]+list(templates()):
        if norm(c.utterance) in seen:continue
        seen.add(norm(c.utterance))
        train.append(c)
    info={}
    for name,commands in [('train',train),('test',tests)]:
        write_set(DATA/name,commands,screens_cache)
        info[name]={'commands':len(commands),'sources':Counter(c.source for c in commands),'labels':Counter(c.steps[0].gold.type for c in commands),'sha256':hashlib.sha256((DATA/name/'commands.jsonl').read_bytes()).hexdigest()}
    (DATA/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
if __name__=='__main__': build()
