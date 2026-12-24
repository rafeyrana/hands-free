import copy
import hashlib
import json
import pytest
from types import SimpleNamespace
from pathlib import Path
from dataset import DATA, ROOT, S, audit, command, norm, safeid, screens, templates, load_cases
from cases import compile_set
from speech import error_count
from compare import compare
from bench import replay, Settings, row_from_scores, near
from slots import span_rows
from kinglet.gate.data import _tokset, split
from fastcu.live.__main__ import build_parser,ui_mode

def test_dataset():
    manifest=json.loads((DATA/'manifest.json').read_text())
    sets=[]
    for part in ('train','test'):
        path=DATA/part
        cmds=S.load_commands(path/'commands.jsonl')
        ctx=S.load_contexts(path/'contexts.jsonl')
        audit(cmds,ctx)
        sets.append({norm(c.utterance) for c in cmds})
        assert len(sets[-1])==len(cmds)
        assert manifest[part]['commands']==len(cmds)
        assert manifest[part]['sha256']==hashlib.sha256((path/'commands.jsonl').read_bytes()).hexdigest()
        if part=='train':
            a,b,_=split(cmds,ctx,.1,13)
            assert (len(a),len(b))==(1304,145)
            assert sum(c.source=='massive' for c in a)==627
    assert sets[0].isdisjoint(sets[1])
    assert len(load_cases(ROOT/'evals/challenge.jsonl'))==32

def test_templates():
    ctx=screens()
    for c in templates():audit([c],ctx)

def test_early_action():
    c=command('open notes please','finder','app:Notes','test',fire=2)
    a,b,d=S.expand(c,screens())
    assert a.gold_ids==['@not_yet']
    assert set(b.gold_ids)=={'@not_yet','app:Notes'}
    assert d.gold_ids==['app:Notes']

def test_invalid_labels():
    ctx=screens()
    for bad in [command('test me','finder','invalid','test'),
                command('empty now','finder','sys:empty_trash','test',fire=1),
                command('find files','finder','route:finder.search','test')]:
        with pytest.raises(ValueError):audit([bad],ctx)

def test_compiler(tmp_path):
    labels=tmp_path/'labels'
    row=dict(id='mine1',screen='finder',text='hunt down the red umbrella',target='route:finder.search',slots={'query':'red umbrella'})
    labels.write_text(json.dumps(row))
    compile_set(DATA/'test',labels,tmp_path/'new',None,DATA/'train')
    with pytest.raises(FileExistsError):compile_set(DATA/'test',labels,tmp_path/'new',None,DATA/'train')
    first=S.load_commands(DATA/'train/commands.jsonl')[0]
    labels.write_text(json.dumps(dict(id='mine2',screen='finder',text=first.utterance,target='none')))
    with pytest.raises(ValueError,match='overlap'):compile_set(DATA/'test',labels,tmp_path/'test',None,DATA/'train')

@pytest.mark.parametrize('name',['../bad','/tmp/oops','hello/a','..',''])
def test_recording_paths(name):
    with pytest.raises(ValueError):safeid(name)

def test_slot_offsets():
    cand=screens()['finder'].by_id()['route:finder.search']
    item=('demo',0,cand,'find red house',{'query':'red house'})
    assert list(span_rows([item]))[0][2:]==(1,2)
    with pytest.raises(ValueError):list(span_rows([(*item[:4],{'query':'house red'})]))

def test_wer_and_leakage():
    assert error_count('i like tea'.split(),'i prefer coffee today'.split())==3
    assert error_count([],['test'])==1 and error_count(['one'],[])==1
    assert near('open notes please for me',[_tokset('open notes for me')])
    assert not near('my dog',[_tokset('open notes')])

def test_decide_without_acting():
    k='sys:empty_trash'
    ctx=screens()
    cmd=command('empty trash','finder',k,'demo')
    def row(c,w):
        return dict(row_from_scores({k:c,S.NOT_YET:w,S.NONE:0.001,S.HANDOFF:0.001},[k]),shortlist=[k])
    action=SimpleNamespace(score=lambda *args: row(.99,.001))
    cache={'finder':{'empty':row(0,9),'empty trash':row(2,1)}}
    def run(text):
        return replay(cmd,text,ctx,cache,action,None,Settings(0,3,-1),False,[])
    r=run(cmd.utterance)
    assert r['exact'] and r['confirm'] and r['calls']==1
    cache['finder']['empty']=row(1,0)
    r=run(cmd.utterance)
    assert r['premature'] and not r['exact']
    assert run('')['pred']=='@silence'

def test_compare():
    r=dict(id='a',text='open',target=['@none'],kind='none',pred='@none',correct=True,all_prefixes=True,top1=False,top16=False,premature=False)
    a=dict(mode='gate',complete=True,speech=False,rows=[r])
    b=copy.deepcopy(a)
    b['rows'][0].update(pred='app:Mail',correct=False)
    assert compare(a,b)['losses']['correct']==['a']
    assert compare(a,b)['risks']==[['a','new false action']]
    b['rows'][0]['text']='bad'
    with pytest.raises(ValueError):compare(a,b)

def test_mac_options():
    for mode in ('--line','--voice','--ui --show-me'):
        a=build_parser().parse_args(('--policy whenbig --eagerness careful --hold-text --no-live-text --no-goal --local-only --no-memory --no-see --no-trace --earlybird release '+mode).split())
        assert not a.execute and a.no_goal and a.local_only and a.no_trace
        assert not a.ui or ui_mode(a,{})=='show'
