"""Run with PYTHONPATH=. from the patched OpenDive checkout. No weights or Mac needed."""
from fastcu.live.__main__ import build_parser
from fastcu.live.policy_whenbig import load_settings
from fastcu.live.pilot import use_pilot_thresholds
from pathlib import Path
import tempfile, json
from dataclasses import replace

args = build_parser().parse_args(['--pilot-thresholds', 'a.json', '--local-only', '--no-goal',
                                  '--small','gate','--big','action/best'])
assert args.pilot_thresholds == 'a.json' and args.local_only and args.no_goal and not args.execute
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'thresholds.json'
    blob = {'options': {}}
    tests = []
    for k in (16,32):
        row = {'theta': {}, 'tau': {}, 'floor': -2.5-k}
        for recall in ('95','98'):
            row['theta'][recall] = 0.01*int(recall)
            row['tau'][recall] = {}
            for i, mode in enumerate(('careful','balanced','eager')):
                st = load_settings(eagerness=mode,gate=recall,options=k)
                tau = 10 + i + k/100
                row['tau'][recall][mode] = tau
                tests.append((st, replace(st, theta=0.01*int(recall), tau=tau, floor=-2.5-k)))
        blob['options'][str(k)] = row
    path.write_text(json.dumps(blob))
    for st, expected in tests:
        assert use_pilot_thresholds(st,path) == expected
    blob['options']['16']['floor'] = float('-inf')
    path.write_text(json.dumps(blob))
    try:
        use_pilot_thresholds(tests[0][0],path)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected a missing calibration floor to fail closed')
    print('Passed parser check, 12 calibration combinations and nonfinite floor rejection.')
