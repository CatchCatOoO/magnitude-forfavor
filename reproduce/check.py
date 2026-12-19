#!/usr/bin/env python3
"""Check the running server from the same host; optionally issue one warm-up."""
import argparse
import http.client
import json
import re
from pathlib import Path

p=json.loads(Path(__file__).with_name('profile.json').read_text())
a=argparse.ArgumentParser(description=__doc__)
a.add_argument('--model-id')
a.add_argument('--warmup',action='store_true')
args=a.parse_args()

def valid_warmup(text):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if len(lines) != 19 or not re.fullmatch(r"43 books\.?", lines[0], re.IGNORECASE):
        return False
    for i, line in enumerate(lines[1:], 1):
        if not re.fullmatch(rf"{i}[.)]\s+.*[^\W\d_].*", line):
            return False
    return True

def request(method,route,body=None):
    c=http.client.HTTPConnection('127.0.0.1',int(p['env']['MAGNITUDE_DEV_PORT']),timeout=2200)
    c.request(method,'/inference/v1/'+route,None if body is None else json.dumps(body),
              {'Content-Type':'application/json'})
    r=c.getresponse()
    if r.status!=200:
        raise SystemExit('HTTP %d. Inspect the local service logs.' % r.status)
    return r

rows=json.load(request('GET','models'))['data']
for row in rows:
    print(row['id'],row.get('context_length'))
model=args.model_id
if not model:
    if args.warmup:
        raise SystemExit('Specify --model-id before warmup')
    raise SystemExit(0)
if not any(row['id']==model and row.get('context_length')==131072 for row in rows):
    raise SystemExit('Specified model missing or context is not 131072')
if args.warmup:
    r=request('POST','chat/completions',dict(model=model,temperature=0,
       messages=[{'role':'user','content':'A library has 17 red books and 26 blue books. On the first line write only the total in digits followed by the word books. Then write exactly 18 short practical steps for planning a city library. Use plain text, one step per line numbered 1. through 18. No other text.'}],
       reasoning_effort='none',max_tokens=1024,stream=True,stream_options={'include_usage':True}))
    text=''
    done=False
    finish=None
    for line in r:
        if not line.startswith(b'data:'):continue
        data=line[5:].strip()
        if data==b'[DONE]':
            done=True
            break
        packet=json.loads(data)
        if packet.get('error'):raise SystemExit('Warm-up failed')
        for ch in packet.get('choices',[]):
            if ch.get('index',0)!=0 or finish is not None:
                raise SystemExit('Unexpected choice or duplicate finish in warm-up stream')
            text+=(ch.get('delta') or {}).get('content') or ''
            finish=ch.get('finish_reason')
    if not done or finish!='stop' or not valid_warmup(text):
        raise SystemExit('Unexpected warm-up result')
    print('Warm-up passed. Verify MTP separately in the model inventory.')
