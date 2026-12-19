#!/usr/bin/env python3
"""Start an isolated, loopback-only reproduction in a new runtime directory.

This helper is for a new Linux host. The measured deployments have their
own start.sh, a GPU lease, a private SSD mirror and bwrap device isolation.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

BASE = Path(__file__).resolve().parent
PROFILE = json.loads((BASE/'profile.json').read_text(encoding='utf-8'))
# Reproduce R45's measured peak and hard limit, including file cache.
# The observed peak is a preflight floor for this profile, not a model minimum.
PEAK = 60_939_030_528
CAP = 63_959_998_464
DRAFT_BYTES = 2_786_568_256

def check(ok, reason):
    if not ok:
        raise SystemExit(reason)

def gpu_ids(raw):
    pair = [p.strip() for p in raw.split(',')]
    check(len(pair)==2 and len(set(pair))==2 and all(re.fullmatch(r'0|[1-9][0-9]*', x) for x in pair),
          'Choose two different physical GPU indices')
    def smi(opt):
        return subprocess.check_output(['nvidia-smi', opt, '--format=csv,noheader,nounits'], text=True).splitlines()
    cards = {}
    for line in smi('--query-gpu=index,uuid,name,memory.used,utilization.gpu'):
        idx, uid, name, mem, util = (a.strip() for a in line.split(','))
        if idx in pair:
            check('4090' in name and int(mem)<=32 and int(util)==0, 'Selected GPU is busy or not a 4090')
            cards[idx]=uid
    check(set(cards)==set(pair), 'Selected GPUs not found')
    busy = set(row.strip() for row in smi('--query-compute-apps=gpu_uuid'))
    check(not busy.intersection(cards.values()), 'Selected GPU has a compute client')
    return [cards[i] for i in pair]

def check_limit(cgroup, root, name):
    """Require a bounded leaf. A smaller parent limit also constrains the job."""
    limit = (cgroup/name).read_text().strip()
    check(limit.isdecimal() and PEAK <= int(limit) <= CAP,
          f'Expected hard RAM limit between {PEAK} and {CAP} bytes: {name}')
    while cgroup != root:
        cgroup = cgroup.parent
        parent = cgroup/name
        if parent.is_file():
            value = parent.read_text().strip()
            check(value == 'max' or (value.isdecimal() and int(value) >= PEAK),
                  f'Parent hard RAM limit below R45 peak of {PEAK} bytes: {name}')

def check_cgroup():
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, here = line.split(':',2)
        if '..' in Path(here).parts:
            continue
        if not controllers:
            root = Path('/sys/fs/cgroup')
            c = root/here.lstrip('/')
            limit = c/'memory.max'
            swap = c/'memory.swap.max'
            if limit.is_file() and swap.is_file():
                check_limit(c, root, limit.name)
                if swap.read_text().strip()=='0':
                    return
        elif 'memory' in controllers.split(','):
            root = Path('/sys/fs/cgroup/memory')
            c = root/here.lstrip('/')
            limit, swap, both = (c/f'memory.{k}' for k in
                                  ('limit_in_bytes','swappiness','memsw.limit_in_bytes'))
            if limit.is_file() and swap.is_file():
                check_limit(c, root, limit.name)
                if both.exists():
                    check_limit(c, root, both.name)
                if swap.read_text().strip()=='0':
                    return
    raise SystemExit('Missing effective hard RAM or swap limit. Use a delegated memory cgroup. See README.')

def check_draft(draft):
    check(draft.name == PROFILE['draft'] and draft.is_file(),
          'Expected the shared Q8_0 MTP file')
    check(draft.stat().st_size == DRAFT_BYTES,
          f'Expected the R45 MTP file to be {DRAFT_BYTES} bytes')
    try:
        with draft.open('rb') as stream:
            check(stream.read(4) == b'GGUF', 'Invalid MTP GGUF header')
    except OSError as exc:
        raise SystemExit(f'Cannot read MTP file: {exc}') from None

def check_build(icn, binary, env):
    try:
        manifest = json.loads((icn/'installation.json').read_text(encoding='utf-8'))
        version = json.loads(subprocess.check_output(
            [str(binary),'version','--json'], env=env, timeout=30))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'Cannot verify ICN installation and binary version: {exc}') from None
    check(isinstance(manifest, dict) and manifest.get('schemaVersion') == 1
          and isinstance(manifest.get('nativeBuild'), str) and manifest['nativeBuild'].strip()
          and isinstance(version, dict) and manifest['nativeBuild'] == version.get('native_build'),
          'Native build does not match installation.json')

def needs_initialization(state, cfg):
    """Never adopt another branch, a partial installation or an unrelated directory."""
    if not state.exists():
        return True
    check(state.is_dir() and state.stat().st_uid == os.geteuid()
          and state.stat().st_mode & 0o077 == 0, 'Choose a private state directory')
    if not any(state.iterdir()):
        return True
    marker, dest = state/'.branch', state/'config.json'
    reason = 'State changed or incomplete. Choose a fresh directory'
    check(all(not p.is_symlink() and p.is_file() for p in (marker, dest)), reason)
    try:
        check(marker.read_text(encoding='utf-8').strip() == PROFILE['branch']
              and json.loads(dest.read_text(encoding='utf-8')) == cfg, reason)
    except (OSError, ValueError):
        raise SystemExit(reason) from None
    return False

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for field in ('state','icn','cli','weights','draft'):
        a.add_argument('--'+field,type=Path,required=True)
    a.add_argument('--model-id',required=True)
    a.add_argument('--gpus',default='2,3')
    a.add_argument('--check',action='store_true',help='validate weights, native build, state, GPUs and memory without starting inference')
    args=a.parse_args()
    os.umask(0o077)
    state, icn, cli, weights, draft = (v.expanduser().resolve() for v in
        (args.state,args.icn,args.cli,args.weights,args.draft))
    check(sys.platform=='linux' and os.geteuid()!=0, 'Run as an ordinary Linux user')
    check(not args.state.expanduser().is_symlink(), 'Choose a private state directory')
    model=args.model_id
    check(model.startswith('local:') and not any(x.isspace() for x in model),'Use the actual local model ID')
    check(cli.is_file() and os.access(cli,os.X_OK),'Missing Magnitude 0.3.36 CLI')
    check(all((icn/d).is_dir() for d in ('runtime','catalog','bin')), 'Use a complete private ICN installation')
    binary=icn/'bin/magnitude-inference'
    check(binary.is_file() and os.access(binary,os.X_OK) and (icn/'installation.json').is_file(),
          'Missing inference binary or manifest')
    check_draft(draft)
    for name,size in PROFILE['shards'].items():
        f=weights/name
        check(f.is_file() and f.stat().st_size==size, 'Missing shard or wrong size: '+name)
    check_cgroup()
    devices=gpu_ids(args.gpus)
    dest=state/'config.json'
    cfg=dict(autoDownloadUpdates=False,contextLimits={'softCapRatio':1,'softCapMaxTokens':131072},
             devices={'mode':'custom','deviceIds':['cuda:'+u[4:] for u in devices]},
             memoryLimits={'host':{'maxBytes':60000000000}},modelIdleTimeoutMinutes=None,
             network={'enabled':False,'requireApiKey':True,'remoteApp':False,'allowedHosts':[]},
             models=dict(locations={},paths=[str(weights)],hidden=[],added={},
                         drafters={model:str(draft)},contexts={model:131072}))
    initialize = needs_initialization(state, cfg)
    check({k for k in PROFILE['env'] if not re.fullmatch('MAGNITUDE_[A-Z0-9_]+',k)}==set(),
          'Invalid environment key')
    env={k:v for k,v in os.environ.items() if not k.startswith('MAGNITUDE_')}
    env.update(PROFILE['env'])
    env.update(MAGNITUDE_MESH_LOCAL_ASSESS=model,MAGNITUDE_DEV_DATA_DIR=str(state),
               MAGNITUDE_ICN_PATH=str(icn/'installation.json'),CUDA_VISIBLE_DEVICES=','.join(devices),
               CUDA_CACHE_PATH=str(state/'cuda'),CUDA_CACHE_MAXSIZE='4294967296',
               XDG_CACHE_HOME=str(state/'cache-root'),XDG_STATE_HOME=str(state/'xdg-state'),
               DO_NOT_TRACK='1',NO_COLOR='1')
    check_build(icn, binary, env)
    if args.check:
        print('Preflight passed. No inference started.')
        return
    if initialize:
        if not state.exists():
            state.mkdir(parents=True,mode=0o700)
        check(not state.is_symlink() and needs_initialization(state, cfg),
              'State directory changed during preflight')
        with (state/'.branch').open('x') as f: f.write(PROFILE['branch']+'\n')
        with dest.open('x') as f:json.dump(cfg,f,indent=2)
    check(devices==gpu_ids(args.gpus),'GPU assignment changed')
    print(PROFILE['branch'], 'GPU',args.gpus,'loopback port',env['MAGNITUDE_DEV_PORT'],flush=True)
    os.execve(str(cli),[str(cli),'serve'],env)

if __name__=='__main__':
    main()
