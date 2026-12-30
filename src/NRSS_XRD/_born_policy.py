"""Alpha2. Pure Python policy for scoped Born dispatch and offline scoring.

Vendor this module with the child. No CUDA import, timers, global writes or I/O.
Live probes, physics validation, atomic publication and the kernel call belong
in the installed adapter. Objects here are plain JSON-compatible values.
"""
from hashlib import sha256
import json
import math
from statistics import median

ARM = {'numpy-CGAU': ('gaussian_pair','gaussian_fast'),
       'cupy-R': ('explicit','harmonic'),
       'cupy-CGAU': ('gaussian_pair','gaussian_fast'),
       'cupy-CEXP': ('exponential_pair','exponential_fast')}
ROLES = ('primary','held_out','sentinel')
SCHEMA = 'born-alpha2-v1'
CAPS = dict(peak=1.e-9, weak_scaled=1.e-11, weak_abs=1.e-8,
            resolved=1.e-7, integrated=1.e-9)
ROT = dict(amplitude=1.e-10, same_interpolant=1.e-10, imaginary=1.e-11)


def need(test, why):
    if not test:
        raise ValueError(why)


def digest(value):
    b=json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
    return sha256(b).hexdigest()


def is_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def real(x):
    return type(x) in (float,int) and math.isfinite(x)


def allowance(initial, cap=None):
    """All quantities are bytes, with initial measured before this job."""
    need(type(initial) is int and initial>0,'missing initial headroom')
    limit=initial*4//5
    if cap is not None:
        need(type(cap) is int and cap>=0,'bad caller ceiling')
        limit=min(limit,cap)
    return limit


def headroom(row, device=False):
    """Count current residency once. free is instantaneous net headroom.
    extra excludes any directly reusable resident space. A peak has extra=0.
    """
    cap=allowance(row['initial'],row.get('cap'))
    live=row['current']
    for k in ('current','free','extra'):
        need(type(row[k]) is int and row[k]>=0,'bad bytes '+k)
    if device:
        need(all(type(row[k]) is int for k in ('live','reserved')) and
             0<=row['live']<=row['reserved']<=live,'device accounting')
    return min(cap-live,row['free']*4//5)-row['extra']


def fits(memory, gpu):
    need(set(memory)==({'host','device'} if gpu else {'host'}),'incomplete resources')
    for resource,row in memory.items():
        need(headroom(row,resource=='device')>=0,resource+' headroom')
    return True


def parity(key, errors):
    """Worst error over every required slice. No free scale or fitted gain."""
    limits={**CAPS,**(ROT if key=='cupy-R' else {})}
    need(key in ARM and set(errors)==set(limits),'missing metric')
    for name,cap in limits.items():
        v=errors[name]
        need(real(v) and 0<=v<=cap,'physics '+name)
    return True


def ratios(pairs,n):
    """Pairs are [order, control_seconds, candidate_seconds] in acquisition order."""
    need(len(pairs)==n and sorted(p[0] for p in pairs)==['AB']*(n//2)+['BA']*(n//2),
         'unbalanced or wrong pair count')
    result=[]
    for _,a,b in pairs:
        need(real(a) and real(b) and a>0 and b>0 and real(a/b),'invalid timing')
        result.append(a/b)
    return result


def screen(pilot):
    need(set(pilot)==set(ROLES),'pilot roles')
    r={k:ratios(v,4) for k,v in pilot.items()}
    if min(r['primary'])>=1.20 and min(r['held_out']+r['sentinel'])>=1:
        return 'lead'
    if min(map(median,r.values()))<.95:
        return 'drop'
    return 'extend'


def timing(pilot,confirm):
    """A heuristic for local activation, with a separate confirmation block."""
    tag=screen(pilot)
    if tag=='drop':
        need(not confirm,'late testing of a dropped path')
        return False
    need(set(confirm)==set(ROLES),'confirmation roles')
    for k in ROLES:
        a=ratios(pilot[k],4)
        b=ratios(confirm[k],2 if tag=='lead' else 4)
        if min(b)<.98 or median(b)<(1.10 if k=='primary' else 1.00):
            return False
        if median(a+b)<(1.15 if k=='primary' else 1.00):
            return False
        # Both acquisition orders must agree on the direction for primary.
        if k=='primary' and any(median([x/y for o,x,y in confirm[k] if o==w])<=1
                                for w in ('AB','BA')):
            return False
    return True


def valid_entry(e):
    k=e['key']
    need(k in ARM and e['method']==ARM[k][1],'route')
    need(set(e)=={'key','method','wheel','environment','plan','buckets','evidence'},'schema')
    need(all(is_hash(e[f]) for f in ('wheel','environment','plan','evidence')),'binding')
    b=e['buckets']
    need(isinstance(b,list) and 0<len(b)<=3 and len(set(b))==len(b)
         and all(is_hash(x) for x in b),'buckets')
    return True


def profile(wheel, entries):
    need(is_hash(wheel),'wheel')
    need(len({e['key'] for e in entries})==len(entries),'duplicate route')
    need(all(valid_entry(e) and e['wheel']==wheel for e in entries),'mixed build')
    body={'schema':SCHEMA,'wheel':wheel,'entries':sorted(entries,key=lambda e:e['key'])}
    return dict(body,checksum=digest(body))


def select(record, *, key, wheel, environment, bucket, plan, eligible, memory, automatic=True):
    """Return a proposal and reason. None means keep the existing resolver.
    Call after normal argument validation. Honor the caller's explicit requests.
    Confirm live resources separately before committing work.
    """
    if automatic is not True or eligible is not True or key not in ARM:
        return None,'explicit-or-ineligible'
    if not record:
        return None,'inactive'
    try:
        if record!=profile(wheel,record['entries']):
            return None,'invalid-profile'
        for e in record['entries']:
            if e['key']!=key:
                continue
            if environment!=e['environment'] or plan!=e['plan'] or bucket not in e['buckets']:
                return None,'outside-calibration'
            fits(memory,key.startswith('cupy-'))
            return e['method'],'qualified'
        return None,'unqualified'
    except (KeyError,TypeError,ValueError,OverflowError,RecursionError):
        return None,'invalid-profile-or-headroom'


def payload_digest(package_dir):
    """Digest the install once per process on first eligible call."""
    from pathlib import Path
    root=Path(package_dir)
    files={p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest()
           for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    need(files and '__init__.py' in files,'installed payload')
    return digest(files)


def private_path(prefix):
    from pathlib import Path
    return Path(prefix)/'share'/'nrss_xrd'/'born-alpha2.json'


def read_private(prefix,package_dir,version):
    """Load the profile only for an unchanged verified local installation.

    Cache the result only until the file is replaced/removed or disable is set.
    Never import code named by a profile. This is an integrity check for a
    trusted private install, not authentication against a malicious writer.
    """
    from pathlib import Path
    try:
        p=private_path(prefix)
        if not p.is_file() or p.stat().st_size>65536:
            return None
        obj=json.loads(p.read_bytes())
        if obj['prefix']!=str(Path(prefix).resolve()) or obj['version']!=version:
            return None
        if not Path(package_dir).resolve().is_relative_to(Path(prefix).resolve()):
            return None
        if obj['payload']!=payload_digest(package_dir):
            return None
        expected=profile(obj['wheel'],obj['profile']['entries'])
        if expected==obj['profile'] and obj['checksum']==digest({k:v for k,v in obj.items() if k!='checksum'}):
            return expected
    except (OSError,ValueError,KeyError,TypeError,OverflowError,RecursionError):
        pass
    return None


def host_available(job_remaining=None, proc='/proc', cgroup='/sys/fs/cgroup'):
    """Remaining Linux job headroom. cgroup is the cgroup2 mount root.

    Supply any independent scheduler/parent remaining allocation. A supervisor
    handles other layouts. Never treat unreadable finite limits as unlimited.
    """
    from pathlib import Path
    p=Path(proc)
    fields=(p/'meminfo').read_text().splitlines()
    line,=[s for s in fields if s.startswith('MemAvailable:')]
    _,value,unit=line.split()
    need(unit=='kB','unexpected host units')
    bounds=[int(value)*1024]
    if job_remaining is not None:
        need(type(job_remaining) is int and job_remaining>=0,'bad job headroom')
        bounds.append(job_remaining)
    root=Path(cgroup).resolve()
    need((root/'cgroup.controllers').exists(),'requires mapped cgroup v2')
    rows=(p/'self'/'cgroup').read_text().splitlines()
    rel,=[s[3:] for s in rows if s.startswith('0::')]
    here=(root/rel.lstrip('/')).resolve()
    need(here.is_relative_to(root) and here.is_dir(),'unmapped cgroup')
    while True:
        for field in ('memory.max','memory.high'):
            f=here/field
            if here==root and not f.exists():
                continue
            value=f.read_text().strip()
            if value!='max':
                bounds.append(max(0,int(value)-int((here/'memory.current').read_text())))
        if here==root:
            break
        here=here.parent
    return min(bounds)
