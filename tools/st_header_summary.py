import json,struct,sys,os,re,collections
d=sys.argv[1]
files=sorted(f for f in os.listdir(d) if f.endswith('.safetensors'))
T={}
for f in files:
    with open(os.path.join(d,f),'rb') as fh:
        n=struct.unpack('<Q',fh.read(8))[0]; h=json.loads(fh.read(n))
    meta=h.pop('__metadata__',None)
    if meta and f==files[0]: print('META',str(meta)[:600])
    for k,v in h.items(): T[k]=(v['dtype'],tuple(v['shape']),f,v['data_offsets'][1]-v['data_offsets'][0])
json.dump({k:[v[0],list(v[1]),v[2],v[3]] for k,v in T.items()},open(sys.argv[2],'w'))
print('ntensors',len(T),'bytes',sum(v[3] for v in T.values()))
# pattern summary
pat=collections.OrderedDict()
for k,v in T.items():
    p=re.sub(r'\.\d+\.','.N.',k); p=re.sub(r'\.\d+$','.N',p); p=re.sub(r'_\d+\b','_N',p)
    key=(p,v[0],v[1])
    e=pat.setdefault(key,[0,0]); e[0]+=1; e[1]+=v[3]
for (p,dt,sh),(c,b) in pat.items(): print(f'{c:6d} {b/2**20:10.1f}MiB {dt:5s} {str(sh):28s} {p}')
