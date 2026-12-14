#!/usr/bin/env python3
import argparse,pathlib,re,json,collections
ap=argparse.ArgumentParser();ap.add_argument('directory');a=ap.parse_args();p=pathlib.Path(a.directory);s=(p/'request.log').read_text()
rx=r'device (\d+) layer (\d+) T (\d+) gu (\d+) down (\d+) calls (\d+) groups (\d+) entries (\d+) gu_ms ([\d.]+) quant_ms ([\d.]+) down_ms ([\d.]+) hc_ms ([\d.]+) proj_ms ([\d.]+)'
rows=[];agg=collections.defaultdict(collections.Counter)
for m in re.finditer(rx,s):
 d,l,t,g,q,c,n,e,*times=m.groups();r=dict(device=int(d),layer=int(l),T=int(t),gu=int(g),down=int(q),calls=int(c),groups=int(n),entries=int(e))
 for k,v in zip(['gu_ms','quant_ms','down_ms','hc_ms','proj_ms'],times):r[k]=float(v)
 rows.append(r);z=agg[g+'/'+q]
 for k in ['calls','groups','entries','gu_ms','quant_ms','down_ms','hc_ms','proj_ms']:z[k]+=r[k]
 printline=False
out={'rows':rows,'by_format':dict(agg)};(p/'compute-summary.json').write_text(json.dumps(out,indent=2))
for k,z in sorted(agg.items(),key=lambda x:-x[1]['gu_ms']):print(k,dict(z))
print('totals',{k:round(sum(r[k] for r in rows),3) for k in ['gu_ms','quant_ms','down_ms','hc_ms','proj_ms']})
