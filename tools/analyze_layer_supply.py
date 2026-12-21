#!/usr/bin/env python3
"""Aggregate opt-in layer supply critical-path bounds, without conflating CPU and GPU clocks."""
import argparse,collections,json,pathlib,re
ap=argparse.ArgumentParser();ap.add_argument('directory');a=ap.parse_args();p=pathlib.Path(a.directory)
s=(p/'request.log').read_text();rows={}
rx=r'device (\d+) layer (\d+) calls (\d+) rows (\d+) cpu_jobs (\d+) pcie_groups (\d+) host_ms ([\d.]+) gpu_reach_ms ([\d.]+) cpu_rows_path_ms ([\d.]+) gpu_samples (\d+)'
for m in re.finditer(rx,s):
 d,l,c,r,j,x,h,w,g,n=m.groups();z=rows.setdefault(int(l),collections.Counter());z.update(calls=int(c),rows=int(r),jobs=int(j),pcie=int(x),host_ms=float(h),reach_ms=float(w),gpu_path_ms=float(g),gpu_samples=int(n))
v=re.findall(r'(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window',s);nr=sum(int(x[0]) for x in v);ms=sum(int(x[0])*float(x[3]) for x in v)
out={'rounds':nr,'decode_ms_from_rounded_lines':ms,'layers':{}}
for l,z in sorted(rows.items()):
 n=z['gpu_samples'];out['layers'][l]=dict(z,host_us_per_call=1000*z['host_ms']/z['calls'],gpu_path_us_per_sample=1000*z['gpu_path_ms']/n if n else None,gpu_path_percent_decode=100*z['gpu_path_ms']/ms if ms else None)
(p/'layer-summary.json').write_text(json.dumps(out,indent=2))
for l,z in out['layers'].items():
 if z['gpu_samples']:print(l, 'host us/call',round(z['host_us_per_call'],2),'GPU wait+copy/add upper bound us/sample',round(z['gpu_path_us_per_sample'],2),'percent decode',round(z['gpu_path_percent_decode'],3))
print('rounds',nr,'decode_ms',ms)
