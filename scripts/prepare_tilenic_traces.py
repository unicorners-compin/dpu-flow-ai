"""Freeze CPU-generated service traces with measured and synthetic parts identified."""
import argparse,hashlib,json,math,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BIN_NS=20_000_000
COMMIT='6138081113601ab74d145931616384b0eb7a77b0'

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def uma_quantities(height,distance,fc=2.0):
    require(30<=height<=90 and 200<=distance<=1500 and fc==2.0,'UMa parameter domain')
    d3=math.hypot(distance,height-25.0)
    los=28.0+22.0*math.log10(d3)+20.0*math.log10(fc)
    nlos=-17.5+(46.0-7.0*math.log10(height))*math.log10(d3)+20.0*math.log10(40*math.pi*fc/3)
    return dict(d3_m=d3,los_pl_db=los,nlos_pl_db=nlos,los_sigma_db=4.64*math.exp(-0.0066*height),nlos_sigma_db=6.0)

def zero_runs(rates):
    runs=[];begin=None
    for i,value in enumerate([*rates,1]):
        if value==0 and begin is None:begin=i
        if value!=0 and begin is not None:
            runs.append(dict(start_bin=begin,end_bin=i,duration_ns=(i-begin)*BIN_NS));begin=None
    return runs

def scaled_empirical(path,target,seconds):
    stamps=np.loadtxt(path,dtype=np.int64,ndmin=1)
    require(len(stamps)>1 and np.all(stamps>=0) and np.all(stamps[1:]>=stamps[:-1]),'invalid timestamp trace')
    span=seconds*1000;require(int(stamps[-1])+1>=span,'source trace too short; never wrap silently')
    gap_index=int(np.argmax(np.diff(stamps)))
    start=max(0,min(int(stamps[gap_index])+1-20000,int(stamps[-1])+1-span))
    start=start//20*20
    picked=stamps[(stamps>=start)&(stamps<start+span)]-start
    counts=np.bincount(picked//20,minlength=seconds*50)
    raw=counts.astype(np.int64)*600000 # 1500-byte opportunities per 20ms.
    active=raw>0;require(active.any(),'empty measured interval')
    desired=target*len(raw);minimum=int(active.sum())*50000;maximum=int(active.sum())*2000000
    require(minimum<=desired<=maximum,'target mean not achievable while preserving zero bins')
    low,high=0.0,1.0
    def transform(factor):return np.where(active,np.clip(np.rint(raw*factor),50000,2000000),0).astype(np.int64)
    while int(transform(high).sum())<desired:high*=2
    for _ in range(80):
        middle=(low+high)/2
        if int(transform(middle).sum())<desired:low=middle
        else:high=middle
    rates=transform((low+high)/2)
    residual=desired-int(rates.sum());before=rates.copy()
    # Integer-bps rounding correction only. Preserve every zero and the bounds.
    require(abs(residual)<=len(rates),'unexpected large rounding residual')
    direction=1 if residual>0 else -1
    for i in np.flatnonzero(active):
        if not residual:break
        if (direction>0 and rates[i]<2000000) or (direction<0 and rates[i]>50000):
            rates[i]+=direction;residual-=direction
    require(residual==0 and np.array_equal(rates==0,raw==0),'zero/mean preservation failed')
    return rates.tolist(),dict(kind='capacity-scaled measured-shape replay',source_sha256=sha(path),source_commit=COMMIT,source_start_ms=start,source_span_ms=span,source_opportunity_bytes=1500,source_clock_resolution_ms=1,selection='first maximum measured inter-opportunity gap, with up to 20s preceding context; no image outcomes',transform='zero stays zero; nonzero clip(round(raw_bps*factor),50000,2000000); <=1bps integer rounding correction per bin',factor=(low+high)/2,rounding_adjusted_bins=int(np.count_nonzero(rates-before)),target_mean_bps=target,raw_mean_bps=float(raw.mean()),artificial_outages_added=False,measured_zero_runs=zero_runs(raw.tolist()))

def uav_trace(obstructed,seconds,seed):
    require(seconds>=100,'UAV flight must cover takeoff/obstruction/recovery phases')
    rng=np.random.default_rng(seed);normal=rng.normal(size=seconds*50+2);random=rng.random(seconds*50)
    state=0;z=float(normal[0]);draw=1;distance_since_shadow=0.0;previous=None;rates=[];details=[]
    for i in range(seconds*50):
        t=i/50.0;h=30+60*min(t/30,1) if obstructed else 60.0
        d=200+1300*math.sin(math.pi*t/seconds)**2
        # Avoid binary floating endpoints slightly exceeding the declared range.
        d=min(1500.0,max(200.0,d));h=min(90.0,max(30.0,h));q=uma_quantities(h,d)
        if previous is not None:distance_since_shadow+=math.hypot(d-previous[0],h-previous[1])
        if distance_since_shadow>=25:
            z=float(normal[draw]);draw+=1;distance_since_shadow%=25
        previous=(d,h)
        in_obstruction=30<=t<85
        if not obstructed or not in_obstruction:state=0
        elif i==1500:state=1
        elif state and random[i]<.002:state=0
        elif not state and random[i]<.10:state=1
        pl=q['nlos_pl_db'] if state else q['los_pl_db']
        sigma=q['nlos_sigma_db'] if state else q['los_sigma_db']
        shadow=z*sigma
        # Fixed link-budget mapping, not an LTE MCS/BLER simulator.
        bandwidth=2_000_000;efficiency=.8;eirp_dbm=15.0;noise_dbm=-174+10*math.log10(bandwidth)+7
        sinr_db=eirp_dbm-pl-shadow-noise_dbm
        capacity=efficiency*bandwidth*math.log2(1+10**(sinr_db/10)/2.0)
        outage=bool(obstructed and ((48<=t<48.4) or (73<=t<73.7)))
        rate=0 if outage else min(10_000_000,max(0,int(round(capacity))))
        rates.append(rate);details.append(dict(bin=i,height_m=h,d2d_m=d,los=not bool(state),pathloss_db=pl,shadow_db=shadow,noise_dbm=noise_dbm,sinr_db=sinr_db,outage=outage))
    return rates,dict(kind='TR36.777-UMa large-scale laws plus explicitly specified service mapping',standard='3GPP TR36.777 V15.0.0 (2017-12)',standard_url='https://www.3gpp.org/ftp/Specs/archive/36_series/36.777/36777-f00.zip',standard_zip_sha256='c32c2f38aeda9ef0005407ebe15edfbb719cf6fdad0f45f3c81224c76fb11d4b',standard_parts=['Table B-2 UMa aerial LOS/NLOS pathloss','Table B-3 height-dependent LOS sigma and 6dB NLOS sigma','A.2.4 25m distance-triggered shadow redraw'],fast_fading='not included: large-scale service trajectory',research_extensions=['time-varying altitude','time-varying LOS/NLOS Markov obstruction','two explicit 400/700ms zero-service outages'] if obstructed else [],baseline_los_policy='LOS remains fixed for U1 as A.2.3; U2 transitions are an explicit extension',seed=seed,obstruction_interval_s=[30,85] if obstructed else None,markov_per20ms={'good_to_bad':.10,'bad_to_good':.002} if obstructed else None,link_budget=dict(bandwidth_hz=2000000,efficiency=.8,eirp_dbm=15,noise_figure_db=7,snr_gap_linear=2,cap_bps=10000000),radio_details=details)

def prepare(output,source_dir=None,download=False,seconds=120):
    output.mkdir(parents=True,exist_ok=False)
    source_meta=json.loads((ROOT/'results/issue-24/artifacts/review-experiments-20261021/trace-source.json').read_text())
    require(source_meta['commit']==COMMIT,'source version mismatch')
    sources=source_dir or output/'sources';sources.mkdir(parents=True,exist_ok=True);prepared=[]
    for name,target,filename in [('E1-250k',250000,'uplink-4g-no-cross-subway.pps'),('E2-1M',1000000,'uplink-4g-no-cross-times')]:
        row=next(r for r in source_meta['files'] if r['name']==filename);path=sources/filename
        if not path.exists():
            require(download,'Missing raw trace; pass --download or --source-dir')
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':'http://192.168.0.5:20171'}))
            with opener.open(row['url'],timeout=90) as response:data=response.read()
            require(hashlib.sha256(data).hexdigest()==row['sha256'] and len(data)==row['bytes'],'download identity mismatch')
            with path.open('xb') as f:f.write(data)
        require(sha(path)==row['sha256'] and path.stat().st_size==row['bytes'],'raw trace identity mismatch')
        rates,meta=scaled_empirical(path,target,seconds);meta['source_url']=row['url'];prepared.append((name,rates,meta))
    for name,obstructed,seed in [('U1-3GPP-LOS',False,3677701),('U2-3GPP-Obstructed',True,3677702)]:
        rates,meta=uav_trace(obstructed,seconds,seed);prepared.append((name,rates,meta))
    entries=[]
    for name,rates,meta in prepared:
        path=output/(name+'.json');runs=zero_runs(rates);obj=dict(trace_id=name,bin_ns=BIN_NS,rates_bps=rates,metadata=meta,statistics=dict(bins=len(rates),mean_bps=sum(rates)/len(rates),min_bps=min(rates),max_bps=max(rates),zero_runs=runs,max_zero_run_ns=max((r['duration_ns'] for r in runs),default=0)))
        with path.open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
        entries.append(dict(trace_id=name,path=path.name,sha256=sha(path),bytes=path.stat().st_size,statistics=obj['statistics']))
    manifest=dict(status='CPU-prepared; not deployed',bin_ns=BIN_NS,seconds=seconds,traces=entries,hardware_access=False,phase_rule='SHA256(trace_id NUL canonical_cluster) -> first-half (0..60s) phase; freeze before outcomes',zero_holes='Empirical holes preserved exactly; no artificial measured holes')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source-dir',type=Path);p.add_argument('--download',action='store_true');p.add_argument('--seconds',type=int,default=120);a=p.parse_args();print(json.dumps(prepare(a.output,a.source_dir,a.download,a.seconds),indent=2))
