import json
S='/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
sh=json.load(open(S+'/shots3.json'))
DROP=[38.72,66.53,61.09]   # pre-serve ball bounces / ball fed back after rally
sh=[s for s in sh if not any(abs(s['t0']+0.1-d)<0.12 or abs(s['t0']-d)<0.12 for d in DROP)]
out=[]
for s in sh:
    if out and out[-1]['rally']==s['rally'] and out[-1]['hitter']==s['hitter'] and s['t0']-out[-1]['t1']<0.25:
        o=out[-1]; o['ts']+=s['ts']; o['X']+=s['X']; o['spd']+=s['spd']; o['t1']=s['t1']
        if not o['bounce']: o['bounce']=s['bounce']
        continue
    out.append(s)
for i,s in enumerate(out): print(i+1, s['rally']+1, round(s['t0'],2), round(s['t1'],2), s['hitter'], s['v_meas'])
json.dump(out,open(S+'/shots_final.json','w'))
