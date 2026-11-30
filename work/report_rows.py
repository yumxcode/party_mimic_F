import json, sys
def rows(p, label):
    d=json.load(open(p)); out=[f'| 片段 | 类型 | 跌倒 | body mm | 平贴 % L/R | 内收 % | 滑移 p50/p95 cm（参考） | 步频 pol/ref | 速度 pol/ref | 腾空 % pol/ref | 未过 |','|---|---|---|---:|---|---:|---|---|---|---|---|']
    for r in d['clips']:
        fl=r['flat_pct']; sl=r['slip_mid_drift_cm']; sr=r['slip_ref_mid_drift_cm']; cd=r['cadence']; sp=r['speed_mps']; fp=r['flight_pct']
        fall=r['fell_at'] if r['fell_at'] is not None else '否'
        out.append(f"| `{r['clip']}` | {'训练' if r['kind']=='trained' else '留出'} | {fall} | {r['body_err_mm']:.1f} | {fl[0]:.1f}/{fl[1]:.1f} | {r['adduct_pct']:.1f} | {sl[0]:.1f}/{sl[1]:.1f}（{sr[0]:.1f}/{sr[1]:.1f}） | {cd[0]:.2f}/{cd[1]:.2f} | {sp[0]:.2f}/{sp[1]:.2f} | {fp[0]:.1f}/{fp[1]:.1f} | {', '.join(k for k,v in r['gates'].items() if not v) or '— ✓'} |")
    out.append(f"\n**{label}：{sum(1 for r in d['clips'] if r['pass'])}/{len(d['clips'])} 通过**（训练 {sum(1 for r in d['clips'] if r['pass'] and r['kind']=='trained')}/{sum(1 for r in d['clips'] if r['kind']=='trained')}，留出 {sum(1 for r in d['clips'] if r['pass'] and r['kind']!='trained')}/{sum(1 for r in d['clips'] if r['kind']!='trained')}）\n")
    return '\n'.join(out)
for p,label in zip(sys.argv[1::2], sys.argv[2::2]): print(rows(p,label)); print()
