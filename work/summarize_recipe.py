import json, glob, collections, sys
suf=sys.argv[1] if len(sys.argv)>1 else 'w7'
rows=[]
for gj in sorted(glob.glob(f'work/umr_pm_rec/{suf}/_gates/**/*.json', recursive=True)):
    g=json.load(open(gj)); r=json.load(open(gj.replace('_gates/','').replace('.json','.npz.json')))
    meta=json.load(open(gj.replace(f'work/umr_pm_rec/{suf}/_gates/','work/umr_pm/').replace('.json','.npz.json')))
    fails=[k for k in ['ground','self_penetration','joint_limits','joint_velocities','root_height','continuity'] if not g[k]['pass']]
    if not g['foot_flatness']['pass']: fails.append('flat')
    if not g['arm_quality']['pass']: fails.append('arm')
    if not g['stance_openness']['pass']: fails.append('stance')
    rows.append((gj.split('_gates/')[1][:-5], g['overall_pass'], fails, meta['duration_s'], meta['speed_mps']['mean'], meta['speed_mps']['p95'], g['foot_flatness']['left']['flat_pct'], g['foot_flatness']['right']['flat_pct'], g['stance_openness']['both_hiproll_adducted']['pct'], g['stance_openness']['ds_gap_over_hipw']['mean'], g['stance_openness']['double_support_frames'], g['arm_quality']['any_sat_pct'], {k[:6]:round(v,1) for k,v in g['arm_quality']['wrist_rom_pct'].items()}, [(a[:12],round(b,0)) for a,b,c in g['joint_velocities']['exceeding']], round(g['self_penetration']['min_pair_distance_m'],3), round(g['ground']['min_foot_z_m'],3)))
np_=sum(1 for r in rows if r[1]); print(f'PASS {np_}/{len(rows)}')
cnt=collections.Counter(f for r in rows for f in r[2]); print('fail counts', dict(cnt))
print(f"{'clip':58s} P fails | dur v p95 | flatL flatR adduct ds dsF | arm wristrom | vel | self gr")
for r in rows:
    print(f"{r[0][-58:]:58s} {int(r[1])} {','.join(r[2]):18s} | {r[3]:5.1f} {r[4]:4.2f} {r[5]:4.2f} | {r[6]:5.1f} {r[7]:5.1f} {r[8]:4.1f} {r[9]:4.2f} {r[10]:3d} | {r[11]:4.1f} {r[12]} | {r[13]} | {r[14]} {r[15]}")
