import sys, json
sys.path.insert(0, '/home/zxsun/BetaBattery/scratch')
import numpy as np
import dev_stage1_upgrade_study as S

dev, dev_set = S.load_dev_cells()
hist = S.load_dev_histories(dev_set)
ds = S.load_development_experimental_fade_dataset('data', split_path='configs/internal/sbi_0p1c_real_split.json')
ret = S.load_dev_retention(dev_set)
qv = S.load_dev_qv(dev_set)
relax = S.load_dev_relaxation(dev_set, hist)
enr, _ = S.extract_all_causal_features(ds['rows'], hist, ret, {k: S._single_qv_stats(q, v) for k, (q, v, _c) in qv.items()}, relax)
enr = S.enrich_deep(enr, hist, ret, qv)
cell_ids = np.array([r['cell_id'] for r in enr])
y_ah = np.array([r['delta_q_obs_ah'] for r in enr])
rpts = np.array([r['start_rpt_cycle'] for r in enr])
pool_h = S.load_pool_h_only(dev_set)
ctx30 = set(pool_h.keys())

curated20 = [
    "is_protocol_D", "is_protocol_H", "start_rpt_cycle", "prior_fade_rate", "sev_delta",
    "consec_same_curr_proto", "qv_q_lt_35", "qv_dq_lt_35", "qv_fade_lo_share", "qv_dv_mean",
    "qv_d_ic_max", "r1c_pol_gap_r", "r1c_d_pol_gap", "r1c_slope_late", "r1c_accel_late_mid",
    "r1c_next_fade_linear", "r1c_next_fade_quad", "r1c_next_fade_tail",
    "sev_delta_prior_fade", "r1c_knee_depth",
]
X = S.assemble_matrix(enr, curated20)
out = {}
for t in ['resid', 'ratio']:
    y_t, pf = S.target_transform(t, enr)
    for fam in ['ExtraTrees', 'HistGBR', 'GBR_L1']:
        p_t, ch, imps = S.run_nested_loo(X, y_t, cell_ids, fam, pf)
        p_ah = S.inverse_target(t, p_t, pf)
        m = S.subset_metrics(p_ah, y_ah, cell_ids, rpts, ctx30)
        rec = {'all_170': m['all_170'], 'phase2b_30': m['phase2b_30'], 'p1_6': m['p1_6']}
        out[f'{t}|{fam}'] = rec
        print('%s %s curated20 MAE=%.3f med=%.2f <5:%d/170 p1_6=%.2f 30ctx=%.2f' % (
            t, fam, m['all_170']['mae_mah'], m['all_170']['median_abs_mah'],
            m['all_170']['lt_5_mah_count'], m['p1_6']['mae_mah'], m['phase2b_30']['mae_mah']))
json.dump(out, open('/home/zxsun/BetaBattery/results/issue-33-digital-twin/round2/final20_confirm.json', 'w'), indent=2)
print('saved final20_confirm.json')
