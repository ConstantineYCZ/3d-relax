"""Verify the completed soft-KL cohort and export a compact desktop report."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from run_sunnybrook_soft_cohort import OUT


def main():
    completed = json.loads((OUT/'COMPLETE.json').read_text())
    assert completed['cases']==43 and completed['views']==91
    summary = pd.read_csv(OUT/'adaptation_summary.csv')
    assert len(summary)==summary.patient_id.nunique()==43
    view = pd.read_csv(OUT/'per_view_metrics.csv')
    assert len(view)==273
    assert not view.duplicated(['patient_id','method','view']).any()
    for row in summary.itertuples():
        history = pd.read_csv(OUT/row.patient_id/'training_log.csv')
        assert len(history)==row.epochs and row.epochs<=300
        assert np.isfinite(history.ai_seconds).all() and (history.ai_seconds>0).all()
        np.testing.assert_allclose(history.ai_seconds.sum(),row.ai_seconds_total,rtol=1e-9)
        np.testing.assert_allclose(history.loc[history.epoch<=row.best_epoch,'ai_seconds'].sum(),row.ai_seconds_to_best,rtol=1e-9,atol=1e-8)
        for method in ('ReLAX_direct','ReLAX_soft_adapted','ReLAX_structure_selected'):
            image = nib.load(OUT/row.patient_id/f'{method}.nii.gz')
            assert image.shape==(128,128,60)
            assert np.isfinite(image.affine).all()
            assert set(np.unique(np.asarray(image.dataobj))) <= {0,1,2,3}
            np.testing.assert_allclose(image.header.get_zooms()[:2],[1,1],atol=1e-6)
    metrics = pd.read_csv(OUT/'final_metric_summary.csv')
    timing = pd.read_csv(OUT/'final_timing_summary.csv')
    case = pd.read_csv(OUT/'per_case_metrics.csv')
    qc = pd.read_csv(OUT/'structure_qc.csv')
    invalid = pd.read_csv(OUT/'invalid_metrics.csv')
    notes = [
        '43-case Sunnybrook soft probability KL adaptation; maximum 300 epochs, patience 20, min_delta 0.0001.',
        'Full SR parameters updated; segmentation/MC frozen. No HR GT, deformation, atlas, or extra smoothing.',
        'Corrected LAX labels, prior conflict-aware supervised views, and historical selected baseline folds retained.',
        'Metrics: exported hard-volume LAX reslice; LV/MYO; HD95-min in mm, not conventional symmetric HD95.',
        'These are coverage-aware LAX metrics, not independent 3D HR accuracy. Some views also supervise adaptation.',
        'Primary time: complete executed finetune optimization intervals. Secondary: cumulative time to best LAX checkpoint.',
        'CUDA elapsed intervals include forward/loss/backward/parameter updates; exclude loading, baseline inference, transfers, separate evaluation, QC, IO.',
        'CUDA interval is not a kernel-busy-time profiler sum; residual framework synchronization may remain.',
        'Statistics: views averaged per case, then mean and sample SD across cases (ddof=1); invalid values explicitly recorded.',
        'Structure-selected output is supplementary and can fall back to baseline. The primary output is ReLAX_soft_adapted.',
        'Timing logs and all 129 NIfTI outputs checked. No claim of resolved 3D anatomical quality.',
        f'Output directory: {OUT}',
    ]
    lines = notes + ['','METRICS']
    for row in metrics.itertuples():
        lines.append(f'{row.method} | {row.metric}: {row.mean:.2f} +/- {row.sd:.2f} (n={row.n})')
    lines.append('\nTIMING')
    for row in timing.itertuples():
        lines.append(f'{row.metric}: {row.mean:.2f} +/- {row.sd:.2f} (n={row.n})')
    (OUT/'RESULTS.txt').write_text('\n'.join(lines))
    desktop = Path.home()/'Desktop/Sunnybrook_Soft_Probability_20261026'
    desktop.mkdir(exist_ok=True)
    (desktop/'RESULTS.txt').write_text('\n'.join(lines))
    with pd.ExcelWriter(desktop/'Sunnybrook_soft_probability_results.xlsx') as writer:
        for name,frame in [('metrics_mean_sd',metrics),('time_mean_sd',timing),('per_case_metrics',case),('per_case_timing',summary),('per_view_metrics',view),('structure_qc',qc),('invalid_values',invalid),('protocol',pd.DataFrame({'notes':notes}))]:
            frame.to_excel(writer,sheet_name=name,index=False)
    print('\n'.join(lines),flush=True)
    print(f'Desktop report: {desktop}',flush=True)


if __name__=='__main__':
    main()
