"""43-case SR adaptation with spatial soft-probability KL anchoring."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy import ndimage
from run_sunnybrook_1mm_four_methods import ROOT, base, make_sample, score, save_and_measure

PREVIOUS = ROOT/'SUNNY BOOK/lax_conflict_aware_adaptation_20261026'
OUT = ROOT/'SUNNY BOOK/lax_soft_probability_43cases_20261026'
INPUTS = ROOT/'SUNNY BOOK/lr_1mm_hardce_300ep_patience20_20261025/input_manifest.csv'


def spatial_weight(sample, batch, target, views, device):
    depth,height,width = target.shape[-3:]
    zz,yy,xx = np.indices((depth,height,width))
    affine = sample['meta']['sax_hr_seg']['affine'].numpy()
    world = affine @ np.stack([yy.ravel(),xx.ravel(),zz.ravel(),np.ones(zz.size)])
    near = np.zeros(zz.size,np.float32)
    for view in views:
        plane = base.real._view_affine(batch,view)
        coords = np.linalg.inv(plane) @ world
        normal = np.cross(plane[:3,0],plane[:3,1])
        normal /= np.linalg.norm(normal)
        distance = np.abs(normal @ (world[:3]-plane[:3,3,None]))
        height,width = base.real._target_dhw(batch,view,device).shape[-2:]
        valid = (coords[0]>=0)&(coords[0]<=height-1)&(coords[1]>=0)&(coords[1]<=width-1)
        near = np.maximum(near,np.exp(-.5*(distance/5.)**2)*valid)
    return torch.tensor((.25+1.75*(1-near)).reshape(target.shape[-3:]),device=device,dtype=torch.float32)[None]


def quality(label, initial):
    for c in (1,2):
        mask = label==c
        cc,_ = ndimage.label(mask,np.ones((3,3,3)))
        sizes = np.bincount(cc.ravel())[1:]
        fraction = 1-sizes.max()/sizes.sum() if sizes.size else 1.
        ratio = abs(mask.sum()/max((initial==c).sum(),1)-1)
        if (sizes>=20).sum()>1 or fraction>.01 or ratio>.2:
            return False
    return True


def aggregate(expected):
    complete = [OUT/pid/'COMPLETE.json' for pid in expected]
    summaries = [json.loads(p.read_text()) for p in complete if p.exists()]
    pd.DataFrame(summaries).to_csv(OUT/'adaptation_summary.csv',index=False)
    if len(summaries)!=len(expected):
        return
    metrics = pd.concat([pd.read_csv(OUT/pid/'per_view_metrics.csv') for pid in expected],ignore_index=True)
    metrics.to_csv(OUT/'per_view_metrics.csv',index=False)
    columns = ['dice_lv','dice_myo','mean_dice_lv_myo','hd95_lv_mm','hd95_myo_mm','mean_hd95_lv_myo_mm']
    invalid = []
    for col in columns:
        bad = ~np.isfinite(metrics[col])
        for _,row in metrics.loc[bad].iterrows():
            invalid.append(dict(patient_id=row.patient_id,method=row.method,view=row['view'],metric=col,value=str(row[col])))
        metrics.loc[bad,col] = np.nan
    pd.DataFrame(invalid,columns=['patient_id','method','view','metric','value']).to_csv(OUT/'invalid_metrics.csv',index=False)
    # Average finite classes within each view, then views within case, then cases.
    metrics['mean_dice_lv_myo'] = metrics[['dice_lv','dice_myo']].mean(axis=1)
    metrics['mean_hd95_lv_myo_mm'] = metrics[['hd95_lv_mm','hd95_myo_mm']].mean(axis=1)
    percase = metrics.groupby(['patient_id','method'])[columns].mean().reset_index()
    percase.to_csv(OUT/'per_case_metrics.csv',index=False)
    rows = []
    for method,frame in percase.groupby('method'):
        for col in columns:
            rows.append(dict(method=method,metric=col,n=int(frame[col].count()),mean=float(frame[col].mean()),sd=float(frame[col].std(ddof=1))))
    pd.DataFrame(rows).to_csv(OUT/'final_metric_summary.csv',index=False)
    timings = pd.DataFrame(summaries)
    timing = pd.DataFrame([dict(metric=col,n=int(timings[col].count()),mean=timings[col].mean(),sd=timings[col].std(ddof=1)) for col in ['ai_seconds_total','ai_seconds_to_best','epochs']])
    timing.to_csv(OUT/'final_timing_summary.csv',index=False)
    qc = pd.concat([pd.read_csv(OUT/pid/'structure_qc.csv') for pid in expected],ignore_index=True)
    qc.to_csv(OUT/'structure_qc.csv',index=False)
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(cases=len(expected),views=int(metrics[metrics.method.eq('ReLAX_soft_adapted')].shape[0]),invalid_values=len(invalid)),indent=2))
    print('FINAL METRICS\n'+pd.DataFrame(rows).to_string(index=False),flush=True)
    print('FINAL TIMING\n'+timing.to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if OUT.exists() and not args.resume:
        raise RuntimeError('Output exists; explicit --resume required')
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'COMPLETE.json').exists():
        raise RuntimeError('Completed cohort already exists')
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    protocol = json.loads((PREVIOUS/'protocol.json').read_text())
    data = pd.read_excel(PREVIOUS/'frozen_datalist.xlsx')
    assert len(data)==43 and data.Patient_ID.nunique()==43 and int(data.n_available_views.sum())==91
    assert data.loc[data.Patient_ID.eq('SC-HF-NI-15'),'available_views'].iloc[0]=='3ch'
    inputs = pd.read_csv(INPUTS).rename(columns={'resampled_seg':'lr_seg'}).set_index('patient_id')
    old = pd.read_csv(PREVIOUS/'adaptation_summary.csv').set_index('patient_id')
    hashes = json.loads((PREVIOUS/'input_hashes.json').read_text())
    for entry in hashes:
        source = Path(entry['source'])
        frozen = PREVIOUS/'inputs'/entry['case']/source.name
        for path in (source,frozen):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256'], f'Input changed: {path}'
        destination = OUT/'inputs'/entry['case']/source.name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(frozen,destination)
    for index,case in data.iterrows():
        for view in ('2ch','3ch','4ch'):
            for kind in ('image','seg'):
                col = f'lax_{view}_{kind}'
                path = OUT/'inputs'/case.Patient_ID/Path(case[col]).name
                assert path.is_file()
                data.loc[index,col] = str(path)
        for kind in ('image','seg'):
            assert Path(inputs.loc[case.Patient_ID,f'lr_{kind}']).is_file()
    data.to_excel(OUT/'frozen_datalist.xlsx',index=False)
    shutil.copy2(PREVIOUS/'input_hashes.json',OUT/'input_hashes.json')
    shutil.copy2(PREVIOUS/'view_selection.csv',OUT/'view_selection.csv')
    config = dict(epochs=300,patience=20,min_delta=.0001,lr=5e-6,weight_decay=1e-5,
                  variant='A: full SR with spatial soft-probability KL anchoring',
                  near_weight=.25,far_weight=2.,plane_sigma_mm=5.,boundary_weight=.3,
                  smooth_weight=0.,atlas=False,deformation=False,hr_gt=False,
                  supervised_views=protocol['supervised_views'],
                  selection='Best supervised LAX LV/MYO Dice; no HR GT; historical fold retained',
                  evaluation='All 91 valid LAX views, including unsupervised views; saved hard volumes; HD95-min mm',
                  secondary_structure_selection='Same exploratory gate as pilot: <=1 component >=20 voxels, <=1% fragments and <=20% volume change for both LV/MYO; baseline fallback explicitly flagged',
                  timing='CUDA events around forward/loss/backward/optimizer only. Baseline, loading, transfers, evaluation, QC, saving, logging excluded. Elapsed GPU-stream interval, not kernel-busy-time sum.',
                  timing_primary='Complete executed finetune loop per case; additional time-to-best saved separately',
                  aggregation='Views within case; finite class metrics; case mean and sample SD ddof=1',
                  checkpoint_cache='Once per fold from disk, independent baseline reset and optimizer per case',
                  torch=torch.__version__,gpu=torch.cuda.get_device_name(),seed_per_case=42)
    (OUT/'protocol.json').write_text(json.dumps(config,indent=2))
    model = None
    cache = {}
    for index,case in data.iterrows():
        pid = str(case.Patient_ID)
        destination = OUT/pid
        if (destination/'COMPLETE.json').exists():
            print(f'SKIP completed {pid}',flush=True)
            continue
        destination.mkdir(exist_ok=True)
        torch.manual_seed(42)
        np.random.seed(42)
        fold = int(old.loc[pid,'fold'])
        sample = make_sample(case,fold,inputs.loc[pid])
        batch = base.real._model_batch(sample,device)
        all_views = [base.comparison.SHORT_TO_MODEL[v] for v in case.available_views.split(',')]
        train_views = [base.comparison.SHORT_TO_MODEL[v] for v in protocol['supervised_views'][pid]]
        assert set(train_views)<=set(all_views)
        if model is None:
            model = base.real.build_model_for_sample(sample,device).eval()
        if fold not in cache:
            checkpoint = sorted((base.RECOVERY/f'fold_{fold}').glob('*/*_baseline_before_lax_adaptation.pth'))[0]
            base.real.warmup_and_load(model,checkpoint,sample,device)
            cache[fold] = {n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
        model.load_state_dict(cache[fold],strict=True)
        model.set_stage('full')
        model.eval()
        base.real.set_lax_adaptation_trainable(model,'sr')
        params = [p for p in model.parameters() if p.requires_grad]
        assert params
        with torch.no_grad():
            baseline = model(batch)
            target = baseline['hr_seg_logits'].argmax(1).detach()
            baseline_probs = baseline['hr_seg_logits'].float().softmax(1).detach()
            best = score(baseline,batch,train_views)
            metrics = save_and_measure(baseline['hr_seg_logits'],'ReLAX_direct',pid,model,sample,batch,all_views,OUT)
        np.testing.assert_array_equal(nib.load(destination/'ReLAX_direct.nii.gz').dataobj,nib.load(PREVIOUS/pid/'ReLAX_direct.nii.gz').dataobj)
        weight = spatial_weight(sample,batch,target,train_views,device)
        initial = target[0].cpu().numpy()
        initial_admissible = quality(initial,initial)
        state = base.real._trainable_state(model)
        safe_state = {k:v.clone() for k,v in state.items()}
        safe_best = best if initial_admissible else float('-inf')
        safe_epoch = best_epoch = -1
        safe_time = best_time = total = 0.
        stale = 0
        history = []
        optimizer = torch.optim.Adam(params,lr=5e-6,weight_decay=1e-5)
        print(f'CASE {index+1}/43 {pid} fold={fold} supervised={train_views}',flush=True)
        for epoch in range(300):
            optimizer.zero_grad(set_to_none=True)
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            output = model(batch)
            lax = torch.stack([base.sunny.lv_myo_loss(output,batch,v,boundary_weight=.3,return_metrics=False)[0] for v in train_views]).mean()
            anchor = (F.kl_div(output['hr_seg_logits'].float().log_softmax(1),baseline_probs,reduction='none').sum(1)*weight).mean()
            loss = lax+anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            optimizer.step()
            end.record()
            end.synchronize()
            seconds = start.elapsed_time(end)/1000
            total += seconds
            assert torch.isfinite(loss), f'Nonfinite loss: {pid} epoch {epoch}'
            with torch.no_grad():
                evaluated = model(batch)
                current = score(evaluated,batch,train_views)
            if current>best+.0001:
                best,best_epoch,best_time = current,epoch,total
                stale = 0
                state = base.real._trainable_state(model)
            else:
                stale += 1
            admissible = quality(evaluated['hr_seg_logits'].argmax(1)[0].cpu().numpy(),initial)
            if admissible and current>safe_best+.0001:
                safe_best,safe_epoch,safe_time = current,epoch,total
                safe_state = base.real._trainable_state(model)
            history.append(dict(epoch=epoch,dice=current,loss=float(loss.detach()),lax_loss=float(lax.detach()),weighted_baseline_anchor=float(anchor.detach()),structurally_admissible=admissible,ai_seconds=seconds))
            if epoch%10==0 or stale>=20:
                print(f'{pid} epoch={epoch} dice={current:.4f} best={best:.4f} stale={stale} compute={total:.2f}s',flush=True)
                pd.DataFrame(history).to_csv(destination/'training_log.csv',index=False)
            if stale>=20:
                break
        base.real._load_trainable_state(model,state)
        for name,p in model.named_parameters():
            if not p.requires_grad:
                assert torch.equal(p.detach().cpu(),cache[fold][name]), name
        with torch.no_grad():
            metrics += save_and_measure(model(batch)['hr_seg_logits'],'ReLAX_soft_adapted',pid,model,sample,batch,all_views,OUT)
            base.real._load_trainable_state(model,safe_state)
            metrics += save_and_measure(model(batch)['hr_seg_logits'],'ReLAX_structure_selected',pid,model,sample,batch,all_views,OUT)
        torch.save(dict(trainable_state=state,best_epoch=best_epoch,fold=fold,config=config),destination/'best_adaptation.pth')
        torch.save(dict(trainable_state=safe_state,best_epoch=safe_epoch,fold=fold),destination/'structure_selected.pth')
        pd.DataFrame(history).to_csv(destination/'training_log.csv',index=False)
        pd.DataFrame(metrics).to_csv(destination/'per_view_metrics.csv',index=False)
        qc = []
        for method in ('ReLAX_direct','ReLAX_soft_adapted','ReLAX_structure_selected'):
            arr = np.asarray(nib.load(destination/f'{method}.nii.gz').dataobj)
            for label in (1,2,3):
                cc,_ = ndimage.label(arr==label,np.ones((3,3,3)))
                counts = np.bincount(cc.ravel())[1:]
                qc.append(dict(patient_id=pid,method=method,label=label,voxels=int((arr==label).sum()),components_ge20=int((counts>=20).sum()),fragment_fraction=float(1-counts.max()/counts.sum()) if len(counts) else 0))
        pd.DataFrame(qc).to_csv(destination/'structure_qc.csv',index=False)
        summary = dict(patient_id=pid,fold=fold,epochs=len(history),best_epoch=best_epoch,
                       best_lax_dice=best,ai_seconds_total=total,ai_seconds_to_best=best_time,
                       structure_selected_epoch=safe_epoch,structure_selected_ai_seconds=safe_time,
                       baseline_structurally_admissible=initial_admissible,
                       structure_selection_found=bool(safe_epoch>=0 or initial_admissible),
                       supervised_views=','.join(train_views))
        (destination/'COMPLETE.json').write_text(json.dumps(summary,indent=2))
        aggregate(data.Patient_ID.tolist())
        print('CASE COMPLETE '+json.dumps(summary),flush=True)
        del optimizer,baseline,baseline_probs,target,output,evaluated,loss,lax,anchor,batch,sample,weight,state,safe_state
    aggregate(data.Patient_ID.tolist())


if __name__=='__main__':
    main()
