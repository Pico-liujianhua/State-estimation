"""Replay the original 50 ms attitude mixture with a fixed-coefficient frozen predictor."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from attitude_forecast import DT, OUT as ATTITUDE, angle_errors, orientation, rotation_target
from calibrate_multiscene import segment
from classic_benchmarks import DeltaMLP
from experiment import SEEDS
from frozen_modality_fusion import ModalityHeads, OUT as MODAL, design, pack
from generalization import RECORDS
from heterogeneous_branches import adapt, gru_encoder, normalize
from learn_dynamic_share import OUT as ROLLING, recent_share
from offline_multiscene import OUT as FOLDS, Recording, standardize
from protocol import NAME, ROOT
from residual_forecast import OUT as RESIDUAL, STEPS
from update_gates import OUT as UPDATE, similarity

OUT = ROOT/'attitude_compensated_rolling_results'


def masks_for(record, ticks, threshold, events):
    groups = record.groups(ticks, threshold)
    masks = {k: groups[k] for k in ('all', 'low_rotation', 'stair', 'switch_1s') if k in groups}
    union = np.zeros(len(ticks), dtype=bool)
    for event in events.itertuples():
        begin = round(event.start_s*100)
        mask = (ticks >= begin) & (ticks < begin+100)
        assert mask.sum() == event.n == 100 and record.mode[begin] == event.entered_mode
        assert not (mask & union).any()
        union |= mask
        masks[f'{event.start_s:.2f}s_{event.entered_mode}'] = mask
    np.testing.assert_array_equal(union, masks.get('switch_1s', np.zeros_like(union)))
    return masks


@dataclass
class BranchForecasts:
    concat: np.ndarray
    compensated: np.ndarray
    online: np.ndarray


def replay_branches():
    """Recreate both frozen outputs and the unchanged causal GRU from checkpoints."""
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    coeff = pd.read_csv(MODAL/'coefficients.csv').query("model=='fixed' and feature=='bias'")
    coeff = coeff.pivot(index=['held','seed'], columns='modality', values='coef')
    splits = pd.read_csv(FOLDS/'splits.csv').set_index(['record','role'])
    _, train_x, _ = segment(NAME, splits.loc[NAME, 'train'])
    with np.load(RESIDUAL/'scale.npz') as scale:
        mu, sd = scale['mu'], scale['sd']
    with np.load(UPDATE/'settings.npz') as cfg:
        scales, floor, penalty = cfg['scales'], float(cfg['floor']), float(cfg['penalty'])
    training = dict(z=standardize(train_x,mu,sd).numpy(), current=train_x[:,-1,:3])
    encoders = {seed:gru_encoder(seed, ATTITUDE) for seed in SEEDS}
    hidden_scales = {seed:np.sqrt((encoder(training)[0]**2).mean(0)).clip(1e-6)
                     for seed, encoder in encoders.items()}
    for fold in pd.read_csv(ROLLING/'settings.csv').itertuples():
        held = fold.held
        record = Recording(held)
        with np.load(ATTITUDE/held/f'forecast_{held}.npz') as old:
            ticks = old['ticks']
        start, truth = orientation(held)[ticks], orientation(held)[ticks+STEPS]
        target = rotation_target(held, ticks)
        x, _ = record.part(ticks)
        data = dict(z=standardize(x,mu,sd).numpy(), current=x[:,-1,:3], y=target, t=ticks/100)
        context = similarity(data, scales, STEPS)
        with np.load(FOLDS/held/'scale.npz') as scale:
            masks = masks_for(record, ticks, float(scale['threshold']), events.query('held == @held'))
            old_model = DeltaMLP(scale['mean'], scale['scale']).eval()
            old_z = standardize(x, scale['mean'], scale['scale'])
        with np.load(MODAL/held/'scale.npz') as scale:
            assert set(scale['training']) == {NAME,*RECORDS}-{held}
            packed = pack(x, scale['mean'], scale['sd'])
        model = ModalityHeads().eval()
        branches = {}
        for seed in SEEDS:
            old_model.load_state_dict(torch.load(ATTITUDE/held/f'MLP_{seed}.pt', weights_only=True))
            model.load_state_dict(torch.load(MODAL/held/f'heads_{seed}.pt', weights_only=True))
            with torch.inference_mode():
                concat = old_model(old_z).numpy().astype(float)
                heads = model(packed).numpy()
            weights = coeff.loc[(held, seed), ['acc','joint']].to_numpy()
            frozen = x[:,-1,:3] + heads[:,0] + design(heads, np.ones((len(ticks),1))) @ weights
            hidden, prior = encoders[seed](data)
            _, online = adapt(data, normalize(hidden, hidden_scales[seed]), prior,
                              context, floor, penalty, STEPS)
            branches[seed] = BranchForecasts(concat, frozen, online)
        yield fold, ticks, start, truth, target, masks, branches


def main():
    OUT.mkdir(exist_ok=True)
    frozen_ref = pd.read_csv(MODAL/'metrics.csv').pivot(
        index=['held','seed','group','n'], columns='model', values='rotation_rmse_deg')
    rows = []
    for fold, ticks, start, truth, target, masks, branches in replay_branches():
        held = fold.held
        with np.load(ATTITUDE/held/f'forecast_{held}.npz') as old:
            old_shares = {s:old[f'online_share_{s}'] for s in SEEDS}
            orig = {s:Rotation.from_quat(old[f'rolling_xyzw_{s}']) for s in SEEDS}
        saved = dict(ticks=ticks)
        for seed, pair in branches.items():
            concat, frozen, online = pair.concat, pair.compensated, pair.online
            def combine(branch):
                w = recent_share(ticks, branch, online, target, fold.base, fold.ticks, STEPS)
                rate = branch + w[:,None]*(online-branch)
                return w, start * Rotation.from_rotvec(DT*rate)
            old_w, old_pred = combine(concat)
            np.testing.assert_allclose(old_w, old_shares[seed], rtol=0, atol=2e-7)
            assert (old_pred.inv()*orig[seed]).magnitude().max() < 1e-8
            new_w, pred = combine(frozen)
            mid = len(ticks)//2
            disturbed = target.copy()
            disturbed[mid:] += 3
            safe = ticks <= ticks[mid]+STEPS
            np.testing.assert_array_equal(new_w[safe], recent_share(
                ticks, frozen, online, disturbed, fold.base, fold.ticks, STEPS)[safe])
            saved[f'rolling_xyzw_{seed}'] = pred.as_quat()
            saved[f'online_share_{seed}'] = new_w
            variants = [old_pred, pred, start*Rotation.from_rotvec(DT*frozen)]
            errors = [angle_errors(q,truth)[:,0]**2 for q in variants]
            for group, mask in masks.items():
                if mask.any():
                    n = int(mask.sum())
                    old_score, new_score, frozen_score = [np.sqrt(sq[mask].mean()) for sq in errors]
                    ref = frozen_ref.loc[(held,seed,group,n)]
                    np.testing.assert_allclose(frozen_score, ref.fixed, rtol=0, atol=1e-7)
                    rows.append((held,seed,group,n,ref.concat,ref.fixed,old_score,new_score,
                                 old_w[mask].mean(),new_w[mask].mean()))
        np.savez_compressed(OUT/f'forecast_{held}.npz', **saved)
        print('Verified and replayed',held,flush=True)
    df = pd.DataFrame(rows, columns=['held','seed','group','n','concat_frozen','fixed_frozen',
                                     'original','compensated','original_online_share','new_online_share'])
    df['frozen_delta'] = df.fixed_frozen - df.concat_frozen
    df['full_delta'] = df.compensated - df.original
    df.to_csv(OUT/'metrics.csv', index=False)
    records = df.drop(columns='seed').groupby(['held','group','n']).mean()
    records.to_csv(OUT/'by_record.csv')
    summary = records.groupby('group').mean()
    summary['records'] = records.groupby('group').size()
    summary['windows'] = records.reset_index().groupby('group').n.sum()
    summary.to_csv(OUT/'summary.csv')
    print(summary[['original','compensated','frozen_delta','full_delta']].round(6).to_string())


if __name__ == '__main__':
    main()
