"""Cross the offline and adaptive branch identities under the locked D protocol."""
from itertools import product

import numpy as np
import pandas as pd
import torch

from dynamic_blend import coefficient
from experiment import SEEDS, net
from generalization import RECORDS
from online_feedback import HORIZON, fixed_features, rmse
from protocol import ROOT
from residual_forecast import OUT as RESIDUAL, scene_one, external_record, ridge_design
from update_gates import OUT as UPDATE, gates, similarity, ticks_of, weighted_replay

OUT = ROOT / 'branch_results'
MODELS = ('MLP', 'GRU', 'Ridge')
PAIRS = tuple(product(MODELS, repeat=2))


def gru_encoder(seed, checkpoint_dir=RESIDUAL):
    model = net().eval()
    state = torch.load(checkpoint_dir/f'IJ_{seed}.pt', weights_only=True)
    model.load_state_dict(state['weights'])

    @torch.inference_mode()
    def encode(part):
        chunks = torch.from_numpy(part['z']).split(512)
        hidden = torch.cat([model[0](x * state['mask'])[1][0] for x in chunks])
        prior = part['current'] + model[1](hidden).numpy()
        return hidden.numpy().astype(float), prior.astype(float)
    return encode


def normalize(hidden, scale):
    return np.column_stack((hidden / scale, np.ones(len(hidden))))


def adapt(part, h, prior, gate_context, floor, penalty, horizon=HORIZON):
    ticks = ticks_of(part)
    error = part['y'] - prior
    gain = gates(ticks, error, gate_context, floor)['D']
    delta = weighted_replay(ticks, h, error, gain, penalty, horizon)
    # Verify the adaptive head using independent weighted batch fits on
    # available labels, including cold start and a point half-way through.
    for i in (0, horizon, horizon+1, len(ticks)//2):
        n = np.searchsorted(ticks + horizon, ticks[i-1], side='right') if i else 0
        weighted = h[:n].T * gain[:n]
        head = np.linalg.solve(weighted @ h[:n] + penalty*np.eye(h.shape[1]), weighted @ error[:n])
        np.testing.assert_allclose(h[i] @ head, delta[i], atol=3e-7)
    return prior, prior + delta


def validation_weight(forecasts, frozen, adaptive, y):
    cross = energy = 0.
    for seed in SEEDS:
        f = forecasts[seed,frozen][0]
        diff = forecasts[seed,adaptive][1] - f
        cross += np.sum(diff*(y-f))
        energy += np.sum(diff**2)
    return coefficient(cross, energy)


def main():
    OUT.mkdir(exist_ok=True)
    parts, mu, sd = scene_one()
    parts.update({name: external_record(name, mu, sd) for name in RECORDS})
    with np.load(UPDATE/'settings.npz') as cfg:
        scales = cfg['scales']
        floor, penalty, blend = (float(cfg[k]) for k in ('floor','penalty','blend'))
    with np.load(RESIDUAL/'ridge.npz') as ridge:
        coef = ridge['weights']
    train_ridge = ridge_design(parts['train'])[:, :-1]
    ridge_scale = np.sqrt(np.mean(train_ridge**2, axis=0)).clip(1e-6)
    encoders = {s: gru_encoder(s) for s in SEEDS}
    gru_scales = {s: np.sqrt(np.mean(enc(parts['train'])[0]**2, axis=0)).clip(1e-6)
                  for s, enc in encoders.items()}
    encoded = {s: fixed_features(parts, mu, sd, s, RECORDS) for s in SEEDS}

    rows, singles = [], []
    for name in ('val','test',*RECORDS):
        part = parts[name]
        t, y = ticks_of(part), part['y']
        context = similarity(part, scales)
        design = ridge_design(part)
        ridge_pair = adapt(part, normalize(design[:,:-1],ridge_scale), part['current'] + design @ coef,
                           context, floor, penalty)
        forecasts = {}
        for seed in SEEDS:
            h, prior = encoders[seed](part)
            forecasts[seed,'GRU'] = adapt(part, normalize(h,gru_scales[seed]), prior, context, floor, penalty)
            forecasts[seed,'MLP'] = adapt(part, *encoded[seed][name], context, floor, penalty)
            forecasts[seed,'Ridge'] = ridge_pair
        if name == 'val':
            weights = {pair:validation_weight(forecasts,*pair,y) for pair in PAIRS}
            pd.DataFrame([(*pair,w) for pair,w in weights.items()],
                         columns=['frozen','adaptive','weight']).to_csv(OUT/'weights.csv',index=False)
        groups = {'all':t>=0}
        if name == 'test':
            groups.update(stair=part['stair'],after190=t>=19000)
        saved = dict(t=part['t'], target=y)
        for seed in SEEDS:
            for model in MODELS:
                for role,p in zip(('prior','adapted'),forecasts[seed,model]):
                    if model != 'Ridge' or seed == SEEDS[0]:
                        key = f'{model}_{role}' if model=='Ridge' else f'{model}_{role}_{seed}'
                        saved[key] = p
                        for group,mask in groups.items():
                            singles.append((name,group,model,role,0 if model=='Ridge' else seed,rmse(p[mask],y[mask])))
            for frozen,adaptive in PAIRS:
                f = forecasts[seed,frozen][0]
                online = forecasts[seed,adaptive][1]
                prior = forecasts[seed,adaptive][0]
                for rule,w,second in [('locked',blend,online),('calibrated',weights[frozen,adaptive],online),
                                       ('no_update',blend,prior)]:
                    p = f + w*(second-f)
                    assert np.isfinite(p).all()
                    if rule=='locked' and frozen==adaptive=='MLP' and name!='val':
                        with np.load(UPDATE/f'{name}.npz') as old:
                            np.testing.assert_array_equal(old['t'],part['t'])
                            np.testing.assert_allclose(p,old[f'D_{seed}'],atol=2e-7)
                    for group,mask in groups.items():
                        rows.append((name,group,seed,frozen,adaptive,rule,int(mask.sum()),rmse(p[mask],y[mask])))
        np.savez_compressed(OUT/f'{name}.npz', **saved)
        print('Verified and scored',name,flush=True)
    cols = ['record','group','seed','frozen','adaptive','rule','n','rmse']
    df = pd.DataFrame(rows,columns=cols)
    df.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(singles,columns=['record','group','model','role','seed','rmse']).to_csv(OUT/'single.csv',index=False)
    summary = df.groupby(['record','group','rule','frozen','adaptive']).rmse.mean().unstack('adaptive')
    summary.to_csv(OUT/'summary.csv')
    print(summary.loc[list(RECORDS)].groupby(['rule','frozen']).mean().round(6))


if __name__ == '__main__':
    main()
