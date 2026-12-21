"""Delayed error and motion-context gates for weighted RLS head updates."""
import numpy as np
import pandas as pd

from dynamic_blend import OUT as BLEND, mix
from experiment import SEEDS
from generalization import RECORDS, OUT as EXTERNAL
from online_feedback import DOSES, HORIZON, OUT as ONLINE, fixed_features, rmse
from protocol import ROOT
from residual_forecast import external_record, scene_one

OUT = ROOT / 'update_gate_results'
ERROR_WINDOW = 10  # 100 ms of received residuals on the 100 Hz grid
FLOORS = (.10, .25, .50, .75)
SENSORS = (slice(0, 3), slice(3, 6), slice(6, 12))


def ticks_of(part):
    return np.rint(100 * part['t']).astype(int)


def motion_change(part, horizon=HORIZON):
    ticks = ticks_of(part)
    current = part['z'][:, -1].astype(float)
    arrived = np.searchsorted(ticks, ticks + horizon)
    valid = arrived < len(ticks)
    change = current[arrived[valid]] - current[valid]
    rms = np.column_stack([np.sqrt(np.mean(change[:, cols]**2, axis=1)) for cols in SENSORS])
    return valid, rms


def similarity(part, scales, horizon=HORIZON):
    valid, change = motion_change(part, horizon)
    s = np.zeros(len(valid))
    s[valid] = 1 / (1 + np.mean((change / scales)**2, axis=1))
    return s


def consistency(ticks, residual):
    # The frozen-model residual is the target of the adaptive correction head.
    # For label j only its own and earlier matured residuals may enter.
    left = np.searchsorted(ticks, ticks - ERROR_WINDOW + 1)
    sums = np.vstack((np.zeros(3), np.cumsum(residual, axis=0)))
    lengths = np.r_[0., np.cumsum(np.linalg.norm(residual, axis=1))]
    norm = np.linalg.norm(sums[1:] - sums[left], axis=1)
    return np.clip(norm / np.maximum(lengths[1:] - lengths[left], 1e-12), 0., 1.)


def weighted_replay(ticks, h, residual, gate, penalty, horizon=HORIZON):
    """Commit predictions first. Update once per matured sample in arrival order."""
    inv = np.eye(h.shape[1]) / penalty
    head = np.zeros((h.shape[1], 3))
    correction = np.empty_like(residual)
    j = 0
    for i, tick in enumerate(ticks):
        correction[i] = h[i] @ head
        while j <= i and ticks[j] + horizon <= tick:
            x = h[j]
            v = inv @ x
            gain = v * (gate[j] / (1. + gate[j] * (x @ v)))
            head += np.outer(gain, residual[j] - x @ head)
            inv -= np.outer(gain, v)
            j += 1
    return correction


def gates(ticks, residual, sim, floor):
    error = consistency(ticks, residual)
    return {'C': floor + (1 - floor)*error, 'D': floor + (1 - floor)*error*sim}


def pick_floor(part, features, motion, penalty, blend):
    ticks, y = ticks_of(part), part['y']
    rows = []
    for seed, (h, base) in features.items():
        residual = y - base
        for floor in FLOORS:
            g = gates(ticks, residual, motion, floor)['C']
            correction = weighted_replay(ticks, h, residual, g, penalty)
            rows.append((seed, floor, rmse(base + blend * correction, y)))
    val = pd.DataFrame(rows, columns=['seed','floor','rmse_C'])
    val.to_csv(OUT/'selection.csv', index=False)
    return float(val.groupby('floor').rmse_C.mean().idxmin())


def dose_scores(part, h, base, sim, floor, penalty, blend, seed, constant):
    rows = []
    ticks = ticks_of(part)
    for group, region in [('stair', part['stair']), ('after190', ticks >= 19000)]:
        t, x, f, y = ticks[region], h[region], base[region], part['y'][region]
        tail = t >= t[0] + 100*max(DOSES)
        residual = y - f
        weights = dict(A=np.ones(len(t)), E=np.full(len(t), constant),
                       **gates(t, residual, sim[region], floor))
        for seconds in DOSES:
            cutoff = t[0] + 100*seconds
            used = t + HORIZON < cutoff
            for method, gate in weights.items():
                xtg = x[used].T * gate[used]
                head = np.linalg.solve(xtg @ x[used] + penalty*np.eye(x.shape[1]), xtg @ residual[used])
                prediction = f[tail] + blend * (x[tail] @ head)
                rows.append((seed, group, seconds, method, int(used.sum()), int(tail.sum()), rmse(prediction,y[tail])))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(ONLINE/'predictions.npz') as o, np.load(BLEND/'predictions.npz') as b:
        penalty, blend = float(o['penalty']), float(b['constant'])
        window = int(b['window_ticks'])
    parts, mu, sd = scene_one()
    _, change = motion_change(parts['train'])
    scales = np.quantile(change, .75, axis=0).clip(1e-6)
    val = parts['val']
    val_features = {s: fixed_features(parts, mu, sd, s)['val'] for s in SEEDS}
    sim = similarity(val, scales)
    floor = pick_floor(val, val_features, sim, penalty, blend)
    vt = ticks_of(val)
    matured = vt + HORIZON <= vt[-1]
    constant = float(np.mean([gates(vt, val['y'] - f, sim, floor)['D'][matured].mean()
                              for _, f in val_features.values()]))
    np.savez(OUT/'settings.npz', scales=scales, floor=floor, constant=constant, penalty=penalty, blend=blend)
    validation = []
    for seed, (h, f) in val_features.items():
        residual = val['y'] - f
        rules = dict(A=np.ones(len(vt)), E=np.full(len(vt), constant), **gates(vt, residual, sim, floor))
        for method, rule in rules.items():
            change = weighted_replay(vt, h, residual, rule, penalty)
            validation.append((seed, method, rmse(f + blend*change, val['y'])))
            if method == 'A':
                pred, _ = mix(vt, f, f+change, val['y'], window)
                validation.append((seed, 'B', rmse(pred, val['y'])))
    pd.DataFrame(validation, columns=['seed','method','rmse']).to_csv(OUT/'validation.csv',index=False)
    print('Locked on staircase 1:', scales, floor, constant, flush=True)

    parts.update({name: external_record(name, mu, sd) for name in RECORDS})
    encoded = {s: fixed_features(parts, mu, sd, s, RECORDS) for s in SEEDS}
    rows, doses = [], []
    for name in ('test', *RECORDS):
        part = parts[name]
        ticks, y = ticks_of(part), part['y']
        motion = similarity(part, scales)
        groups = {'all': ticks >= 0}
        if name == 'test':
            groups.update(stair=part['stair'], after190=ticks>=19000)
        archive = BLEND/'predictions.npz' if name=='test' else EXTERNAL/f'{name}.npz'
        saved = dict(t=part['t'], target=y)
        with np.load(archive) as old:
            np.testing.assert_array_equal(old['t'], part['t'])
            np.testing.assert_array_equal(old['target'], y)
            for seed in SEEDS:
                h, base = encoded[seed][name]
                residual = y - base
                gate = gates(ticks, residual, motion, floor)
                gate['E'] = np.full(len(ticks), constant)
                if name == 'test':
                    with np.load(ONLINE/'predictions.npz') as orig:
                        np.testing.assert_allclose(base,orig[f'frozen_{seed}'],atol=2e-6)
                        baseline = base + blend * (orig[f'online_{seed}'] - base)
                    doses.extend(dose_scores(part,h,base,motion,floor,penalty,blend,seed,constant))
                else:
                    baseline = old[f'fixed_{seed}']
                    np.testing.assert_allclose(base,old[f'frozen_{seed}'],atol=2e-6)
                predictions = {'A': baseline, 'B':old[f'dynamic_{seed}']}
                for method, g in gate.items():
                    corr = weighted_replay(ticks,h,residual,g,penalty)
                    predictions[method] = base + blend * corr
                    saved[f'gate_{method}_{seed}'] = g
                for method, pred in predictions.items():
                    saved[f'{method}_{seed}'] = pred
                    for group, ix in groups.items():
                        rows.append((name,seed,group,method,int(ix.sum()),rmse(pred[ix],y[ix])))
        np.savez_compressed(OUT/f'{name}.npz', **saved)
        print('Scored', name, flush=True)
    metrics = pd.DataFrame(rows, columns=['record','seed','group','method','n','rmse'])
    metrics.to_csv(OUT/'metrics.csv',index=False)
    summary = metrics.groupby(['record','group','method']).rmse.mean().unstack()
    summary.to_csv(OUT/'summary.csv')
    dose = pd.DataFrame(doses, columns=['seed','group','seconds','method','n_feedback','n_test','rmse'])
    archived = pd.read_csv(BLEND/'timeline'/'exposure.csv').rename(columns={'dynamic':'rmse'}).assign(method='B')
    pd.concat([dose, archived[dose.columns]], ignore_index=True).to_csv(OUT/'dose.csv', index=False)
    print(summary.round(6))


if __name__ == '__main__':
    main()
