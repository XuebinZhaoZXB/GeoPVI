"""Optional CSV exchange. Readers return ordinary arrays, not solver objects."""
from pathlib import Path
import csv
import json
import numpy as np
from .forward import _request, _loss_inputs


def write_csv(directory, sources, receivers, observed, sigma=0.05, *,
              phases=('P', 'S'), pairs=None, valid=None, time_mode='travel_time',
              source_ids=None, receiver_ids=None, reference_times=None):
    """Write global geometry and valid picks; independent of forward evaluation."""
    src, rec, phases, pairs, shape = _request(sources, receivers, phases, pairs)
    obs, std, keep, _ = _loss_inputs(observed, sigma, valid, shape)
    if time_mode not in ('travel_time', 'arrival_offset'):
        raise ValueError('time_mode must be travel_time or arrival_offset')
    if time_mode == 'travel_time' and (obs[keep] < 0).any():
        raise ValueError('propagation observations cannot be negative')
    def labels(value, size, name):
        a = np.arange(size).astype(str) if value is None else np.asarray(value, dtype=str)
        if a.shape != (size,) or len(set(a.tolist())) != size:
            raise ValueError(f'{name} must be unique and match geometry')
        return a
    sid = labels(source_ids, len(src), 'source_ids')
    rid = labels(receiver_ids, len(rec), 'receiver_ids')
    if reference_times is not None:
        reference_times = np.asarray(reference_times, dtype=str)
        if reference_times.shape != (len(src),):
            raise ValueError('reference_times must have one entry per source')
        reference_times = reference_times.tolist()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    def write(name, header, rows):
        with (root/name).open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    write('sources.csv', ['source_id','x_km','y_km','z_km'], zip(sid, *src.T))
    write('receivers.csv', ['receiver_id','x_km','y_km','z_km'], zip(rid, *rec.T))
    write('observations.csv', ['source_id','receiver_id','phase','observed_s','sigma_s'],
          ((sid[s], rid[r], phases[p], t, sd)
           for (s,r,p), t, sd in zip(pairs[keep], obs[keep], std[keep])))
    meta = dict(format_version=1, coordinates='local_cartesian_km_depth_down',
                time_mode=time_mode, phases=phases, reference_times=reference_times)
    (root/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')


def read_csv(directory):
    """Return a dict of geometry, sparse pairs, observed/sigma and label metadata.

    Time-reference conversion and geographic projection belong to the caller.
    Pass numerical entries explicitly to the solver or Posterior.
    """
    root = Path(directory)
    meta = json.loads((root/'metadata.json').read_text())
    if meta['format_version'] != 1 or meta['coordinates'] != 'local_cartesian_km_depth_down':
        raise ValueError('unsupported format version or coordinates; project coordinates explicitly')
    def rows(name):
        with (root/name).open(newline='') as f:
            return list(csv.DictReader(f))
    src, rec, obs = rows('sources.csv'), rows('receivers.csv'), rows('observations.csv')
    sid = np.array([r['source_id'] for r in src])
    rid = np.array([r['receiver_id'] for r in rec])
    if len(set(sid)) != len(sid) or len(set(rid)) != len(rid):
        raise ValueError('duplicate source or receiver ID')
    phases = tuple(meta['phases'])
    smap = {s:i for i,s in enumerate(sid)}
    rmap = {r:i for i,r in enumerate(rid)}
    pmap = {p:i for i,p in enumerate(phases)}
    xyz = lambda records: np.array([[float(r[k]) for k in ('x_km','y_km','z_km')] for r in records])
    pairs = np.array([(smap[r['source_id']], rmap[r['receiver_id']], pmap[r['phase']])
                      for r in obs], dtype=np.int64).reshape(-1, 3)
    sources, receivers, _, pairs, shape = _request(xyz(src), xyz(rec), phases, pairs)
    values = np.array([float(r['observed_s']) for r in obs])
    sigma = np.array([float(r['sigma_s']) for r in obs])
    _loss_inputs(values, sigma, np.ones(shape, dtype=bool), shape)
    if meta['time_mode'] not in ('travel_time', 'arrival_offset'):
        raise ValueError('invalid time_mode')
    if meta['time_mode'] == 'travel_time' and (values < 0).any():
        raise ValueError('propagation observations cannot be negative')
    ref = meta.get('reference_times')
    if ref is not None and np.asarray(ref).shape != (len(sources),):
        raise ValueError('reference_times must have one entry per source')
    return dict(sources=sources, receivers=receivers, pairs=pairs, phases=phases,
                observed=values, sigma=sigma, time_mode=meta['time_mode'],
                source_ids=sid, receiver_ids=rid, reference_times=ref)
