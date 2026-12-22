import io, os, time, json, contextlib
from dataclasses import dataclass
import numpy as np
from scipy.constants import mu_0
from simpeg import maps
from simpeg.electromagnetics import natural_source as nsem
MU0 = mu_0
@dataclass(frozen=True)
class MTSystem:
    f_min: float = 0.1; f_max: float = 1e4; n_freq: int = 30
    rel_noise: float = 0.05; dead_band_extra: float = 0.05
    @property
    def freqs(self): return np.logspace(np.log10(self.f_min), np.log10(self.f_max), self.n_freq)
    def rel_err(self):
        lf = np.log10(self.freqs); return self.rel_noise + self.dead_band_extra*np.exp(-0.5*((lf - 0.0)/0.5)**2)
def _survey(freqs):
    return nsem.Survey([nsem.sources.Planewave([nsem.receivers.Impedance(np.array([[0., 0., 0.]]), orientation='xy', component=c) for c in ('real', 'imag')], f) for f in freqs])
def _sim(thk_top, n_layers, system):
    return nsem.Simulation1DRecursive(survey=_survey(system.freqs), thicknesses=np.asarray(thk_top, float)[::-1], sigmaMap=maps.ExpMap(nP=n_layers))
def forward_Z(rho, thk, system=MTSystem()):
    rho = np.asarray(rho, float); d = _sim(thk, len(rho), system).dpred(np.log(1.0/rho[::-1])); return -(d[0::2] + 1j*d[1::2])
def rho_phase(Z, freqs): return np.abs(Z)**2/(2*np.pi*freqs*MU0), np.degrees(np.angle(Z))
def add_noise(Z, system, rng):
    sig = system.rel_err()*np.abs(Z); return Z + sig*(rng.normal(size=Z.shape) + 1j*rng.normal(size=Z.shape)), sig
def to_features(Z, freqs):
    ra, ph = rho_phase(Z, freqs); return np.concatenate([np.log10(ra), ph/90.0], axis=-1)
def make_depth_grid(nz=40, dz0=10.0, z_max=50000.0):
    lo, hi = 1.0, 3.0
    for _ in range(100):
        r = 0.5*(lo+hi); s = dz0*(r**nz - 1)/(r - 1); lo, hi = (r, hi) if s < z_max else (lo, r)
    thk = dz0*r**np.arange(nz); z_top = np.concatenate([[0.], np.cumsum(thk)[:-1]]); return thk, z_top, z_top + thk/2
def layered_to_grid(rho, thk, z_mid):
    edges = np.cumsum(np.asarray(thk)); idx = np.searchsorted(edges, z_mid, side='right'); return np.log10(np.asarray(rho)[np.minimum(idx, len(rho)-1)])
def forward_grid(log10rho_grid, grid_thk, system=MTSystem()): return forward_Z(10.0**np.asarray(log10rho_grid), np.asarray(grid_thk)[:-1], system)
@dataclass
class GenericLayeredPrior:
    n_layers: tuple = (3, 4, 5); rho_range: tuple = (1.0, 5000.0); thk_range: tuple = (30.0, 5000.0); min_contrast: float = 1.5
    def sample(self, rng):
        n = int(rng.choice(self.n_layers)); lo, hi = np.log10(self.rho_range); lr = rng.uniform(lo, hi, size=n)
        for i in range(1, n):
            k = 0
            while abs(lr[i]-lr[i-1]) < np.log10(self.min_contrast) and k < 50: lr[i] = rng.uniform(lo, hi); k += 1
        t0, t1 = np.log10(self.thk_range); return 10**lr, 10**rng.uniform(t0, t1, size=n-1)
def make_dataset(n, prior, system=MTSystem(), seed=0):
    thk_g, zt, zm = make_depth_grid(); seeds = np.random.SeedSequence(seed).generate_state(n); Zs, ys, rhos, thks, nls = [], [], [], [], []
    for s in seeds:
        rho, thk = prior.sample(np.random.default_rng(int(s))); nl = len(rho)
        Zs.append(forward_Z(rho, thk, system)); ys.append(layered_to_grid(rho, thk, zm))
        r = np.full(8, np.nan); r[:nl] = rho; t = np.full(7, np.nan); t[:nl-1] = thk; rhos.append(r); thks.append(t); nls.append(nl)
    return dict(Z=np.array(Zs), y=np.array(ys, 'float32'), rho=np.array(rhos), thk=np.array(thks), nlayers=np.array(nls), grid_thk=thk_g, z_top=zt, z_mid=zm, freqs=system.freqs)
def cat(ds): return {k: (np.concatenate([d[k] for d in ds]) if k in ('Z', 'y', 'rho', 'thk', 'nlayers') else ds[0][k]) for k in ds[0]}
def ensure_data(DATA_DIR='data_mt'):
    S = MTSystem(); os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(f'{DATA_DIR}/train.npz'):
        P = GenericLayeredPrior(); G = GenericLayeredPrior
        gen = {'train': make_dataset(12000, P, S, 1), 'val': make_dataset(1500, P, S, 2), 'test': make_dataset(1500, P, S, 3),
               'ood_rho': cat([make_dataset(500, G(rho_range=(0.3, 1.0)), S, 11), make_dataset(500, G(rho_range=(5000., 2e4)), S, 12)]),
               'ood_family': make_dataset(1000, G(n_layers=(6, 7)), S, 13), 'ood_thk': cat([make_dataset(500, G(thk_range=(5., 20.)), S, 14), make_dataset(500, G(thk_range=(1e4, 3e4)), S, 15)])}
        for n, d in gen.items(): np.savez_compressed(f'{DATA_DIR}/{n}.npz', **d)
    return {n: dict(np.load(f'{DATA_DIR}/{n}.npz')) for n in ('train', 'val', 'test', 'ood_rho', 'ood_family', 'ood_thk')}
