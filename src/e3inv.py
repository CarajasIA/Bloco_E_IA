"""E3 · Inversão suave 1D do SimPEG (mesma do notebook 03) com modelo inicial (m0) e de referência (mref) escolhíveis.

Fica num módulo para poder rodar em paralelo (multiprocessing) e para ser reaproveitada com dado real.
Perfis em log10 ρ, ordem TOPO→BASE, na grade fixa de 40 células de mtutil.make_depth_grid().
"""
import io, os, sys, time, contextlib
import numpy as np

_AQUI = os.path.dirname(os.path.abspath(__file__))
for _p in (_AQUI, os.path.join(_AQUI, '..', 'E3_MT_03')):
    if os.path.isdir(_p) and _p not in sys.path: sys.path.insert(0, _p)
from mtutil import MTSystem, rho_phase, make_depth_grid, _sim, MU0   # noqa: E402

LN10 = np.log(10.0)
S = MTSystem(); GRID_THK, Z_TOP, Z_MID = make_depth_grid(); Z_BOT = Z_TOP + GRID_THK


def invert(Z_obs, sig, m0_log10=None, mref_log10=None, alpha_s=1e-4, alpha_x=1.0, max_iter=30, rho_bounds=(0.1, 1e5), system=S):
    """Z_obs (30,) complexo, convenção padrão; sig (30,) desvio do ruído em |Z|.
    m0_log10 / mref_log10: (40,) em log10 ρ; None = semi-espaço com a média de log10 ρa (padrão dos notebooks 01 e 03)."""
    import discretize
    from simpeg import data, data_misfit, regularization, optimization, inverse_problem, inversion, directives
    nz = len(GRID_THK); t0 = time.time(); ra, _ = rho_phase(Z_obs, system.freqs); hs = np.full(nz, float(np.mean(np.log10(ra))))
    lo, hi = np.log10(rho_bounds[0]) + 1e-3, np.log10(rho_bounds[1]) - 1e-3
    m0l = hs if m0_log10 is None else np.clip(np.asarray(m0_log10, float), lo, hi)
    mrl = hs if mref_log10 is None else np.clip(np.asarray(mref_log10, float), lo, hi)
    to_m = lambda l: (-l*LN10)[::-1].copy()                   # log10 ρ topo→base → log σ base→topo (ordem do SimPEG)
    dobs = np.empty(2*len(Z_obs)); dobs[0::2] = -Z_obs.real; dobs[1::2] = -Z_obs.imag; std = np.repeat(sig, 2)
    sim = _sim(GRID_THK[:-1], nz, system)
    dmis = data_misfit.L2DataMisfit(data=data.Data(sim.survey, dobs=dobs, standard_deviation=std), simulation=sim)
    mesh = discretize.TensorMesh([np.asarray(GRID_THK)[::-1]])
    reg = regularization.WeightedLeastSquares(mesh, alpha_s=alpha_s, alpha_x=alpha_x, reference_model=to_m(mrl))
    opt = optimization.ProjectedGNCG(maxIter=max_iter, lower=-np.log(rho_bounds[1]), upper=-np.log(rho_bounds[0]), cg_maxiter=30)
    dirs = [directives.BetaEstimate_ByEig(beta0_ratio=1e1, random_seed=0), directives.BetaSchedule(coolingFactor=2.0, coolingRate=1), directives.TargetMisfit(chifact=1.0)]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        m = inversion.BaseInversion(inverse_problem.BaseInvProblem(dmis, reg, opt), directiveList=dirs).run(to_m(m0l))
    dp = sim.dpred(m); J = sim.getJ(m); J = J['sigma'] if isinstance(J, dict) else np.asarray(J); sens = np.linalg.norm(J/std[:, None], axis=0)[::-1]
    return dict(log10rho=(-m/LN10)[::-1], sens=sens, chi2=float(np.sum(((dp - dobs)/std)**2)/len(dobs)), time_s=time.time() - t0, iters=int(opt.iter))


def doi_mt(sens, Z_obs, thresh=0.1, system=S):
    """DOI = menor entre a profundidade de sensibilidade (≥ 10 % do máximo, por log-profundidade) e a de Bostick na menor frequência."""
    dlz = np.log(Z_BOT/np.maximum(Z_TOP, Z_BOT[0]/2)); s = (sens/dlz)[:-1]; ok_ = np.where(s >= thresh*s.max())[0]
    d_sens = Z_MID[ok_.max()] if len(ok_) else Z_MID[0]; ra, _ = rho_phase(Z_obs, system.freqs)
    return float(min(d_sens, np.sqrt(ra[0]/(2*np.pi*system.freqs[0]*MU0))))


def job(args):
    """Para multiprocessing: args = (chave, Z_obs, sig, kwargs de invert)."""
    chave, Z, sg, kw = args
    return chave, invert(Z, sg, **kw)
