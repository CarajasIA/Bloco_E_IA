"""E3 · Checagem de distribuição das curvas por PCA (tarefa 13).

Pergunta: uma curva (sintética fora da faixa, ou real) parece com as curvas de treino?
Duas medidas no espaço das 60 entradas da rede (30 log10 ρa + 30 fase/90), padronizadas pelo treino:
  * distância de Mahalanobis nos k primeiros componentes (a curva está longe do "centro" do treino?);
  * erro de reconstrução fora desses k componentes (a curva tem uma forma que o treino não tem?).
O escore é o maior dos dois, cada um dividido pelo seu percentil 99 na validação: escore > 1 = fora da distribuição.
"""
import numpy as np


class ChecagemDistribuicao:
    def __init__(self, var_explicada=0.99):
        self.var_explicada = var_explicada

    def ajustar(self, F_treino, F_validacao):
        self.mu = F_treino.mean(0); self.sd = F_treino.std(0) + 1e-8
        X = (F_treino - self.mu)/self.sd; U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        var = s**2/(len(X) - 1); acum = np.cumsum(var)/var.sum()
        self.k = int(np.searchsorted(acum, self.var_explicada) + 1); self.V = Vt[:self.k].T; self.var = var[:self.k]
        self.var_acum = acum
        m, r = self._medidas(F_validacao); self.lim_m, self.lim_r = np.percentile(m, 99), np.percentile(r, 99)
        return self

    def _medidas(self, F):
        X = (np.atleast_2d(F) - self.mu)/self.sd; Zc = X @ self.V
        maha = np.sqrt((Zc**2/self.var).sum(1)); recon = np.sqrt(((X - Zc @ self.V.T)**2).mean(1))
        return maha, recon

    def componentes(self, F):
        return ((np.atleast_2d(F) - self.mu)/self.sd) @ self.V

    def avaliar(self, F):
        """Devolve, por curva: dict com mahalanobis, reconstrucao, escore e fora (escore > 1)."""
        m, r = self._medidas(F); e = np.maximum(m/self.lim_m, r/self.lim_r)
        return [dict(mahalanobis=float(a), reconstrucao=float(b), escore=float(c), fora=bool(c > 1)) for a, b, c in zip(m, r, e)]

    def escore(self, F):
        m, r = self._medidas(F); return np.maximum(m/self.lim_m, r/self.lim_r)
