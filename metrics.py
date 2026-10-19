import numpy as np

def FR_Index(U, ref):
    U = np.asarray(U, dtype=float)
    ref = np.asarray(ref).reshape(-1)

    if U.ndim != 2:
        raise ValueError(
            f'U deve ser uma matriz bidimensional, mas recebeu shape={U.shape}.'
        )

    # Garante que U tenha formato:
    # número de amostras × número de clusters
    if U.shape[0] != ref.size:
        if U.shape[1] == ref.size:
            U = U.T
        else:
            raise ValueError(
                'As dimensões de U não correspondem ao número de rótulos: '
                f'U.shape={U.shape}, len(ref)={ref.size}.'
            )

    # Transforma rótulos como [1, 3] em [0, 1]
    classes, ref_encoded = np.unique(ref, return_inverse=True)

    nClass = U.shape[1]

    if len(classes) != nClass:
        raise ValueError(
            'O número de classes da referência não corresponde ao número '
            f'de clusters de U: classes reais={len(classes)}, '
            f'clusters fuzzy={nClass}, rótulos={classes.tolist()}.'
        )

    nObj = U.shape[0]
    nPares = nObj * (nObj - 1) / 2.0

    # Mesma medida do laco duplo sobre pares da versao anterior: para cada par,
    # |Ep - Eq|, com E = 1 - ||v1 - v2||^2 / nClass, v = linha de U (Ep) ou
    # indicador da classe (Eq). Para Eq, ||vq1 - vq2||^2 vale 0 (mesma classe)
    # ou 2 (classes diferentes).
    #
    # Se cada linha de U e nao negativa e soma no maximo 1, d = ||vp1 - vp2||^2
    # fica em [0, 2] e o modulo se resolve sem percorrer os pares:
    #   mesma classe:       |Ep - Eq| = d / nClass
    #   classes diferentes: |Ep - Eq| = (2 - d) / nClass
    # As somas de d sobre todos os pares e sobre os pares de cada classe saem de
    # sum_{i<j} ||vi - vj||^2 = n * sum_i ||vi - media||^2, em O(n * nClass).
    if np.all(U >= -1e-12) and np.all(U.sum(axis=1) <= 1.0 + 1e-9):
        soma_d_todos = nObj * np.sum((U - U.mean(axis=0)) ** 2)
        soma_d_mesma = 0.0
        pares_mesma = 0.0
        for k in range(nClass):
            Uk = U[ref_encoded == k]
            nk = Uk.shape[0]
            if nk > 1:
                soma_d_mesma += nk * np.sum((Uk - Uk.mean(axis=0)) ** 2)
            pares_mesma += nk * (nk - 1) / 2.0
        pares_diferentes = nPares - pares_mesma
        soma = (2.0 * pares_diferentes + 2.0 * soma_d_mesma - soma_d_todos) / nClass
    else:
        soma = _soma_pares(U, ref_encoded, nClass)

    fr = 1.0 - soma / nPares
    return fr


def _soma_pares(U, rotulos, nClass, bloco=256):
    # Caso geral (linhas de U fora do simplex): soma |Ep - Eq| par a par, em
    # blocos de linhas, sem laco em Python sobre cada par.
    nObj = U.shape[0]
    normas = np.sum(U ** 2, axis=1)
    soma = 0.0
    for a in range(0, nObj, bloco):
        b = min(nObj, a + bloco)
        distp = normas[a:b, None] + normas[None, :] - 2.0 * (U[a:b] @ U.T)
        distq = 2.0 * (rotulos[a:b, None] != rotulos[None, :])
        diff = np.abs(distp - distq) / nClass
        acima = np.arange(nObj)[None, :] > np.arange(a, b)[:, None]
        soma += diff[acima].sum()
    return soma
