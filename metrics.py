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
    nClass = U.shape[1]

    soma = 0

    for i in range(nObj):
        vp1 = U[i, :]

        vq1 = np.zeros(nClass)
        vq1[int(ref[i]) - 1] = 1.0

        if i > 0:
            for j in range(i):
                vp2 = U[j, :]

                distp = np.sum(np.square(vp1 - vp2)) / nClass
                Ep = 1.0 - distp

                vq2 = np.zeros(nClass)
                vq2[int(ref[j]) - 1] = 1.0

                distq = np.sum(np.square(vq1 - vq2)) / nClass
                Eq = 1.0 - distq

                soma += abs(Ep - Eq)

    fr = 1.0 - soma / (nObj * (nObj - 1) / 2.0)
    return fr