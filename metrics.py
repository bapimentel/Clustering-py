import numpy as np

def FR_Index(U, ref):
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