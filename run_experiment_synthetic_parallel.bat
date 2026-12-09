@echo off
setlocal
cd /d "%~dp0"

REM Avoid too many internal NumPy/SciPy threads.
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1

REM Change here the parameters shared by every method.
set DATASET=42
set MC=100
set NREP=100

REM One window per method. Available methods (methods/registry.py):
REM FCM FCM_CM FCM_D FCM_MFCM FCM_Mahalanobis FCM_MahalanobisFisher FCM_PFCV FCM_S
REM FCM_SM FCM_WD GG GK IMFCM IMFCM2 IMFCM3 IMFCM4 IMFCM_PSO IMFCM_PSO2 IMFCM_g KMeans MFCM
REM RMFCM (lambda = 1e-3) Auto_RMFCM and the lambda grid RMFCM_0.0001 ... RMFCM_0.3
REM Datasets 47-50 are the scenarios S1-S4 of the RMFCM study.

echo Starting the methods in parallel...

start "FCM_D" cmd /k python -u experiment_synthetic_parallel.py --method FCM_D --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_S" cmd /k python -u experiment_synthetic_parallel.py --method FCM_S --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_PFCV" cmd /k python -u experiment_synthetic_parallel.py --method FCM_PFCV --dataset %DATASET% --mc %MC% --nrep %NREP%
start "GG" cmd /k python -u experiment_synthetic_parallel.py --method GG --dataset %DATASET% --mc %MC% --nrep %NREP%
start "GK" cmd /k python -u experiment_synthetic_parallel.py --method GK --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM" cmd /k python -u experiment_synthetic_parallel.py --method FCM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "MFCM" cmd /k python -u experiment_synthetic_parallel.py --method MFCM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_WD" cmd /k python -u experiment_synthetic_parallel.py --method FCM_WD --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_Mahalanobis" cmd /k python -u experiment_synthetic_parallel.py --method FCM_Mahalanobis --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_CM" cmd /k python -u experiment_synthetic_parallel.py --method FCM_CM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_SM" cmd /k python -u experiment_synthetic_parallel.py --method FCM_SM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_MahalanobisFisher" cmd /k python -u experiment_synthetic_parallel.py --method FCM_MahalanobisFisher --dataset %DATASET% --mc %MC% --nrep %NREP%

echo.
echo All processes were started.
echo.
pause
endlocal
