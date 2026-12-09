@echo off
setlocal

REM Always run from the folder where this .bat file is.
cd /d "%~dp0"

REM Keep each NumPy/SciPy process from starting several internal threads.
REM This way the main parallelism is one process per method.
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
set PYTHONUNBUFFERED=1

set "SCRIPT=experiment_real_parallel.py"

REM Methods to run, one window each. Available methods (methods/registry.py):
REM FCM FCM_CM FCM_D FCM_MFCM FCM_Mahalanobis FCM_MahalanobisFisher FCM_PFCV FCM_S
REM FCM_SM FCM_WD GG GK IMFCM IMFCM2 IMFCM3 IMFCM4 IMFCM_PSO IMFCM_PSO2 IMFCM_g KMeans MFCM
REM RMFCM (lambda = 1e-3) Auto_RMFCM and the lambda grid RMFCM_1e-05 RMFCM_0.0001 RMFCM_0.01 RMFCM_0.1 ...

echo ============================================================
echo Starting the methods in independent Python processes...
echo ============================================================

for %%M in (IMFCM IMFCM2 IMFCM3 FCM_D FCM_S GK FCM MFCM FCM_MFCM FCM_WD) do (
    echo Starting %%M...
    start "%%M" cmd /k python -u "%SCRIPT%" --method %%M
)

echo.
echo All processes were started.
echo Each window runs one method.
echo The results go to results_real\METHOD_NAME\
echo.
pause
endlocal
