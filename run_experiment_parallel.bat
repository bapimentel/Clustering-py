@echo off
setlocal
cd /d "%~dp0"

REM Evita excesso de threads internas do NumPy/SciPy.
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1

REM Altere aqui os parametros comuns a todos os metodos.
set DATASET=39
set MC=100
set NREP=100

echo Iniciando os metodos em paralelo...

start "FCM_D" cmd /k python -u experiment_parallel.py --method FCM_D --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_S" cmd /k python -u experiment_parallel.py --method FCM_S --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_PFCV" cmd /k python -u experiment_parallel.py --method FCM_PFCV --dataset %DATASET% --mc %MC% --nrep %NREP%
start "GG" cmd /k python -u experiment_parallel.py --method GG --dataset %DATASET% --mc %MC% --nrep %NREP%
start "GK" cmd /k python -u experiment_parallel.py --method GK --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM" cmd /k python -u experiment_parallel.py --method FCM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "MFCM" cmd /k python -u experiment_parallel.py --method MFCM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_WD" cmd /k python -u experiment_parallel.py --method FCM_WD --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_Mahalanobis" cmd /k python -u experiment_parallel.py --method FCM_Mahalanobis --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_CM" cmd /k python -u experiment_parallel.py --method FCM_CM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_SM" cmd /k python -u experiment_parallel.py --method FCM_SM --dataset %DATASET% --mc %MC% --nrep %NREP%
start "FCM_MahalanobisFisher" cmd /k python -u experiment_parallel.py --method FCM_MahalanobisFisher --dataset %DATASET% --mc %MC% --nrep %NREP%

echo.
echo Todos os processos foram iniciados.
echo.
pause
endlocal
