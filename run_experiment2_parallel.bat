@echo off
setlocal

REM Executa sempre a partir da pasta onde este .bat esta localizado.
cd /d "%~dp0"

REM Evita que cada processo NumPy/SciPy crie varias threads internas.
REM Assim, o paralelismo principal fica sendo 1 processo por metodo.
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
set PYTHONUNBUFFERED=1

set "SCRIPT=experiment2_parallel.py"

echo ============================================================
echo Iniciando os metodos em processos Python independentes...
echo ============================================================

for %%M in (FCM_D FCM_S FCM_PFCV GG GK FCM MFCM FCM_WD FCM_Mahalanobis FCM_CM FCM_SM FCM_MahalanobisFisher) do (
    echo Iniciando %%M...
    start "%%M" cmd /k python -u "%SCRIPT%" --method %%M
)

echo.
echo Todos os processos foram iniciados.
echo Cada janela corresponde a um metodo.
echo Os resultados ficam em results_real\NOME_DO_METODO\
echo.
pause
endlocal
