@echo off
REM ============================================================
REM  Sojourner AI - one-click Cloudflare Tunnel setup
REM  Steps: login -> create -> route -> run
REM  Login opens a browser so you can authorize Cloudflare.
REM ============================================================
setlocal enabledelayedexpansion
set CF=C:\Users\Administrator\cloudflared\cloudflared.exe
set DOMAIN=sojourner-ai.com
set TUNNEL=sojourner

if not exist "%CF%" (
    echo [ERROR] cloudflared not found at %CF%
    echo Install it first, then re-run this script.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Sojourner AI - Cloudflare Tunnel one-click setup
echo  Domain : %DOMAIN%
echo ============================================================
echo.
echo  Choose a step (run in order 1 -> 2 -> 3 -> 4):
echo    [1] login   - open browser, sign in to Cloudflare and authorize
echo    [2] create  - create tunnel "sojourner" (after login)
echo    [3] route   - point sojourner-ai.com DNS to the tunnel
echo    [4] run     - start the tunnel (keep this window open)
echo    [q] quit
echo.
set /p STEP="Enter step (1/2/3/4/q): "

if "%STEP%"=="1" goto login
if "%STEP%"=="2" goto create
if "%STEP%"=="3" goto route
if "%STEP%"=="4" goto run
if /i "%STEP%"=="q" exit /b 0
echo [ERROR] unknown step
pause
exit /b 1

:login
echo.
echo Opening browser to sign in to Cloudflare...
"%CF%" tunnel login
echo.
echo After authorization, a cert.pem is saved under:
echo   %%USERPROFILE%%\.cloudflared\
echo Next run step 2 (create).
pause
exit /b 0

:create
echo.
echo Creating tunnel "%TUNNEL%"...
"%CF%" tunnel create %TUNNEL%
echo.
echo Done. The tunnel UUID and its <UUID>.json credentials file were
echo saved under %%USERPROFILE%%\.cloudflared\
echo Next run step 3 (route).
pause
exit /b 0

:route
echo.
echo Routing DNS %DOMAIN% to tunnel %TUNNEL%...
"%CF%" tunnel route dns %TUNNEL% %DOMAIN%
echo Routing www subdomain...
"%CF%" tunnel route dns %TUNNEL% www.%DOMAIN%
echo.
echo Writing ingress config to %%USERPROFILE%%\.cloudflared\sojourner.yml ...
set OUT=%USERPROFILE%\.cloudflared\sojourner.yml
if not exist "%USERPROFILE%\.cloudflared" mkdir "%USERPROFILE%\.cloudflared"
(
echo tunnel: %TUNNEL%
echo ingress:
echo   - hostname: %DOMAIN%
echo     service: http://127.0.0.1:8766
echo     originRequest:
echo       httpHostHeader: %DOMAIN%
echo       connectTimeout: 30s
echo       noTLSVerify: false
echo   - hostname: www.%DOMAIN%
echo     service: http://127.0.0.1:8766
echo     originRequest:
echo       httpHostHeader: www.%DOMAIN%
echo   - service: http_status:404
) > "%OUT%"
echo.
echo Config written to %OUT%
echo (cloudflared auto-locates the tunnel credentials by the tunnel name)
echo.
echo Next run step 4 (run).
pause
exit /b 0

:run
echo.
echo Starting tunnel. KEEP THIS WINDOW OPEN. Press Ctrl+C to stop.
echo Your site will be live at https://%DOMAIN%
"%CF%" tunnel --config "%USERPROFILE%\.cloudflared\sojourner.yml" run
pause
exit /b 0
