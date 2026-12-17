@echo off
setlocal
rem Mare 074x-12 (based on VODKA v0.7.3). Set your own game dump path below.
set "JOGO=C:\Path\To\Your\Game\game_scarlett_master.exe"

set "MARE=%~dp0"
if not exist "%JOGO%" (echo Game not found: %JOGO% & echo Edit JOGO at the top of this file. & pause & exit /b 1)

rem Only these LARP_ options: none inherited from the window.
for /f "delims==" %%v in ('set LARP_ 2^>nul') do set "%%v="
set "LARP_DLSS_PATH=%MARE%dlss"
set "LARP_FSR_PATH=%MARE%fsr"
set "LARP_FRAME_RATE=60"
set "LARP_PROMPTS=auto"
rem The game's working set is kept at or above 6 GB (fewer stutters on 16 GB PCs).
set "LARP_KEEP_RAM_MB=6144"
rem Compile at start only the pipelines already drawn before.
set "LARP_LAZY_PIPELINES=1"
set "LARP_LAZY_DRAWN_REPLAY=1"
set "LARP_PIPELINE_WORKERS=12"
rem The driver's background shader work: finished and stopped after 600 s in the world.
set "LARP_BG_SHADERS=freeze"
set "LARP_BG_SHADERS_AFTER=600"

pushd "%MARE%"
"%MARE%vodka.exe" run "%JOGO%" --execute --console series-s -- -skipToIIS
set "SAIDA=%errorlevel%"
popd
echo Mare closed with code %SAIDA%.
pause
endlocal & exit /b %SAIDA%
