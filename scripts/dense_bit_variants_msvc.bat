@echo off
rem Builds tests\validation\dense_digest.cpp with MSVC in several floating-point modes and writes the dumps that
rem are compared (cmp or scripts\dense_dump_diff.py) with the GCC reference dump of scripts/dense_bit_variants.sh.
rem   scripts\dense_bit_variants_msvc.bat WORKDIR ALL_INPUTS.txt
rem WORKDIR gets dg_<variant>.exe, dump_<variant>.bin, digest_<variant>.txt; ALL_INPUTS.txt is the list written by
rem dense_bit_variants.sh (the generator families are read from files, never regenerated, because
rem std::normal_distribution differs between standard libraries).
rem Needs VS 2022 Build Tools (vcvars64.bat); override with: set VCVARS=...
setlocal
set W=%~1
set LIST=%~2
if "%VCVARS%"=="" set VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat
call "%VCVARS%" >nul
set ROOT=%~dp0..
set SRC=%ROOT%\tests\validation\dense_digest.cpp
set INC=/I"%ROOT%\include" /I"%ROOT%\tests\common" /I"%ROOT%\tests\validation"
cl 2> "%W%\msvc_version.txt"
call :one msvc_O2_fpstrict      "/O2 /fp:strict"
call :one msvc_Od_fpstrict      "/Od /fp:strict"
call :one msvc_O2_fpprecise     "/O2 /fp:precise"
call :one msvc_O2_AVX2_fpstrict "/O2 /fp:strict /arch:AVX2"
call :one NEG_msvc_O2_AVX2_fpprecise_contract "/O2 /fp:precise /arch:AVX2 /fp:contract"
call :one NEG_msvc_O2_fpfast    "/O2 /fp:fast"
goto :eof
:one
cl /nologo /std:c++17 /EHsc %~2 %INC% /Fe:"%W%\dg_%1.exe" /Fo:"%W%\obj_%1.obj" "%SRC%" >> "%W%\msvc_build.txt" 2>&1
if exist "%W%\dg_%1.exe" "%W%\dg_%1.exe" --no-families --dump "%W%\dump_%1.bin" --list "%LIST%" > "%W%\digest_%1.txt"
goto :eof
