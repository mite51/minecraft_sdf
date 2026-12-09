@echo off
setlocal
cmake -B build
if errorlevel 1 exit /b 1
cmake --build build --config Release --parallel
if errorlevel 1 exit /b 1
start "" build\Release\minecraft_sdf.exe %*
