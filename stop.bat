@echo off
taskkill /f /im uvicorn.exe 2>nul
echo AMOS backend stopped.