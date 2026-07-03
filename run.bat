@echo off
if exist .env (
    for /f "tokens=*" %%a in (.env) do set %%a
)
uvicorn src.app:app --host %HOST% --port %PORT%
