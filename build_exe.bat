@echo off
REM Build a standalone detector_app.exe. Must be run ON Windows (PyInstaller cannot cross-compile).
REM Prereqs: Python 3.10-3.12, PyTorch (CUDA build) + requirements-app.txt installed, best.pt in .\weights\
REM Result: dist\detector_app\detector_app.exe  (keep the whole folder; best.pt is copied next to the exe)
pip install pyinstaller || goto :err
pyinstaller --noconfirm --onedir --name detector_app --collect-all ultralytics --collect-all mss detector_app.py || goto :err
copy /Y weights\best.pt dist\detector_app\best.pt || goto :err
copy /Y LICENSE dist\detector_app\LICENSE || goto :err
copy /Y NOTICE.md dist\detector_app\NOTICE.md || goto :err
echo.
echo Done. Run dist\detector_app\detector_app.exe
exit /b 0
:err
echo BUILD FAILED
exit /b 1
