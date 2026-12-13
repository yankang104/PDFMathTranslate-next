@echo off
setlocal enabledelayedexpansion

set PYTHON_URL=https://www.python.org/ftp/python/3.12.7/python-3.12.7-embed-amd64.zip
set PIP_URL=https://bootstrap.pypa.io/get-pip.py
set HF_ENDPOINT=https://hf-mirror.com
set PIP_MIRROR=https://mirrors.aliyun.com/pypi/simple

if not exist pdf2zh_dist/python.exe (
    powershell -Command "& {Invoke-WebRequest -Uri !PYTHON_URL! -OutFile python.zip}"
    powershell -Command "& {Expand-Archive -Path python.zip -DestinationPath pdf2zh_dist -Force}"
    del python.zip
    echo import site >> pdf2zh_dist/python312._pth
)
cd pdf2zh_dist

if not exist Scripts/pip.exe (
    powershell -Command "& {Invoke-WebRequest -Uri !PIP_URL! -OutFile get-pip.py}"
    python get-pip.py
)
path Scripts

pip install --no-warn-script-location --upgrade setuptools -i !PIP_MIRROR!
pip install --no-warn-script-location --upgrade -i !PIP_MIRROR! ^
    "https://github.com/yankang104/BabelDOC/releases/download/v0.8.2-yk.1/babeldoc-0.8.2%%2Byk.1-cp312-cp312-win_amd64.whl" ^
    "https://github.com/yankang104/PDFMathTranslate-next/releases/download/v2.10.2-yk.1/pdf2zh_next-2.10.2%%2Byk.1-py3-none-any.whl"
if errorlevel 1 exit /b 1
pdf2zh --gui

pause
