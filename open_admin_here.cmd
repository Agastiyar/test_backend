@echo off
set PATH=E:\3\Git\cmd;%PATH%
powershell -Command "Start-Process cmd -Verb RunAs -ArgumentList '/k cd /d %cd%'"
