@echo off
:: Путь к скриптам
set SCRIPT_DIR=scripts

:: Шаг 1: запуск 05_train_event.bat прямо сейчас
echo Starting 05_train_event.bat...
call %SCRIPT_DIR%\05_train_event.bat
echo 05_train_event.bat finished.

:: Шаг 2: ожидание и запуск последующих батников (06-08)
echo Waiting to launch 06-08 batch files...

:: Пауза, чтобы быть уверенным, что 5-й завершился
timeout /t 45 > nul

call %SCRIPT_DIR%\06_train_attr.bat
call %SCRIPT_DIR%\07_test_pipeline.bat
call %SCRIPT_DIR%\08_attr_mlp.bat

echo All remaining batch files finished.
pause