@ECHO OFF

pushd %~dp0

REM Command file for Sphinx documentation (CANA-style: apidoc then html)

if "%SPHINXBUILD%" == "" (
	set SPHINXBUILD=sphinx-build
)
if "%SPHINXAPIDOC%" == "" (
	set SPHINXAPIDOC=sphinx-apidoc
)
set BUILDDIR=build
set APIDIR=source\reference\api
set PACKAGEDIR=..\src\boolmore
set ALLSPHINXOPTS=-d %BUILDDIR%\doctrees %SPHINXOPTS% source

%SPHINXBUILD% >NUL 2>NUL
if errorlevel 9009 (
	echo.
	echo.The 'sphinx-build' command was not found. Make sure you have Sphinx
	echo.installed, then set the SPHINXBUILD environment variable to point
	echo.to the full path of the 'sphinx-build' executable. Alternatively you
	echo.may add the Sphinx directory to PATH.
	echo.
	echo.If you don't have Sphinx installed, grab it from
	echo.https://www.sphinx-doc.org/
	exit /b 1
)

if "%1" == "" goto help
if "%1" == "help" goto help
if "%1" == "clean" goto clean
if "%1" == "apidoc" goto apidoc
if "%1" == "html" goto html

echo.Unknown target "%1". Use "make.bat help".
goto end

:help
echo.Please use `make ^<target^>` where ^<target^> is one of
echo.  html    to make standalone HTML files (runs apidoc first)
echo.  apidoc  to regenerate package-scanned API RST under %APIDIR%
echo.  clean   to remove build products and generated API RST
goto end

:clean
rmdir /s /q %BUILDDIR% 2>NUL
rmdir /s /q %APIDIR% 2>NUL
goto end

:apidoc
rmdir /s /q %APIDIR% 2>NUL
mkdir %APIDIR% 2>NUL
%SPHINXAPIDOC% -o %APIDIR% -f -e -M -T %PACKAGEDIR%
echo.API RST written to %APIDIR%\
goto end

:html
call :apidoc
%SPHINXBUILD% -b html %ALLSPHINXOPTS% %BUILDDIR%\html
echo.
echo.Build finished. The HTML pages are in %BUILDDIR%\html.
goto end

:end
popd
