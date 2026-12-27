<#
.SYNOPSIS
    Local Windows build helper for the Smart Irrigation Bridge (Minecraft 26.3 Fabric mod).

.DESCRIPTION
    Checks Java 25 availability, checks Gradle wrapper files, runs the Gradle build,
    stops immediately on failure, and verifies the generated mod JAR under build\libs.
    Does NOT install any software automatically.
#>

$ErrorActionPreference = "Stop"
$ModDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ModDir

Write-Host "=== Smart Irrigation Bridge - Windows Build Check ===" -ForegroundColor Cyan
Write-Host "Project directory: $ModDir"

# 1. Check Java 25
$javaCmd = Get-Command java -ErrorAction SilentlyContinue
if (-not $javaCmd) {
    Write-Host "[ERROR] 'java' was not found on PATH." -ForegroundColor Red
    Write-Host "Install JDK 25 (e.g. Eclipse Temurin 25), restart PowerShell, and re-run this script."
    Write-Host "Manual install command: winget install EclipseAdoptium.Temurin.25.JDK"
    exit 1
}

Write-Host "`n[1/4] Checking Java version..." -ForegroundColor Yellow
$javaVersionOutput = (& java -version 2>&1 | Out-String).Trim()
Write-Host $javaVersionOutput

if ($javaVersionOutput -notmatch '"25(\.|-|")') {
    Write-Host "[ERROR] JDK 25 is required for Minecraft 26.3." -ForegroundColor Red
    Write-Host "Detected Java output above does not appear to be version 25."
    Write-Host "Please install JDK 25 and ensure JAVA_HOME and PATH point to it."
    exit 1
}
Write-Host "[OK] Java 25 detected." -ForegroundColor Green

# 2. Check javac
$javacCmd = Get-Command javac -ErrorAction SilentlyContinue
if (-not $javacCmd) {
    Write-Host "[ERROR] 'javac' compiler was not found on PATH (JRE installed instead of JDK?)." -ForegroundColor Red
    Write-Host "Install a full JDK 25 distribution, not just a JRE."
    exit 1
}
Write-Host (& javac -version 2>&1)

# 3. Check Gradle wrapper files
Write-Host "`n[2/4] Checking Gradle wrapper files..." -ForegroundColor Yellow
$gradlewBat = Join-Path $ModDir "gradlew.bat"
$wrapperJar = Join-Path $ModDir "gradle\wrapper\gradle-wrapper.jar"
$wrapperProps = Join-Path $ModDir "gradle\wrapper\gradle-wrapper.properties"

if (-not (Test-Path $gradlewBat) -or -not (Test-Path $wrapperJar)) {
    Write-Host "[ERROR] Gradle wrapper files are missing:" -ForegroundColor Red
    if (-not (Test-Path $gradlewBat)) { Write-Host "  - Missing: gradlew.bat" }
    if (-not (Test-Path $wrapperJar)) { Write-Host "  - Missing: gradle\wrapper\gradle-wrapper.jar" }
    Write-Host "`nTo generate the wrapper (Gradle 9.7.1), install Gradle locally and run:"
    Write-Host "  cd `"$ModDir`""
    Write-Host "  gradle wrapper --gradle-version=9.7.1"
    Write-Host "Then re-run: .\build_windows.ps1"
    exit 1
}
if (-not (Test-Path $wrapperProps)) {
    Write-Host "[ERROR] Missing gradle\wrapper\gradle-wrapper.properties." -ForegroundColor Red
    exit 1
}
Write-Host "[OK] Gradle wrapper files present." -ForegroundColor Green

# 4. Run Gradle build
Write-Host "`n[3/4] Running .\gradlew.bat build ..." -ForegroundColor Yellow
& $gradlewBat build
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n[ERROR] Gradle build FAILED with exit code $LASTEXITCODE." -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "[OK] Gradle build succeeded." -ForegroundColor Green

# 5. Verify generated mod JAR
Write-Host "`n[4/4] Verifying generated JAR in build\libs..." -ForegroundColor Yellow
$libsDir = Join-Path $ModDir "build\libs"
if (-not (Test-Path $libsDir)) {
    Write-Host "[ERROR] Expected directory not found: $libsDir" -ForegroundColor Red
    exit 1
}

$expectedJar = Get-ChildItem -Path $libsDir -Filter "smart_irrigation_bridge-*.jar" |
    Where-Object { $_.Name -notlike "*-sources.jar" -and $_.Name -notlike "*-dev.jar" } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if (-not $expectedJar) {
    Write-Host "[ERROR] No compiled mod JAR found in $libsDir." -ForegroundColor Red
    Get-ChildItem -Path $libsDir | Format-Table Name, Length
    exit 1
}

Write-Host "`n[SUCCESS] Build complete!" -ForegroundColor Green
Write-Host "Mod JAR path: $($expectedJar.FullName)"
Write-Host "Size:         $($expectedJar.Length) bytes"
exit 0
