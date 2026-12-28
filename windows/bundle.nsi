; Ratspeak LoRa: one installer for Windows. Runs the Ratspeak Core and Ratspeak
; installers of the same build silently, one after the other, for this user.
Unicode true
ManifestDPIAware true
RequestExecutionLevel user
SetCompressor /SOLID lzma

!ifndef VERSION
  !define VERSION "dev"
!endif

!include "MUI2.nsh"
!include "LogicLib.nsh"

Name "Ratspeak LoRa"
OutFile "RatspeakLoRa-windows-x64-setup.exe"
BrandingText "Ratspeak LoRa ${VERSION}"
ShowInstDetails show

!define MUI_ICON "icon.ico"
!define MUI_WELCOMEPAGE_TITLE "Ratspeak LoRa ${VERSION}"
!define MUI_WELCOMEPAGE_TEXT "Будет установлен Ratspeak LoRa: мессенджер вместе с сетью и радио (Ratspeak Core) — одно приложение, один значок в трее.$\r$\n$\r$\nЕсли стоят официальные Ratspeak и Ratspeak Core, они будут обновлены до этой сборки. Личности и переписка сохраняются.$\r$\n$\r$\nЗакрой Ratspeak перед установкой.$\r$\n$\r$\n$_CLICK"
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Запустить Ratspeak"
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchRatspeak

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_LANGUAGE "Russian"

Section "Install"
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"

  DetailPrint "Устанавливаю Ratspeak Core LoRa…"
  File "/oname=$PLUGINSDIR\core-setup.exe" "core-setup.exe"
  ExecWait '"$PLUGINSDIR\core-setup.exe" /S' $0
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "Ratspeak Core не установился (код $0). Закрой Ratspeak и Ratspeak Core и запусти установку ещё раз."
    Abort
  ${EndIf}

  DetailPrint "Устанавливаю Ratspeak LoRa…"
  File "/oname=$PLUGINSDIR\app-setup.exe" "app-setup.exe"
  ExecWait '"$PLUGINSDIR\app-setup.exe" /S' $0
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "Ratspeak не установился (код $0). Закрой Ratspeak и запусти установку ещё раз."
    Abort
  ${EndIf}

  DetailPrint "Готово."
SectionEnd

Function LaunchRatspeak
  ${If} ${FileExists} "$LOCALAPPDATA\Ratspeak\ratspeak.exe"
    Exec '"$LOCALAPPDATA\Ratspeak\ratspeak.exe"'
  ${ElseIf} ${FileExists} "$LOCALAPPDATA\Ratspeak Core\ratspeak-core.exe"
    Exec '"$LOCALAPPDATA\Ratspeak Core\ratspeak-core.exe"'
  ${EndIf}
FunctionEnd
