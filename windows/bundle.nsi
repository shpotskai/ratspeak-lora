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
!define MUI_WELCOMEPAGE_TEXT "Будет установлен Ratspeak LoRa — одно приложение: сообщения, сеть и радио (RNode) в одном окне и одном процессе.$\r$\n$\r$\nЕсли стоят официальные Ratspeak и Ratspeak Core, они будут обновлены до этой сборки. Личности и переписка сохраняются.$\r$\n$\r$\nЗакрой Ratspeak перед установкой.$\r$\n$\r$\n$_CLICK"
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

  ; One app: the network runs inside Ratspeak now. A separate Ratspeak Core
  ; from an earlier install goes (its uninstaller stops it first); identities stay.
  ${If} ${FileExists} "$LOCALAPPDATA\Ratspeak Core\uninstall.exe"
    DetailPrint "Убираю отдельный Ratspeak Core…"
    ExecWait '"$LOCALAPPDATA\Ratspeak Core\uninstall.exe" /S _?=$LOCALAPPDATA\Ratspeak Core'
    Delete "$LOCALAPPDATA\Ratspeak Core\uninstall.exe"
    RMDir "$LOCALAPPDATA\Ratspeak Core"
  ${EndIf}
  DeleteRegValue HKCU "Software\Microsoft\Windows\CurrentVersion\Run" "Ratspeak Core"
  nsExec::Exec 'taskkill /F /IM ratspeak-core.exe'
  Pop $0
  nsExec::Exec 'taskkill /F /IM ratspeakd.exe'
  Pop $0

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
  ${EndIf}
FunctionEnd
