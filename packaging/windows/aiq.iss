; Inno Setup script for the AIQ Windows installer (built by .github/workflows/release.yml).
; Installs for the current user only (no administrator prompt), adds a Start menu entry,
; makes .aiq files open in AIQ on double-click and adds "Compress with AIQ" to PNG/JPG files.

#ifndef AppVer
  #define AppVer "0.0.0"
#endif

[Setup]
AppId={{8A9849A2-A455-49D5-A899-7C225B9590EF}
AppName=AIQ
AppVersion={#AppVer}
AppVerName=AIQ {#AppVer}
AppPublisher=Salih Hamza
AppPublisherURL=https://github.com/salih-hamza/aiq-image-compression
DefaultDirName={localappdata}\Programs\AIQ
DefaultGroupName=AIQ
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ChangesAssociations=yes
OutputDir=..\..\dist
OutputBaseFilename=AIQ-Setup-windows-x64
SetupIconFile=..\..\assets\aiq.ico
UninstallDisplayIcon={app}\aiq.exe
UninstallDisplayName=AIQ
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
turkish.AiqFile=AIQ resmi
english.AiqFile=AIQ image
turkish.CompressWith=AIQ ile sıkıştır
english.CompressWith=Compress with AIQ

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\..\target\release\aiq.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\docs\HOW_TO_USE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\examples\*"; DestDir: "{app}\examples"; Flags: ignoreversion recursesubdirs
Source: "..\..\samples\*"; DestDir: "{app}\samples"; Flags: ignoreversion recursesubdirs
; JPEG XL tools (official libjxl v0.13.0, downloaded by release.yml) for the JPEG XL comparison
Source: "..\..\jxl-win\*"; DestDir: "{app}\jxl"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\AIQ"; Filename: "{app}\aiq.exe"
Name: "{autodesktop}\AIQ"; Filename: "{app}\aiq.exe"; Tasks: desktopicon

[Registry]
; .aiq -> AIQ (per user)
Root: HKCU; Subkey: "Software\Classes\.aiq"; ValueType: string; ValueName: ""; ValueData: "AIQ.Image"; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.aiq"; ValueType: string; ValueName: "Content Type"; ValueData: "image/x-aiq"; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.aiq\OpenWithProgids"; ValueType: string; ValueName: "AIQ.Image"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\AIQ.Image"; ValueType: string; ValueName: ""; ValueData: "{cm:AiqFile}"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\AIQ.Image\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\aiq.exe,0"
Root: HKCU; Subkey: "Software\Classes\AIQ.Image\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\aiq.exe"" ""%1"""
Root: HKCU; Subkey: "Software\Classes\Applications\aiq.exe\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\aiq.exe"" ""%1"""; Flags: uninsdeletekey
; right-click on PNG / JPG: "Compress with AIQ"
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.png\shell\AIQ"; ValueType: string; ValueName: ""; ValueData: "{cm:CompressWith}"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.png\shell\AIQ"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\aiq.exe,0"
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.png\shell\AIQ\command"; ValueType: string; ValueName: ""; ValueData: """{app}\aiq.exe"" ""%1"""
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.jpg\shell\AIQ"; ValueType: string; ValueName: ""; ValueData: "{cm:CompressWith}"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.jpg\shell\AIQ"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\aiq.exe,0"
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.jpg\shell\AIQ\command"; ValueType: string; ValueName: ""; ValueData: """{app}\aiq.exe"" ""%1"""
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.jpeg\shell\AIQ"; ValueType: string; ValueName: ""; ValueData: "{cm:CompressWith}"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.jpeg\shell\AIQ"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\aiq.exe,0"
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.jpeg\shell\AIQ\command"; ValueType: string; ValueName: ""; ValueData: """{app}\aiq.exe"" ""%1"""

[Run]
Filename: "{app}\aiq.exe"; Description: "{cm:LaunchProgram,AIQ}"; Flags: nowait postinstall skipifsilent
