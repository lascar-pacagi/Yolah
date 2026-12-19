; The Windows installer, a single .exe (Inno Setup 6), from the folder of app/package_windows.py:
;   iscc /DVersion=0.1 /DSource=C:\Yolah\app\build\dist\Yolah app\packaging\yolah.iss
; Installed for the current user: no administrator rights.
[Setup]
AppId=fr.yolah.app
AppName=Yolah
AppVersion={#Version}
DefaultDirName={autopf}\Yolah
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
SetupIconFile=yolah.ico
UninstallDisplayIcon={app}\Yolah.exe
OutputDir={#Source}\..
OutputBaseFilename=Yolah-{#Version}-Setup
Compression=lzma2/normal
LZMANumBlockThreads=1

[Languages]
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; An update: nothing left of the previous version.
Type: filesandordirs; Name: "{app}\assets"
Type: filesandordirs; Name: "{app}\config"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\nnue"

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Yolah"; Filename: "{app}\Yolah.exe"
Name: "{autodesktop}\Yolah"; Filename: "{app}\Yolah.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Yolah.exe"; Description: "{cm:LaunchProgram,Yolah}"; Flags: nowait postinstall skipifsilent
