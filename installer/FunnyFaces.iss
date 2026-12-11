; Inno Setup 6 script: packs dist\FunnyFaces\ into dist\FunnyFaces-Setup.exe.
; Built by build.ps1, which passes the version:  ISCC /DAppVersion=x.y.z installer\FunnyFaces.iss
;
; Installs per user (no administrator rights) into %LOCALAPPDATA%\Programs\Funny Faces by default. Run the setup
; with /ALLUSERS (or choose "for all users" in the first dialog) to install into Program Files for everyone.
; Silent install:  FunnyFaces-Setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART [/ALLUSERS]
; Add /LAUNCH to start the app after a silent install (used by the in-app update).

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "Funny Faces"
#define AppExe "FunnyFaces.exe"
; Must match SetCurrentProcessExplicitAppUserModelID in funnyfaces/app.py, so the taskbar groups the running
; app with its shortcut and shows the right icon.
#define AppUserModelID "FunnyFaces.App"

[Setup]
AppId={{A997EE3B-6942-4059-8CA9-805E8196FE02}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Funny Faces contributors
AppPublisherURL=https://github.com/t11z/funnyfaces
AppSupportURL=https://github.com/t11z/funnyfaces/issues
AppUpdatesURL=https://github.com/t11z/funnyfaces/releases
VersionInfoVersion={#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename=FunnyFaces-Setup
SetupIconFile=..\funnyfaces\assets\icon.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; files of an older version that the new one no longer ships
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\FunnyFaces\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "{#AppUserModelID}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "{#AppUserModelID}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
; In-app update (funnyfaces/updater.py): the app runs this setup silently with /LAUNCH and quits; start the new
; version afterwards, as the user who started the update, never elevated.
Filename: "{app}\{#AppExe}"; Flags: nowait runasoriginaluser; Check: LaunchAfterUpdate

[Code]
function LaunchAfterUpdate: Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), '/LAUNCH') = 0 then
      Result := True;
end;
