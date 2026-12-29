; Mashup Studio Windows Installer Script (InnoSetup 6+)
; Licensing Track B (Permissive / LGPLv3) — Multi-File Directory Build ONLY.
;
; IMPORTANT PACKAGING RULES:
; 1. Wraps a multi-file directory build (`--onedir` from PyInstaller or `--standalone`
;    from Nuitka). NEVER package `--onefile` executables (slow startup unpacking of
;    PySide6/ONNX Runtime/wgpu-native and Microsoft Defender bootloader false positives).
; 2. Model weights (.onnx/.ckpt/.pth) are NOT bundled in this installer; Mashup Studio
;    downloads SHA-256 verified weights into platformdirs user_data_dir on first launch.
; 3. Portable drive relocation: Mashup Studio uses `platformdirs` and automatically
;    honors `WIN_PD_OVERRIDE_*` environment variables (for example
;    `WIN_PD_OVERRIDE_DATA_DIR`, `WIN_PD_OVERRIDE_CACHE_DIR`, and
;    `WIN_PD_OVERRIDE_CONFIG_DIR`) when Windows DJs relocate multi-gigabyte model
;    checkpoints and separated 32-bit float stem caches onto secondary drives.
;
; Code signing:
;   Configure InnoSetup SignTool via CLI:
;     iscc /DSIGN_ENABLED "/Smashup_signtool=signtool.exe sign /fd sha256 /tr http://timestamp.digicert.com /td sha256 /a $f" packaging\windows\mashup_studio.iss

#define MyAppName "Mashup Studio"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "Mashup Studio Contributors"
#define MyAppURL "https://github.com/mashup-studio/mashup-studio"
#define MyAppExeName "mashup-studio.exe"
#define MyAppAssocName "Mashup Studio Project"
#define MyAppAssocExt ".mashup"
#define MyAppAssocKey "MashupStudio.Project"

; Path to the multi-file --onedir / --standalone distribution directory
#ifndef SourceDistDir
  #define SourceDistDir "..\..\dist\mashup-studio"
#endif

[Setup]
AppId={{8D62C3A1-4B9E-4F2B-9A41-6E0F5D8C1A24}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesAssociations=yes
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
OutputDir=..\..\dist\installer
OutputBaseFilename=MashupStudio-{#MyAppVersion}-win64-setup
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
; Authenticode signing via InnoSetup SignTool (configure with /DSIGN_ENABLED /Smashup_signtool=...)
#ifdef SIGN_ENABLED
SignTool=mashup_signtool
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "associate_mashup"; Description: "Associate .mashup project files with {#MyAppName}"; GroupDescription: "File Associations:"

[Files]
; Bundle the entire multi-file --onedir / --standalone directory tree (wgpu-native, PySide6, ONNX Runtime, _dsp_stretch, _rt_audio)
Source: "{#SourceDistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
; Register non-destructive .mashup project manifest association
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocExt}\OpenWithProgids"; ValueType: string; ValueName: "{#MyAppAssocKey}"; ValueData: ""; Flags: uninsdeletevalue; Tasks: associate_mashup
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocKey}"; ValueType: string; ValueName: ""; ValueData: "{#MyAppAssocName}"; Flags: uninsdeletekey; Tasks: associate_mashup
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocKey}\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"; Tasks: associate_mashup
Root: HKA; Subkey: "Software\Classes\{#MyAppAssocKey}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --project ""%1"""; Tasks: associate_mashup

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
