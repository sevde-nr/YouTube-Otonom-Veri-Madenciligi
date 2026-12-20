' Starts scripts\run_collector.ps1 with NO console window (Task Scheduler action), passes the arguments through
' and returns the script's exit code. Same pattern as run_hidden.vbs (autopilot). The DPAPI key handling stays
' inside run_collector.ps1; this launcher never sees the key.
Option Explicit
Dim sh, fso, scriptDir, args, i, a, cmd
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
args = ""
For i = 0 To WScript.Arguments.Count - 1
    a = WScript.Arguments(i)
    If InStr(a, " ") > 0 Then a = Chr(34) & a & Chr(34)
    args = args & " " & a
Next
cmd = "powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File " & _
      Chr(34) & scriptDir & "\run_collector.ps1" & Chr(34) & args
WScript.Quit sh.Run(cmd, 0, True)
