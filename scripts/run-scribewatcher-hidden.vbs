' Launches run-scribewatcher.cmd with no console window (wscript is a GUI
' process, so Task Scheduler shows nothing at logon).
Dim fso, shell
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
shell.Run """" & fso.GetParentFolderName(WScript.ScriptFullName) & "\run-scribewatcher.cmd""", 0, False
