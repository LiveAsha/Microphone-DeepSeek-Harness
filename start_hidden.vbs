' Hidden launcher for "Moy mikrofon" (TalkType.bat).
' Runs the batch with a HIDDEN console window (style 0) so no black cmd
' box appears at Windows startup; the app lives in the tray.
Dim shell
Set shell = CreateObject("WScript.Shell")
shell.Run "cmd.exe /c ""E:\TT\TalkType.bat""", 0, False
Set shell = Nothing