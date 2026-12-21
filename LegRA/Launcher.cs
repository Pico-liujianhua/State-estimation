using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
class Launcher {
    static void Main() {
        string dir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "LegRA");
        try {
            var psi = new ProcessStartInfo(Path.Combine(dir, @"runtime\pythonw.exe"), "-E -s -X utf8 field.py");
            psi.WorkingDirectory = dir;
            psi.UseShellExecute = false;
            psi.RedirectStandardError = true;
            psi.StandardErrorEncoding = System.Text.Encoding.UTF8;
            using (var app = Process.Start(psi)) {
                string error = app.StandardError.ReadToEnd();
                app.WaitForExit();
                if (app.ExitCode != 0) MessageBox.Show(error + "\nExit code " + app.ExitCode, "LegRA Field");
            }
        } catch (Exception e) { MessageBox.Show(e.Message, "LegRA Field"); }
    }
}
