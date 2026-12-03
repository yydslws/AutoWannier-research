import csv, os, subprocess, sys, time
from pathlib import Path
with open("TBG76/cpu.csv","w", buffering=1) as out:
    rows=csv.writer(out)
    rows.writerow(["unix_time_s","cpu_seconds"])
    proc=subprocess.Popen(sys.argv[1:], start_new_session=True)
    while proc.poll() is None:
        ticks=0
        for path in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields=path.read_text().rsplit(")",1)[1].split()
                if int(fields[3])==proc.pid:
                    ticks+=sum(map(int,fields[11:15]))
            except (OSError,IndexError):
                continue
        rows.writerow([time.time(),ticks/os.sysconf("SC_CLK_TCK")])
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    sys.exit(proc.returncode)
