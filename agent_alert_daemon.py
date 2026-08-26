import os
import glob
import time

def scan_for_errors(known_errors):
    new_alerts = []
    # Search all error logs in the campaign
    err_files = glob.glob("campaign_gpu/results/*/logs/*.err")
    for fpath in err_files:
        if not os.path.exists(fpath):
            continue
            
        with open(fpath, "r", errors="replace") as f:
            lines = f.readlines()
            
        # We only care about the last 20 lines to spot crashes
        tail_lines = lines[-20:]
        
        for i, line in enumerate(tail_lines):
            lower_line = line.lower()
            if "error" in lower_line or "exception" in lower_line or "traceback" in lower_line or "killed" in lower_line:
                # Create a unique signature for this error so we don't alert twice
                sig = fpath + ":" + line.strip()
                if sig not in known_errors:
                    known_errors.add(sig)
                    context = "".join(tail_lines[max(0, i-5):i+5])
                    new_alerts.append(f"ALERT: New error detected in {fpath}\nContext:\n{context}\n")
    return new_alerts

def main():
    print("Starting agent alert daemon. Scanning for errors every 15 minutes...")
    known_errors = set()
    
    # Do an initial silent sweep so we don't alert on old errors from yesterday
    scan_for_errors(known_errors)
    
    while True:
        time.sleep(900) # 15 minutes
        
        alerts = scan_for_errors(known_errors)
        if alerts:
            print("====================================")
            print("AGENT WAKEUP ALERT!")
            for a in alerts:
                print(a)
            print("====================================")
            # Flush stdout so the message is sent to the agent immediately
            import sys
            sys.stdout.flush()
            
        # Also check if SLURM is completely empty
        import subprocess
        res = subprocess.run(["squeue", "-u", "prayush"], capture_output=True, text=True)
        if len(res.stdout.strip().split('\n')) <= 1:
            print("ALERT: ALL SLURM JOBS HAVE FINISHED!")
            import sys
            sys.stdout.flush()
            break

if __name__ == "__main__":
    main()
