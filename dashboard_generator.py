import os
import glob
import subprocess
import time
import json
from datetime import datetime

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Campaign Dashboard | Antigravity</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-color: #0b0f19;
            --surface: rgba(255, 255, 255, 0.05);
            --surface-hover: rgba(255, 255, 255, 0.1);
            --accent: #00ffcc;
            --accent-glow: rgba(0, 255, 204, 0.4);
            --success: #22c55e;
            --pending: #64748b;
            --running: #3b82f6;
            --failed: #ef4444;
            --relaunched: #f59e0b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
        }}
        
        body {{
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-color);
            background-image: 
                radial-gradient(at 0% 0%, rgba(15, 23, 42, 1) 0, transparent 50%), 
                radial-gradient(at 100% 100%, rgba(30, 58, 138, 0.15) 0, transparent 50%);
            color: var(--text-main);
            margin: 0;
            padding: 40px 20px;
            min-height: 100vh;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            margin-bottom: 40px;
            padding-bottom: 20px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        
        h1 {{
            font-size: 2.5rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(135deg, #fff, var(--text-muted));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        
        .last-updated {{
            color: var(--accent);
            font-size: 0.9rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            text-shadow: 0 0 10px var(--accent-glow);
        }}
        
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 25px;
            margin-bottom: 50px;
        }}
        
        .card {{
            background: var(--surface);
            backdrop-filter: blur(10px);
            border-radius: 16px;
            padding: 30px;
            border: 1px solid rgba(255,255,255,0.05);
            box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
            transition: transform 0.3s ease, border-color 0.3s ease;
        }}
        
        .card:hover {{
            transform: translateY(-5px);
            border-color: rgba(255,255,255,0.15);
        }}
        
        .card h2 {{
            margin-top: 0;
            font-size: 1.5rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        
        .stats {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
            margin-top: 20px;
        }}
        
        .stat-box {{
            background: rgba(0,0,0,0.2);
            padding: 15px;
            border-radius: 10px;
            text-align: center;
        }}
        
        .stat-value {{
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 5px;
        }}
        
        .stat-label {{
            font-size: 0.8rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        
        .detailed-section {{
            margin-top: 50px;
        }}
        
        .injection-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(45px, 1fr));
            gap: 8px;
            margin-top: 15px;
        }}
        
        .injection-box {{
            aspect-ratio: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            background: var(--pending);
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.1);
            color: white;
            text-decoration: none;
        }}
        
        .injection-box:hover {{
            transform: scale(1.1);
            z-index: 10;
        }}
        
        .status-converged {{ background: var(--success); box-shadow: 0 0 15px rgba(34, 197, 94, 0.4); }}
        .status-completed {{ background: var(--success); opacity: 0.8; }}
        .status-running {{ background: var(--running); animation: pulse 2s infinite; }}
        .status-relaunched {{ background: var(--relaunched); }}
        .status-failed {{ background: var(--failed); }}
        .status-pending {{ background: var(--pending); opacity: 0.3; }}
        
        @keyframes pulse {{
            0% {{ box-shadow: 0 0 0 0 rgba(59, 130, 246, 0.7); }}
            70% {{ box-shadow: 0 0 0 10px rgba(59, 130, 246, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(59, 130, 246, 0); }}
        }}
        
        .legend {{
            display: flex;
            gap: 20px;
            margin-top: 20px;
            font-size: 0.9rem;
            color: var(--text-muted);
        }}
        
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        
        .legend-color {{
            width: 12px;
            height: 12px;
            border-radius: 3px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>Campaign Dashboard</h1>
                <p style="color: var(--text-muted); margin-top: 5px;">Real-time execution monitoring for gravitational-wave PE</p>
            </div>
            <div class="last-updated">Last Updated: {timestamp}</div>
        </header>
        
        <div class="summary-grid">
            {cards_html}
        </div>
        
        <div class="detailed-section">
            <h2 style="font-size: 2rem; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 10px;">Detailed Injection Status (Click for details)</h2>
            {grids_html}
        </div>
    </div>
</body>
</html>
"""

DETAILS_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Details: {track} #{idx} | Antigravity</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
    <style>
        body {{
            font-family: 'Outfit', sans-serif;
            background-color: #0b0f19;
            color: #f8fafc;
            margin: 0;
            padding: 40px;
        }}
        h1 {{ margin-top: 0; color: #00ffcc; }}
        a.back {{ color: #00ffcc; text-decoration: none; display: inline-block; margin-bottom: 20px; font-weight: 600; border: 1px solid #00ffcc; padding: 8px 16px; border-radius: 8px; }}
        a.back:hover {{ background: rgba(0,255,204,0.1); }}
        .box {{ background: rgba(255,255,255,0.05); padding: 20px; border-radius: 12px; margin-bottom: 20px; border: 1px solid rgba(255,255,255,0.1); }}
        .status {{ display: inline-block; padding: 5px 12px; border-radius: 20px; font-weight: bold; font-size: 0.9rem; text-transform: uppercase; background: rgba(255,255,255,0.1); }}
        pre {{ background: rgba(0,0,0,0.5); padding: 15px; border-radius: 8px; overflow-x: auto; font-family: monospace; font-size: 0.9rem; color: #cbd5e1; white-space: pre-wrap; }}
        img {{ max-width: 100%; border-radius: 8px; border: 1px solid rgba(255,255,255,0.1); margin-top: 20px; }}
    </style>
</head>
<body>
    <a href="index.html" class="back">&larr; Back to Dashboard</a>
    <h1>Injection {idx} ({track})</h1>
    
    <div class="box">
        <h2>Status: <span class="status">{status}</span></h2>
        
        {content_html}
        
    </div>
</body>
</html>
"""

def get_job_status(track_name, num_jobs=100):
    status = {}
    
    res = subprocess.run(["squeue", "-u", "prayush", "-o", "%i %50j %T"], capture_output=True, text=True)
    running_jobs = set()
    pending_jobs = set()
    relaunched_jobs = set()
    
    job_prefix = ""
    if track_name == "phenomd_hmc":
        job_prefix = "pe_phenomd_hmc" 
    elif track_name == "esigma_gpry":
        job_prefix = "pe_esigma_gpry"
    elif track_name == "phenomd_gpry":
        job_prefix = "pe_phenomd_gpry"
        
    for line in res.stdout.strip().split('\n')[1:]:
        parts = line.split()
        if len(parts) >= 3:
            jid, jname, state = parts[0], parts[1], parts[2]
            
            if "_" in jid:
                base, idx_part = jid.split("_", 1)
                indices = []
                if "[" in idx_part:
                    idx_part = idx_part.strip("[]").split("%")[0]
                    if "-" in idx_part:
                        s, e = map(int, idx_part.split("-"))
                        indices = list(range(s, e+1))
                    else:
                        indices = [int(idx_part)]
                else:
                    try:
                        indices = [int(idx_part)]
                    except:
                        pass
                        
            if "relaunch" in jname and track_name == "phenomd_hmc":
                try:
                    relaunched_jobs.add(int(jname.split("_")[-1]))
                except:
                    pass
            elif jname.startswith(job_prefix):
                    for idx in indices:
                        if state == "RUNNING":
                            running_jobs.add(idx)
                        else:
                            pending_jobs.add(idx)
                            
    for i in range(num_jobs):
        run_dir = f"campaign_gpu/results/{track_name}/{i}"
        status[i] = "pending"
        
        if os.path.exists(os.path.join(run_dir, ".converged")):
            status[i] = "converged"
        elif os.path.exists(os.path.join(run_dir, "posterior_samples.npy")):
            status[i] = "completed"
        elif i in relaunched_jobs:
            status[i] = "relaunched"
        elif i in running_jobs:
            status[i] = "running"
        elif i in pending_jobs:
            status[i] = "pending"
        else:
            status[i] = "failed"
            
    return status

def generate_details_page(track, idx, status):
    content = ""
    
    # Check for corner plot
    img_path = f"../results/{track}/{idx}/corner_thinned.png"
    if os.path.exists(f"campaign_gpu/results/{track}/{idx}/corner_thinned.png"):
        content += f"<h3>Corner Plot (Thinned)</h3><img src='{img_path}' alt='Corner Plot'>"
        
    img_path2 = f"../results/{track}/{idx}/corner.png"
    if os.path.exists(f"campaign_gpu/results/{track}/{idx}/corner.png"):
        content += f"<h3>Corner Plot</h3><img src='{img_path2}' alt='Corner Plot'>"
        
    # Check for logs
    err_log = f"campaign_gpu/results/{track}/logs/pe_{idx}.err"
    if os.path.exists(err_log):
        with open(err_log, "r", errors="replace") as f:
            lines = f.readlines()[-30:]
        content += "<h3>Recent Error Log Output:</h3>"
        content += "<pre>" + "".join(lines) + "</pre>"
        
    out_log = f"campaign_gpu/results/{track}/logs/pe_{idx}.out"
    if os.path.exists(out_log):
        with open(out_log, "r", errors="replace") as f:
            lines = f.readlines()[-30:]
        content += "<h3>Recent Standard Output:</h3>"
        content += "<pre>" + "".join(lines) + "</pre>"
        
    if not content:
        content = "<p>No logs or plots available for this injection yet.</p>"
        
    html = DETAILS_TEMPLATE.format(track=track, idx=idx, status=status, content_html=content)
    
    os.makedirs("campaign_gpu/dashboard", exist_ok=True)
    with open(f"campaign_gpu/dashboard/details_{track}_{idx}.html", "w") as f:
        f.write(html)

def generate_dashboard():
    tracks = [
        ("PhenomD HMC", "phenomd_hmc"),
        ("e-Sigma GPry", "esigma_gpry"),
        ("PhenomD GPry", "phenomd_gpry")
    ]
    
    cards_html = ""
    grids_html = ""
    
    for title, track_id in tracks:
        status_map = get_job_status(track_id)
        
        counts = {
            "converged": 0, "completed": 0, "running": 0, 
            "pending": 0, "failed": 0, "relaunched": 0
        }
        
        boxes_html = ""
        for i in range(100):
            st = status_map[i]
            counts[st] += 1
            boxes_html += f'<a href="details_{track_id}_{i}.html" class="injection-box status-{st}" title="Injection {i}: {st.title()}">{i}</a>'
            
            # Generate the detail page for this injection
            generate_details_page(track_id, i, st)
            
        success_count = counts["converged"] + counts["completed"]
        
        cards_html += f"""
        <div class="card">
            <h2>{title}</h2>
            <div class="stats">
                <div class="stat-box">
                    <div class="stat-value" style="color: var(--success)">{success_count}</div>
                    <div class="stat-label">Successful</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" style="color: var(--running)">{counts["running"]}</div>
                    <div class="stat-label">Running</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" style="color: var(--relaunched)">{counts["relaunched"]}</div>
                    <div class="stat-label">Relaunched</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" style="color: var(--failed)">{counts["failed"]}</div>
                    <div class="stat-label">Failed</div>
                </div>
            </div>
        </div>
        """
        
        grids_html += f"""
        <div class="card" style="margin-bottom: 30px;">
            <h3>{title}</h3>
            <div class="injection-grid">
                {boxes_html}
            </div>
            <div class="legend">
                <div class="legend-item"><div class="legend-color status-converged"></div> Converged/Completed</div>
                <div class="legend-item"><div class="legend-color status-running"></div> Running</div>
                <div class="legend-item"><div class="legend-color status-relaunched"></div> Relaunched (150-loop)</div>
                <div class="legend-item"><div class="legend-color status-failed"></div> Failed/Timeout</div>
                <div class="legend-item"><div class="legend-color status-pending"></div> Pending</div>
            </div>
        </div>
        """
        
    html = HTML_TEMPLATE.format(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z"),
        cards_html=cards_html,
        grids_html=grids_html
    )
    
    os.makedirs("campaign_gpu/dashboard", exist_ok=True)
    with open("campaign_gpu/dashboard/index.html", "w") as f:
        f.write(html)

if __name__ == "__main__":
    print("Starting Dashboard Generator Daemon...")
    while True:
        try:
            generate_dashboard()
            print(f"[{datetime.now()}] Dashboard updated.")
        except Exception as e:
            print(f"Error generating dashboard: {e}")
        time.sleep(300)
