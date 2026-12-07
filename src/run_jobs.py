"""Run CAPat jobs in parallel, one core each (run from src/).
usage: python run_jobs.py <workers> <job list file>
Graph-feature jobs (G_*) run gfeat_job.py; all others run capat_pipe.py. A job waits until its feature file exists."""
import sys, os, json, time, subprocess
NW = int(sys.argv[1]); names = [l.strip() for l in open(sys.argv[2]) if l.strip()]
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
py = sys.executable; running = {}; queue = list(names); done = 0; failed = []; t0 = time.time()
log = open('run_log.txt', 'a')
def ready(n):
    j = json.load(open('jobs/%s.json' % n)); return 'features' not in j or os.path.exists(j['features'])
while queue or running:
    for n, p in list(running.items()):
        if p.poll() is not None:
            del running[n]; done += 1
            if p.returncode != 0: failed.append(n)
            log.write('%.0f done=%d run=%d queue=%d failed=%d last=%s rc=%s\n' % (time.time() - t0, done, len(running), len(queue), len(failed), n, p.returncode)); log.flush()
    while len(running) < NW and queue:
        pick = next((n for n in queue if ready(n)), None)
        if pick is None: break
        queue.remove(pick); j = json.load(open('jobs/%s.json' % pick))
        if os.path.exists(j['out']): done += 1; continue
        script = 'gfeat_job.py' if pick.startswith('G_') else 'capat_pipe.py'
        running[pick] = subprocess.Popen([py, script, 'jobs/%s.json' % pick], env=env, stdout=subprocess.DEVNULL, stderr=open('logs_%s.err' % pick, 'w'))
    time.sleep(2)
log.write('ALL DONE failed=%s\n' % failed); log.close()
