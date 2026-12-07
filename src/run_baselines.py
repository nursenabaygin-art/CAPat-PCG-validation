"""Run the baseline fits listed in baseline_list.json in parallel (run from src/).
usage: python run_baselines.py <workers>"""
import sys, os, json, time, subprocess
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 4
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
queue = [b for b in json.load(open('baseline_list.json')) if not os.path.exists(b[2])]; running = {}; done = 0; failed = []
log = open('baseline_log.txt', 'a'); t0 = time.time()
while queue or running:
    for k, p in list(running.items()):
        if p.poll() is not None:
            del running[k]; done += 1
            if p.returncode: failed.append(k)
            log.write('%.0f done=%d run=%d queue=%d failed=%d\n' % (time.time() - t0, done, len(running), len(queue), len(failed))); log.flush()
    while len(running) < NW and queue:
        s, kind, out = queue.pop(0)
        running[out] = subprocess.Popen([sys.executable, 'baseline_job.py', 'jobs/%s.json' % s, kind, out], env=env,
                                        stdout=subprocess.DEVNULL, stderr=open(out + '.err', 'w'))
    time.sleep(2)
log.write('ALL DONE failed=%s\n' % failed); log.close(); print('failed:', failed)
