"""Rebuild a standalone notebook by embedding sibling scripts. Not needed in Colab."""
from pathlib import Path
import nbformat as nb

here=Path(__file__).resolve().parent
book=nb.v4.new_notebook()
book.metadata.update(kernelspec=dict(name='python3',display_name='Python 3',language='python'),
                     language_info=dict(name='python'),colab=dict(name='H6_DoorKey_Whole_Episodes.ipynb'))
md=nb.v4.new_markdown_cell;code=nb.v4.new_code_cell
book.cells=[md("""# H6 · Do equivalent commands change which episodes receive feedback?
**Upload this one notebook to Colab, choose a CPU runtime, then Runtime → Run all.** Nothing to upload alongside it. Approve the standard Drive mount to preserve progress. A full run performs real environment interaction and may span sessions; reopen in the same environment and Run all again. No AWS, API key, human annotation, GPU, short clips or secondary experiment.

**Fixed pilot:** MiniGrid DoorKey 6×6, independent collector seeds 103/211/307, 100,000 native-reward PPO collector steps per seed. Replay contains 1,024 new complete episodes per seed from the 50% checkpoint. Each eligible episode is one candidate, from reset until goal or native 360-step timeout. The teacher compares full native returns (faster success wins; two failures tie); ties consume budget. Native reward is hidden from downstream reward fitting and controller choice.

**What changes:** A uses late effect probabilities and early command proportions. B uses the actual late policy. C ranks by total probability of the logged effect. D selects uniformly. A/B/C use the average log probability per episode step; each arm draws 256 distinct episodes, randomly pairs them and receives 128 labels per seed. Each seed uses one shared pool across arms. The primary result is native return in B minus A on unseen initial configurations.

**Interpretation:** The first milestone is whether real drift changes selected episode IDs. Harm additionally requires a loss of useful supervision and lower policy return. Three seeds are for development, not a definitive statistical claim. If a pool has only tied returns we save its allocation results and skip its downstream model. No favorable run is substituted.
"""),md("## 1 · Install dependencies and choose persistent storage"),
code("""import os, sys, subprocess, tempfile, time
from pathlib import Path
from importlib import metadata
from packaging.requirements import Requirement
REQUIREMENTS = REQUIREMENTS_TEXT
# Free Colab already provides PyTorch/SciPy/NumPy; install only missing/incompatible packages.
missing = []
for line in REQUIREMENTS.splitlines():
    req = Requirement(line)
    try: ok = req.specifier.contains(metadata.version(req.name), prereleases=True)
    except metadata.PackageNotFoundError: ok = False
    if not ok: missing.append(line)
if missing: subprocess.check_call([sys.executable, '-m','pip','install','--quiet',*missing])
try:
    from google.colab import drive
except ImportError:
    ROOT = Path.cwd() / 'h6_whole_episode_outputs'
else:
    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/H6_DoorKey_primary_v1')
ROOT.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix='h6_primary_'))
print('Results and restart checkpoints:', ROOT)
""".replace("REQUIREMENTS_TEXT",repr((here/'requirements.txt').read_text()))),
md("## 2 · Materialize the embedded experiment scripts\nBoth sources are included here for reproducibility. Run this cell as supplied.")]
for f in ('h6_env.py','h6_run.py'):
    src=(here/f).read_text(encoding='utf8')
    assert "'''" not in src
    book.cells.append(code(f"# {f}\n(WORK / {f!r}).write_bytes((r'''"+src+"''').encode('utf-8'))"))
book.cells.extend([md("""## 3 · Run the primary experiment
There are four PPO checkpoint files per seed, replay shards of 16 episodes, and separate caches for scores and controller evaluation. A partial shard is recomputed. The same runtime/library versions and source are required for resume. Planning rollouts rank the fixed controllers using predicted reward only. Separate rollouts on 100 fresh configurations per seed evaluate native return; a cloned-state decision panel checks the learned reward separately. No controller training sees native reward except the collector.
"""),code("""env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SDL_VIDEODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1')
started = time.monotonic()
with subprocess.Popen([sys.executable,'-u',str(WORK/'h6_run.py'),'--out',str(ROOT)],
                      cwd=WORK,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
    for line in proc.stdout: print(line.rstrip(), flush=True)
    if proc.wait(): raise RuntimeError('Experiment stopped; inspect the preceding error. Completed shards are retained.')
print('Elapsed this session (minutes):',round((time.monotonic()-started)/60,1))
"""),md("""## 4 · Read the results
Use the per-seed A/B differences. Positive means B improved; negative means B performed worse. If a seed is all ties its missing performance is not zero. Look at coverage, shared-randomness episode replacement and held-out decision accuracy before interpreting return. A uniform arm unable to beat an uninformed controller means the pilot has little diagnostic power.
"""),code("""import json, csv
from IPython.display import display
import pandas as pd
summary = json.loads((ROOT/'summary.json').read_text())
display(pd.read_csv(ROOT/'summary.csv'))
display(pd.DataFrame([{k:v for k,v in json.loads(p.read_text()).items() if k!='arms'} for p in sorted(ROOT.glob('seed_*/result.json'))]))
print(json.dumps(summary,indent=2))
print('Persistent results folder:', ROOT)
"""),md("""**Files:** manifest.json records configuration, source hashes, software versions and layout splits; each seed folder holds collector checkpoints, full replay shards (episode lengths index packed state/action sequences), acquisition scores, query IDs and labels, learned weights if fitted, diagnostic outputs and result.json. summary.csv and summary.json are the overview. Full implementation is in the embedded sources; keep the manifest with any shared results.

**Method references:** [DoorKey](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/) · [PoLiCER](https://proceedings.iclr.cc/paper_files/paper/2026/file/efe406d6d2674d176cdcd958ce605d17-Paper-Conference.pdf). The experiment adapts likelihood ranking to complete episodes; it is not a reproduction of the published segment sampler.""")])
nb.validate(book)
nb.write(book,here.parent/'H6_DoorKey_Whole_Episodes.ipynb')
