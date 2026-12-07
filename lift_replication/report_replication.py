"""Add the sealed feasibility or final evaluation outcome to the working manuscript."""
import json
from pathlib import Path
import subprocess
import time
import argparse
from seal_calibration import seal

ROOT = Path(__file__).resolve().parents[2]
LIFT = ROOT/'H6_V2_Robotics_Lift'
CAL = LIFT/'replication_calibration'
REPORT = LIFT/'replication_evaluation'/'final_analysis.json'
PAPER = ROOT/'H6_Action_Equivalence'/'paper'
TITLE = r'\subsection{Fresh-collector Lift replication}'

def interval_text(interval):
    if interval is None:
        return 'undefined'
    return f'[{interval[0]:.3f}, {interval[1]:.3f}]'

def update():
    seal(CAL)
    decision=json.loads((CAL/'calibration_archive/decision.json').read_text())
    selected=decision['selected']
    if decision['status']=='qualified':
        if not REPORT.exists():
            return False
        r=json.loads(REPORT.read_text())
        assert r['seeds']==[s['seed'] for s in selected] and len(r['full_uniform_by_pool'])==60
        interval=r['interval']
        lines=[r'Three early-stage collectors from one offline behavior-cloning pipeline qualified. We evaluated 20 fresh pools per collector, comprising 7,680 whole episodes. The primary uniform-minus-full difference was '
               + f"{r['difference']:.3f} mixed pairs per eight queries (95"+r'\% interval '+interval_text(interval)+').']
        if interval is None or interval[0]<=0<=interval[1]:
            lines.append('The direction of the average difference was unresolved.')
        elif interval[0]>0:
            lines.append('The mean deficit favored uniform, with '+str(sum(b['difference']>0 for b in r['by_collector']))+' of three checkpoint estimates positive.')
        else:
            lines.append('Full scoring purchased more mixed comparisons on average.')
        lines.extend([r'\begin{table}[ht]\centering\small',
                      r'\caption{Fresh Lift evaluation. Differences are uniform minus full. Ratios are full divided by uniform. Intervals are the prespecified per-collector 95\% intervals.}',
                      r'\begin{tabular}{lrr}\toprule Seed / update & Difference [interval] & Ratio [interval] \\\midrule'])
        def ratio_text(value):
            return 'undefined' if value is None else f'{value:.3f}'
        for selection,b in zip(selected,r['by_collector']):
            lines.append(f"{selection['seed']}/{selection['checkpoint']} & {b['difference']:.3f} {interval_text(b['interval'])} & "
                         +ratio_text(b['ratio']['estimate'])+' '+interval_text(b['ratio']['interval'])+r' \\')
        lines.extend([r'\bottomrule\end{tabular}\end{table}',
                      'The equal-weight mean ratio was '+ratio_text(r['ratio']['estimate'])+' (paired bootstrap interval '+interval_text(r['ratio']['interval'])+').'])
        gains=r['first_last_minus_full_by_pool']
        lines.append(f'The prespecified phase diagnostic changed the count by {sum(v[0] for v in gains)/60:+.3f} for first-window scoring and {sum(v[1] for v in gains)/60:+.3f} for last-window scoring, relative to full scoring.')
        status='Completed replication'
    else:
        lines=[f'{len(selected)} of six attempted training seeds qualified under the prespecified calibration rule. Feasibility was not met. The acquisition hypothesis remains untested on fresh collectors.']
        status='Completed feasibility check'
    source=PAPER/'main.tex'
    s=source.read_text(encoding='utf-8')
    if TITLE not in s:
        anchor=r'\section{Discussion and limitations}'
        assert s.count(anchor)==1
        s=s.replace(anchor,TITLE+'\n'+'\n'.join(lines)+'\n\n'+anchor)
        s=s.replace('Fresh Lift replication & Prospectively specified protocol','Fresh Lift replication & '+status)
        s=s.replace(r'\paragraph{Prospectively specified Lift replication protocol.}',r'\paragraph{'+status+' and prespecified protocol.}')
        temp=source.with_suffix('.tex.tmp')
        temp.write_text(s,encoding='utf-8')
        temp.replace(source)
    subprocess.run(['tectonic',str(source),'--keep-logs'],check=True)
    return True

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    args=p.parse_args()
    while True:
        if (CAL/'calibration_archive/SHA256.json').exists():
            decision=json.loads((CAL/'calibration_archive/decision.json').read_text())
            if decision['status']!='qualified' or REPORT.exists():
                # A newly created report may still be undergoing its one final write.
                try:
                    if update():
                        break
                except json.JSONDecodeError:
                    if not args.wait:
                        raise
        if not args.wait:
            raise SystemExit('Final outcome pending')
        time.sleep(60)
