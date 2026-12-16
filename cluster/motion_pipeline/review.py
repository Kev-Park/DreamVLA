"""Build a local review page from pulled pipeline receipts; never infer acceptance."""
import argparse
import html
import json
from pathlib import Path


def build(folder):
    rows = []; summary=[]
    for path in sorted(folder.glob('*/report.json')):
        report = json.loads(path.read_text())
        before, after = report.get('baseline_metrics', {}), report.get('metrics', {})
        if after:
            summary.append('<tr><td>{}</td><td>{:.2f}</td><td>{:.2f}</td><td>{:.2f}</td><td>{:.2f}</td></tr>'.format(
                html.escape(path.parent.name),1000*before['maximum_penetration_m'],
                1000*after['maximum_penetration_m'],1000*after['maximum_anchor_error_m'],
                after['maximum_editable_joint_acceleration_rad_s2']))
        metrics = []
        for key in sorted(set(before) | set(after)):
            if isinstance(before.get(key, after.get(key)), (dict, list)):
                continue
            metrics.append('<tr><td>{}</td><td>{}</td><td>{}</td></tr>'.format(
                html.escape(key), html.escape(str(before.get(key, 'pending'))),
                html.escape(str(after.get(key, 'pending')))))
        videos = []
        for name in ('parent_comparison.mp4', 'candidate_comparison.mp4'):
            video = path.parent/name
            if video.is_file():
                videos.append(f'<p>{name}</p><video controls preload="metadata" src="{html.escape(video.relative_to(folder).as_posix())}"></video>')
            else:
                videos.append(f'<p>{name}: pending — visual review incomplete.</p>')
        relative = html.escape(path.relative_to(folder).as_posix())
        diagnostic=folder/(path.parent.name+'_diagnostics')/'diagnostics.json'
        diagnostic_link = f'<p><a href="{html.escape(diagnostic.relative_to(folder).as_posix())}">Per-body contact and continuity diagnostics</a></p>' if diagnostic.is_file() else ''
        rows.append(f'<section><h2>{html.escape(path.parent.name)}</h2>'
                    f'<p>Status: {html.escape(report.get("status", "unknown"))}. '
                    f'Accepted: {report.get("accepted", False)}. Executable: {report.get("executable", False)}.</p>'
                    f'<p>{html.escape(report.get("next_action", report.get("error", "Work in progress")))}</p>'
                    f'<a href="{relative}">Full evidence receipt</a>' + diagnostic_link +
                    '<table><tr><th>Metric</th><th>Parent</th><th>Candidate</th></tr>'
                    + ''.join(metrics) + '</table>' + ''.join(videos) + '</section>')
    notes=folder/'loop_analysis.txt'
    analysis='<pre style="white-space:pre-wrap">'+html.escape(notes.read_text(encoding='utf-8'))+'</pre>' if notes.exists() else ''
    overview='<table><tr><th>Attempt</th><th>Source penetration (mm)</th><th>Candidate penetration (mm)</th><th>Anchor error (mm)</th><th>Peak joint acceleration (rad/s²)</th></tr>'+''.join(summary)+'</table>'
    page = ('<!doctype html><meta charset="utf-8"><title>AnyTO motion review</title>'
            '<style>body{font:16px system-ui;max-width:1300px;margin:30px auto;background:#fafafa;color:#222}'
            'section{padding:20px;margin:20px 0;background:white;border:1px solid #ccc}'
            'table{border-collapse:collapse;margin:16px 0}td,th{padding:8px;border:1px solid #ddd;text-align:left}'
            'video{width:100%}</style><h1>AnyTO motion integration</h1>'
            '<p>Immutable source scenes. Geometric refinement is not a dynamics solution. '
            'Missing comparisons, support, grasp or dynamics checks prevent promotion. '
            'This is a saved snapshot, not a live dashboard.</p>' + analysis + overview + ''.join(rows))
    (folder/'review.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    build(parser.parse_args().folder.resolve())
