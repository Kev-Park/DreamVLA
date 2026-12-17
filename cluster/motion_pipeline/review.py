"""Build a local review page from pulled pipeline receipts; never infer acceptance."""
import argparse
import html
import json
from pathlib import Path


def build(folder):
    rows = []; summary=[]
    for path in sorted(folder.glob('*/report.json')):
        report = json.loads(path.read_text())
        if report.get('purpose') == 'physical contact seed, not full trajectory':
            terminal_path=path.parent/'terminal.json'
            terminal=json.loads(terminal_path.read_text()) if terminal_path.is_file() else {}
            status=terminal.get('status',report.get('solver',{}).get('status',report['status']))
            penetration=report.get('maximum_native_penetration_m')
            penetration_text=f'{penetration*1000:.2f} mm' if penetration is not None else 'not measured; no terminal solution'
            residuals=report.get('constraint_residuals',[])[:6]
            detail=''.join('<tr><td>{}</td><td>{:.6g}</td></tr>'.format(html.escape(r['name']),r['maximum_violation']) for r in residuals)
            rows.append('<section><h2>{}</h2><p>Contact-seed diagnostic only; no trajectory generated or promoted.</p>'
                '<p>Solver: {}. Native maximum penetration: {}.</p>'
                '<a href="{}">Full contact/force report</a>'
                '<table><tr><th>Constraint</th><th>Violation (constraint-specific units)</th></tr>{}</table></section>'.format(
                    html.escape(path.parent.name),html.escape(status),
                    html.escape(penetration_text),
                    html.escape(path.relative_to(folder).as_posix()),detail))
            continue
        before, after = report.get('baseline_metrics', {}), report.get('metrics', {})
        if after and before and 'maximum_anchor_error_m' in after:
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
        segment_detail=''
        if report.get('purpose')=='Time-coupled motion segment candidate':
            segment_detail=('<p>Only source frames {} were optimized; the rest is the unaccepted parent. '
                'Segment boundaries and full-clip coverage still require correction.</p>'
                '<pre style="white-space:pre-wrap">{}</pre>').format(
                    html.escape(str(report.get('source_frames'))),
                    html.escape(json.dumps({k:report.get(k,'pending') for k in
                        ('solver','source_alignment','dynamics','boundary_discontinuities')},indent=2)))
        diagnostic=folder/(path.parent.name+'_diagnostics')/'diagnostics.json'
        diagnostic_link = f'<p><a href="{html.escape(diagnostic.relative_to(folder).as_posix())}">Per-body contact and continuity diagnostics</a></p>' if diagnostic.is_file() else ''
        rows.append(f'<section><h2>{html.escape(path.parent.name)}</h2>'
                    f'<p>Status: {html.escape(report.get("status", "unknown"))}. '
                    f'Accepted: {report.get("accepted", False)}. Executable: {report.get("executable", False)}.</p>'
                    f'<p>{html.escape(report.get("next_action", report.get("error", "Work in progress")))}</p>'
                    f'<a href="{relative}">Full evidence receipt</a>' + diagnostic_link +segment_detail+
                    '<table><tr><th>Metric</th><th>Parent</th><th>Candidate</th></tr>'
                    + ''.join(metrics) + '</table>' + ''.join(videos) + '</section>')
    notes=folder/'loop_analysis.txt'
    analysis='<pre style="white-space:pre-wrap">'+html.escape(notes.read_text(encoding='utf-8'))+'</pre>' if notes.exists() else ''
    overview='<table><tr><th>Attempt</th><th>Source penetration (mm)</th><th>Candidate penetration (mm)</th><th>Anchor error (mm)</th><th>Peak joint acceleration (rad/s²)</th></tr>'+''.join(summary)+'</table>'
    contact_image=folder/'contact_geometry_review/contact_states.jpg'
    if contact_image.is_file():
        overview+=('<section><h2>Native hand/object geometry inspection</h2>'
            '<p>Rejected numerical poses: trial07 (top), trial12 (bottom). '
            'These orbit views show native geometry for contact diagnosis; '
            'they are not source-video fidelity comparisons or accepted motion.</p>'
            '<a href="contact_geometry_review/contact_states.jpg"><img style="width:100%" '
            'src="contact_geometry_review/contact_states.jpg"></a></section>')
    adaptive_image=folder/'contact_adaptive_review/contact_states.jpg'
    if adaptive_image.is_file():
        overview+=('<section><h2>Adaptive solver contact inspection</h2>'
            '<p>Top: starting numerical state. Bottom: adaptive-barrier result. '
            'Both fail full geometry; these are diagnostic poses, not accepted trajectories.</p>'
            '<a href="contact_adaptive_review/contact_states.jpg"><img style="width:100%" '
            'src="contact_adaptive_review/contact_states.jpg"></a></section>')
    feasible_image=folder/'contact_feasible_seed_review/contact_states.jpg'
    if feasible_image.is_file():
        overview+=('<section><h2>Static seed: full-geometry checks passed</h2>'
            '<p>Top: rejected adaptive trial09. Bottom: trial10 static seed. '
            'The latter passes native penetration and full-support checks, but '
            'does not establish a valid trajectory or source-video fidelity.</p>'
            '<a href="contact_feasible_seed_review/contact_states.jpg"><img style="width:100%" '
            'src="contact_feasible_seed_review/contact_states.jpg"></a></section>')
    compiler_path=folder/'motion_spec_audit_01/audit.json'
    if compiler_path.is_file():
        audit=json.loads(compiler_path.read_text())
        overview+=('<section><h2>Time-coupled compiler audit</h2>'
            '<p>Passed: {}. Checked {} constraint values on a repeated static pose. '
            'No moving trajectory or controller execution is implied.</p>'
            '<a href="motion_spec_audit_01/audit.json">Compiler audit</a></section>').format(
                audit['passed'],audit['checked_constraint_values'])
    target_path=folder/'grasp_target_surface_audit.json'
    if target_path.is_file():
        target=json.loads(target_path.read_text())
        overview+=('<section><h2>Finger contact target audit</h2><p>Maximum target '
            'surface residual: {:.6g} mm. This checks target geometry, not grasp feasibility.</p>'
            '<a href="grasp_target_surface_audit.json">Per-finger evidence</a></section>').format(
                target['maximum_finger_target_surface_residual_m']*1000)
    separation_path=folder/'separation_diagnostic_corrected.json'
    if separation_path.is_file():
        check=json.loads(separation_path.read_text())
        overview+=('<section><h2>Collision representation audit</h2>'
            '<p>{} nearby pairs checked within {} native candidate pairs. {} axes reoriented. '
            'Maximum symbolic/native distance difference: {:.3g} m.</p>'
            '<p>This validates initialization geometry, not trajectory feasibility.</p>'
            '<a href="separation_diagnostic_corrected.json">Per-pair evidence</a></section>').format(
                check['active_pairs'],check['total_native_pairs'],check['reoriented_axis_count'],
                check['maximum_initial_support_vs_native_gap_difference_m'])
    contact_path=folder/'contact_evidence.json'
    if contact_path.is_file():
        contact=json.loads(contact_path.read_text())
        overview += ('<section><h2>Native contact evidence (input trajectory)</h2>'
            '<p>Across {} frames: {} with verified near finger contacts; {} passing the static '
            'grasp gravity-support diagnostic; {} with simultaneous native contacts for both feet.</p>'
            '<p>These diagnostics do not prove task infeasibility or certify dynamics. '
            'No new trajectory was generated by this audit.</p>'
            '<a href="contact_evidence.json">Full per-frame contact evidence</a></section>').format(
                contact['frames'],contact['frames_with_verified_near_grasp'],
                contact['frames_with_static_gravity_support'],contact['frames_with_both_feet_touching'])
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
