"""Optional MuJoCo XML scene composer, HUD-free studio media renderer, and task pipeline runner."""
import copy, json, subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np


def _fmt_vals(v, prec: int = 5) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float, np.floating, np.integer)):
        return f'{float(v):.{prec}f}'
    flat = [x for item in v for x in (np.asarray(item, float).ravel() if isinstance(item, (list, tuple, np.ndarray)) else (float(item),))]
    return ' '.join(f'{float(x):.{prec}f}' for x in flat)


def xml_materials(asset: ET.Element, specs) -> None:
    for sp in specs:
        attr = {'name': sp[0], 'rgba': sp[1]}
        if len(sp) > 2 and sp[2] is not None:
            attr['specular'] = str(sp[2])
        if len(sp) > 3 and sp[3] is not None:
            attr['shininess'] = str(sp[3])
        if len(sp) > 4 and sp[4]:
            attr.update({k: str(v) for k, v in sp[4].items()})
        ET.SubElement(asset, 'material', attr)


def xml_lights(wb: ET.Element, specs) -> None:
    for sp in specs:
        if isinstance(sp, dict):
            attr = {k: _fmt_vals(v, 3) if not isinstance(v, str) else v for k, v in sp.items()}
        else:
            attr = {'pos': _fmt_vals(sp[0], 3), 'dir': _fmt_vals(sp[1], 3), 'diffuse': _fmt_vals(sp[2], 3)}
            if len(sp) > 3 and sp[3] is not None:
                attr['castshadow'] = 'true' if sp[3] else 'false'
            if len(sp) > 4 and sp[4]:
                attr.update({k: str(v) for k, v in sp[4].items()})
        ET.SubElement(wb, 'light', attr)


def xml_geom(parent: ET.Element, name: str, gtype: str, *, pos=None, fromto=None, size=None, quat=None,
             material: str | None = None, rgba: str | None = None, group: int | str | None = None,
             friction: str | float | None = None, collide: bool = False, contact: bool | None = None, **extra) -> ET.Element:
    if contact is not None:
        collide = bool(contact)
    attr = {'name': name, 'type': gtype, 'contype': '1' if collide else '0', 'conaffinity': '1' if collide else '0'}
    for k, v, p in (('pos', pos, 5), ('fromto', fromto, 5), ('quat', quat, 7), ('size', size, 5)):
        if v is not None:
            attr[k] = _fmt_vals(v, p)
    for k, v in (('material', material), ('rgba', rgba), ('group', group)):
        if v is not None:
            attr[k] = str(v)
    if friction is not None:
        attr['friction'] = friction if isinstance(friction, str) else f'{friction} 0.005 0.0001'
    attr.update({k: str(v) for k, v in extra.items()})
    return ET.SubElement(parent, 'geom', attr)


def xml_camera(wb: ET.Element, name: str, pos, xyaxes, fovy=None) -> ET.Element:
    attr = {'name': name, 'pos': _fmt_vals(pos, 3), 'xyaxes': _fmt_vals(xyaxes, 5)}
    if fovy is not None:
        attr['fovy'] = str(fovy)
    return ET.SubElement(wb, 'camera', attr)


def xml_clone_robot_body(wb: ET.Element, src_body: ET.Element, prefix: str, pos=None, tint_rgba: str | None = None) -> ET.Element:
    cloned = copy.deepcopy(src_body)
    if pos is not None:
        cloned.set('pos', _fmt_vals(pos, 4))

    def _walk(el):
        for attr in ('name', 'joint', 'body1', 'body2'):
            if el.get(attr) is not None:
                el.set(attr, f'{prefix}{el.get(attr)}')
        if tint_rgba and el.tag == 'geom' and el.get('contype', '1') == '0' and (not el.get('rgba') or el.get('rgba', '').startswith(('0.7', '0.8', '0.9'))):
            el.set('rgba', tint_rgba)
        for ch in list(el):
            _walk(ch)

    _walk(cloned)
    wb.append(cloned)
    return cloned


def xml_merge_mjcf(root: ET.Element, asset: ET.Element, wb: ET.Element, other_mjcf: Path, prefix: str,
                   root_body_name: str | None = None, root_pos=None) -> None:
    other_mjcf = Path(other_mjcf).resolve()
    o_root = ET.parse(other_mjcf).getroot()
    o_comp = o_root.find('compiler')
    o_mdir = (other_mjcf.parent / (o_comp.get('meshdir') if o_comp is not None and o_comp.get('meshdir') else '')).resolve()
    o_tdir = (other_mjcf.parent / (o_comp.get('texturedir') if o_comp is not None and o_comp.get('texturedir') else str(o_mdir))).resolve()
    for el in list(o_root.find('asset') or ()):
        if el.get('name'):
            el.set('name', f'{prefix}{el.get("name")}')
        if el.tag == 'texture' and el.get('file'):
            el.set('file', str((o_tdir / el.get('file')).resolve()))
        elif el.tag == 'mesh' and el.get('file'):
            el.set('file', str((o_mdir / el.get('file')).resolve()))
        elif el.tag == 'material':
            if el.get('texture'):
                el.set('texture', f'{prefix}{el.get("texture")}')
            for layer in el.findall('layer'):
                if layer.get('texture'):
                    layer.set('texture', f'{prefix}{layer.get("texture")}')
        asset.append(el)

    def _pref(node):
        if node.get('name'):
            node.set('name', f'{prefix}{node.get("name")}')
        if node.tag == 'geom':
            for k in ('material', 'mesh'):
                if node.get(k):
                    node.set(k, f'{prefix}{node.get(k)}')
            if node.get('contype') != '0' and node.get('group') == '3':
                node.set('contype', '1')
                node.set('conaffinity', '1')
                node.set('rgba', '0.2 0.6 0.2 0.0')
        for ch in list(node):
            _pref(ch)

    for b in list(o_root.find('worldbody') or ()):
        _pref(b)
        if root_pos is not None and b.tag == 'body' and (root_body_name is None or b.get('name') == f'{prefix}{root_body_name}'):
            b.set('pos', _fmt_vals(root_pos, 4))
        wb.append(b)


def init_studio_scene(robot_mjcf: Path, out_xml: Path, *, offwidth: int = 1280, offheight: int = 960,
                      floor_z: float = 0.0, friction: float = 0.85, add_floor: bool = True,
                      strip_body_lights: bool = False, resolve_asset_files: bool = False,
                      sky_rgb=('0.96 0.97 0.99', '0.86 0.89 0.94'),
                      floor_rgb=('0.96 0.97 0.98', '0.91 0.93 0.96', '0.84 0.87 0.91'), floor_mat_extra=None,
                      headlight=None, shadowsize: int | None = None, floor_name: str = 'floor',
                      floor_pos=None, floor_size: str = '18 18 0.05', post_init_fn=None):
    robot_mjcf, out_xml = Path(robot_mjcf).resolve(), Path(out_xml).resolve()
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    root = ET.parse(robot_mjcf).getroot()
    comp = root.find('compiler')
    mdir = (robot_mjcf.parent / (comp.get('meshdir') if comp is not None and comp.get('meshdir') else '')).resolve()
    if comp is not None and comp.get('meshdir'):
        comp.set('meshdir', str(mdir))
        if resolve_asset_files:
            comp.set('autolimits', 'true')
    elif resolve_asset_files:
        ET.SubElement(root, 'compiler', {'angle': 'radian', 'meshdir': str(mdir), 'autolimits': 'true'})
    asset = root.find('asset') if root.find('asset') is not None else ET.SubElement(root, 'asset')
    if resolve_asset_files:
        for el in list(asset.findall('mesh')) + list(asset.findall('texture')):
            if el.get('file'):
                el.set('file', str((mdir / el.get('file')).resolve()))
    ET.SubElement(asset, 'texture', {'name': 'studio_sky', 'type': 'skybox', 'builtin': 'gradient', 'rgb1': sky_rgb[0], 'rgb2': sky_rgb[1], 'width': '256', 'height': '256'})
    ET.SubElement(asset, 'texture', {'name': 'studio_floor_tex', 'type': '2d', 'builtin': 'checker', 'rgb1': floor_rgb[0], 'rgb2': floor_rgb[1], 'width': '512', 'height': '512', 'mark': 'edge', 'markrgb': floor_rgb[2]})
    ET.SubElement(asset, 'material', {'name': 'studio_floor_mat', 'texture': 'studio_floor_tex', 'texrepeat': '22 22', 'texuniform': 'true', 'reflectance': '0.04', **(floor_mat_extra or {})})
    vis = root.find('visual') if root.find('visual') is not None else ET.SubElement(root, 'visual')
    ET.SubElement(vis, 'global', {'offwidth': str(offwidth), 'offheight': str(offheight)})
    ET.SubElement(vis, 'headlight', headlight or {'diffuse': '0.72 0.72 0.72', 'ambient': '0.42 0.42 0.42', 'specular': '0.25 0.25 0.25'})
    if shadowsize is not None:
        ET.SubElement(vis, 'quality', {'shadowsize': str(shadowsize)})
    wb = root.find('worldbody')
    if strip_body_lights:
        for body in wb.findall('.//body'):
            for lt in list(body.findall('light')):
                body.remove(lt)
    if post_init_fn is not None:
        post_init_fn(root, asset, wb)
    if add_floor:
        xml_geom(wb, floor_name, 'plane', pos=floor_pos if floor_pos is not None else (0.0, 0.0, floor_z),
                 size=floor_size, material='studio_floor_mat', collide=True, friction=friction)
    return root, asset, wb


def finalize_studio_scene(root: ET.Element, out_xml: Path, ensure_actuators: bool = True) -> Path:
    out_xml = Path(out_xml).resolve()
    if ensure_actuators:
        act = root.find('actuator') if root.find('actuator') is not None else ET.SubElement(root, 'actuator')
        existing = {m.get('joint') for m in act.findall('motor')}
        for j in root.findall('.//joint'):
            jn = j.get('name')
            if jn and j.get('type', 'hinge') != 'free' and 'floating_base' not in jn and 'free' not in jn and jn not in existing:
                ET.SubElement(act, 'motor', {'name': f'act_{jn}', 'joint': jn})
    ET.ElementTree(root).write(out_xml, encoding='utf-8', xml_declaration=True)
    return out_xml


def save_studio_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 30, crf: int = 18, preset: str = 'medium') -> Path:
    import imageio_ffmpeg
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    proc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
        '-r', str(fps), '-i', '-', '-vf', 'scale=in_color_matrix=bt709:out_color_matrix=bt709', '-c:v', 'libx264',
        '-preset', preset, '-crf', str(crf), '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-colorspace', 'bt709', '-threads', '2', '-movflags', '+faststart', str(out_path),
    ], stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f'ffmpeg failed writing {out_path}')
    return out_path


def save_poster_jpg(frame: np.ndarray, out_path: Path, quality: int = 92) -> Path:
    from PIL import Image
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out_path, format='JPEG', quality=quality, optimize=True)
    return out_path


def save_filmstrip(frames: list[np.ndarray], out_path: Path, labels: list[str] | None = None, cols: int = 4, rows: int = 3) -> Path:
    from PIL import Image, ImageDraw
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for ci, fr in enumerate(frames[:cols * rows]):
        img = fr
        if labels is not None and ci < len(labels) and labels[ci]:
            pil = Image.fromarray(fr)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([(8, 8), (380, 32)], fill=(14, 18, 28))
            draw.text((14, 13), labels[ci], fill=(244, 246, 250))
            img = np.asarray(pil)
        rr, cc = divmod(ci, cols)
        grid[rr * h:(rr + 1) * h, cc * w:(cc + 1) * w] = img
    Image.fromarray(grid).save(out_path)
    return out_path


def render_studio_media(r, traj: dict, scene_xml: Path, out_dir: Path, prefix: str, cam_map: dict[str, str], *,
                        poster_idx: int | dict[str, int], strip_idxs: list[int], fps: int = 30, size=(960, 720),
                        hold_start_s: float = 0.0, hold_end_s: float = 0.6, q_to_mj_fn=None, post_scene_fn=None, strip_labels=None) -> dict:
    import mujoco
    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mj_m = mujoco.MjModel.from_xml_path(str(scene_xml))
    mj_d = mujoco.MjData(mj_m)
    renderer = mujoco.Renderer(mj_m, height=size[1], width=size[0])
    t = traj['t']
    idxs = [int(np.argmin(np.abs(t - tf))) for tf in np.arange(0.0, float(t[-1]) + 1e-6, 1.0 / fps)]
    if hold_start_s > 0:
        idxs = [idxs[0]] * int(round(hold_start_s * fps)) + idxs
    if hold_end_s > 0:
        idxs = idxs + [idxs[-1]] * int(round(hold_end_s * fps))

    def _render(idx: int, cam_name: str) -> np.ndarray:
        mj_d.qpos[:] = q_to_mj_fn(idx) if q_to_mj_fn is not None else r.q_to_mj(traj['Q'][idx])
        mujoco.mj_forward(mj_m, mj_d)
        renderer.update_scene(mj_d, camera=cam_name)
        if post_scene_fn is not None:
            post_scene_fn(renderer.scene, idx)
        return renderer.render().copy()

    media = {}
    for short, cam_name in cam_map.items():
        mp4 = save_studio_mp4([_render(idx, cam_name) for idx in idxs], out_dir / f'{prefix}_{short}.mp4', fps=fps)
        jpg = save_poster_jpg(_render(poster_idx[short] if isinstance(poster_idx, dict) else int(poster_idx), cam_name), out_dir / f'{prefix}_{short}.jpg')
        strip = save_filmstrip([np.asarray(Image.fromarray(_render(si, cam_name)).resize((480, 360), Image.Resampling.LANCZOS)) for si in strip_idxs],
                               out_dir / f'filmstrip_{short}.png', labels=strip_labels, cols=4, rows=3)
        media[short] = dict(mp4=str(mp4), poster=str(jpg), filmstrip=str(strip))
    renderer.close()
    return media


def run_pipeline(*, tag: str, out_dir: Path, solve_fn, scene_xml_fn, audit_fn, render_fn, packet_fn=None,
                 save_keys: list[str] | None = None, load_post_fn=None, render_only: bool = False,
                 verbose: bool = True, traj_name: str = 'trajectory_250hz.npz', receipt_builder=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / traj_name
    if render_only and traj_path.is_file():
        z = np.load(traj_path, allow_pickle=True)
        traj = {k: z[k] for k in z.files}
        if load_post_fn is not None:
            load_post_fn(traj)
        rec_p = out_dir / 'receipt.json'
        meta = json.loads(rec_p.read_text()).get('solver', {}) if rec_p.is_file() else dict(status='loaded_from_disk')
    else:
        traj, meta = solve_fn()
        np.savez_compressed(traj_path, **({k: traj[k] for k in save_keys} if save_keys is not None else traj))
    scene_xml = scene_xml_fn(traj)
    summary, series = audit_fn(traj, scene_xml)
    if verbose:
        print(f'[{tag}] 250 Hz audit: {json.dumps(summary, indent=2)}', flush=True)
    if packet_fn is not None:
        np.savez_compressed(out_dir / 'packet.npz', **packet_fn(traj, series))
    media = render_fn(traj, scene_xml, out_dir)
    receipt = receipt_builder(meta, summary, media, scene_xml, traj_path) if receipt_builder else dict(solver=meta, audit_250hz=summary, media=media)
    (out_dir / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt
