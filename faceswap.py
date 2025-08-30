
#!/usr/bin/env python3
"""
FaceSwap Pro (seamless, color‑matched)
-------------------------------------
A practical, production‑grade face swapper that:
- Detects faces with InsightFace
- Swaps identity using InSwapper_128
- Adapts color/lighting to the scene (Reinhard color transfer in LAB)
- Removes montage seams with Poisson (seamlessClone) blending using a FaceMesh mask

CLI usage:
    python faceswap.py --source src.jpg --target scene.jpg --output out.jpg
Optional:
    --face-index 0 (which face in target; default=largest)
    --blend mixed (normal|mixed)
    --no-color-match (disable color/illumination matching)
    --strength 0.85 (0..1 mask softening; default 0.85)
    --ui  (launch a simple web UI; requires `pip install gradio`)

Note: The first run will download the model `inswapper_128.onnx` automatically.
"""

import argparse
import os
import sys
import math
from typing import Tuple, List, Optional

import cv2
import numpy as np

# InsightFace (detection + swapper)
import onnxruntime as ort
import insightface
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model

# MediaPipe (for detailed face mask)
try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    MP_AVAILABLE = False


def _to_bgr(img):
    if img is None:
        raise ValueError("Could not read image. Check path.")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def load_models(det_size=(640, 640)):
    providers = ort.get_available_providers()
    app = FaceAnalysis(name='buffalo_l', providers=providers)
    # ctx_id is used for GPU in InsightFace; with onnxruntime providers we can leave at 0.
    app.prepare(ctx_id=0, det_size=det_size)

    # InSwapper model (will auto‑download on first run)
    swapper = get_model('inswapper_128.onnx', download=True, providers=providers)
    return app, swapper


def pick_face(faces, strategy="largest"):
    if not faces:
        return None, -1
    if strategy == "largest":
        areas = [ (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]) for f in faces ]
        idx = int(np.argmax(areas))
        return faces[idx], idx
    return faces[0], 0


def face_index_or_largest(faces, index: Optional[int] = None):
    if not faces:
        return None, -1
    if index is None:
        return pick_face(faces, "largest")
    index = max(0, min(index, len(faces)-1))
    return faces[index], index


def reinhard_color_transfer_lab(src, ref, mask=None):
    """
    Match src colors to ref using Reinhard method in LAB space.
    Operates only where mask==1 (uint8). Returns adjusted src (uint8).
    """
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)

    if mask is None:
        mask = np.ones(src.shape[:2], dtype=np.uint8)*255
    mask_bool = mask > 0

    out = src_lab.copy()
    for ch in range(3):
        s = src_lab[..., ch][mask_bool]
        r = ref_lab[..., ch][mask_bool]
        if s.size < 10:
            continue
        s_mean, s_std = float(s.mean()), float(s.std() + 1e-6)
        r_mean, r_std = float(r.mean()), float(r.std() + 1e-6)

        ch_arr = src_lab[..., ch]
        ch_arr = (ch_arr - s_mean) * (r_std / s_std) + r_mean
        out[..., ch] = np.clip(ch_arr, 0, 255)

    out_bgr = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out_bgr


def build_face_mask_with_mediapipe(img_bgr, enlarge=1.15, feather=25):
    """
    Returns a soft face mask (uint8, 0..255) based on MediaPipe FaceMesh oval.
    If MediaPipe is not available, falls back to a circular mask from the detected bbox.
    """
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if not MP_AVAILABLE:
        return mask

    mp_face_mesh = mp.solutions.face_mesh
    mp_connections = mp.solutions.face_mesh_connections
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5, refine_landmarks=True) as fm:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        res = fm.process(img_rgb)
        if not res.multi_face_landmarks:
            return mask

        # Take first face for mask creation (target geometry is same across result/target)
        face = res.multi_face_landmarks[0]
        pts = []
        for idx_pair in mp_connections.FACEMESH_FACE_OVAL:
            i, j = idx_pair
            x = face.landmark[i].x * w
            y = face.landmark[i].y * h
            pts.append([x, y])
            x = face.landmark[j].x * w
            y = face.landmark[j].y * h
            pts.append([x, y])

        pts = np.array(pts, dtype=np.float32)
        if pts.size == 0:
            return mask

        hull = cv2.convexHull(pts.astype(np.int32))
        # enlarge slightly to include hairline/cheeks
        rect = cv2.boundingRect(hull)
        cx, cy = rect[0] + rect[2]/2, rect[1] + rect[3]/2
        hull_shifted = hull.astype(np.float32)
        hull_shifted[:, 0, 0] = (hull_shifted[:, 0, 0] - cx)*enlarge + cx
        hull_shifted[:, 0, 1] = (hull_shifted[:, 0, 1] - cy)*enlarge + cy
        hull_shifted = hull_shifted.astype(np.int32)

        cv2.fillConvexPoly(mask, hull_shifted, 255)

        # Feather edges
        if feather > 0:
            k = int(max(3, feather//2*2+1))
            mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask


def seamless_blend(result_img, target_img, mask, blend_mode="mixed"):
    # center of the mask for Poisson blending
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return result_img

    center = (int(xs.mean()), int(ys.mean()))
    flags = cv2.MIXED_CLONE if blend_mode == "mixed" else cv2.NORMAL_CLONE
    blended = cv2.seamlessClone(result_img, target_img, mask, center, flags)
    return blended


def swap_faces(
    source_path: str,
    target_path: str,
    output_path: str,
    face_index: Optional[int] = None,
    do_color_match: bool = True,
    strength: float = 0.85,
    blend_mode: str = "mixed",
):
    app, swapper = load_models()

    src = _to_bgr(cv2.imread(source_path, cv2.IMREAD_COLOR))
    tgt = _to_bgr(cv2.imread(target_path, cv2.IMREAD_COLOR))

    # Detect faces
    src_faces = app.get(src)
    if not src_faces:
        raise RuntimeError("No face detected in --source image.")
    src_face, _ = face_index_or_largest(src_faces, 0)

    tgt_faces = app.get(tgt)
    if not tgt_faces:
        raise RuntimeError("No face detected in --target image.")
    tgt_face, idx = face_index_or_largest(tgt_faces, face_index)

    # Swap (paste_back=True returns full composited image aligned to target face)
    swapped_full = swapper.get(tgt, tgt_face, src_face, paste_back=True)

    # Build a high-precision mask on the (already swapped) geometry
    mask = build_face_mask_with_mediapipe(swapped_full, enlarge=1.15, feather=int(max(5, min(65, int(40 * strength)))))
    if mask.max() == 0:
        # Fallback: rough ellipse based on target bbox
        x1, y1, x2, y2 = map(int, tgt_face.bbox)
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        rx, ry = int((x2 - x1) * 0.55), int((y2 - y1) * 0.65)
        mask = np.zeros(tgt.shape[:2], dtype=np.uint8)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (41, 41), 0)

    result = swapped_full.copy()

    # Optional color/illumination match inside mask, to adapt to scene lighting
    if do_color_match:
        # blend‑aware LAB match: only adjust swapped area
        result_matched = result.copy()
        tgt_lab_adj = reinhard_color_transfer_lab(result, tgt, mask=mask)
        # Keep matched region only, preserve background
        inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(result, result, mask=inv)
        fg = cv2.bitwise_and(tgt_lab_adj, tgt_lab_adj, mask=mask)
        result = cv2.add(bg, fg)

    # Final Poisson blending to eliminate seams completely
    result = seamless_blend(result, tgt, mask, blend_mode=blend_mode)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, result)
    return output_path, idx, len(tgt_faces)


def main():
    parser = argparse.ArgumentParser(description="Seamless, color‑aware face swapper")
    parser.add_argument("--source", required=False, help="Path to source (face donor) image")
    parser.add_argument("--target", required=False, help="Path to target (scene) image")
    parser.add_argument("--output", required=False, default="output.jpg", help="Where to save the result")
    parser.add_argument("--face-index", type=int, default=None, help="Which target face to swap (0‑based). Default=largest")
    parser.add_argument("--blend", choices=["normal", "mixed"], default="mixed", help="Poisson blending mode")
    parser.add_argument("--no-color-match", action="store_true", help="Disable color/illumination matching")
    parser.add_argument("--strength", type=float, default=0.85, help="Mask softness 0..1 (higher = softer edges)")
    parser.add_argument("--ui", action="store_true", help="Launch a minimal web UI (requires gradio)")

    args = parser.parse_args()

    if args.ui:
        try:
            import gradio as gr
        except Exception as e:
            print("`--ui` requires `pip install gradio`.", file=sys.stderr)
            sys.exit(1)

        def run_ui(src_img, tgt_img, face_index, do_color_match, strength, blend):
            # Convert PIL -> BGR
            src = cv2.cvtColor(np.array(src_img), cv2.COLOR_RGB2BGR)
            tgt = cv2.cvtColor(np.array(tgt_img), cv2.COLOR_RGB2BGR)

            tmp_src = "_tmp_src.jpg"; tmp_tgt = "_tmp_tgt.jpg"; tmp_out = "_tmp_out.jpg"
            cv2.imwrite(tmp_src, src); cv2.imwrite(tmp_tgt, tgt)
            out_path, idx, total = swap_faces(
                tmp_src, tmp_tgt, tmp_out,
                face_index=None if face_index < 0 else face_index,
                do_color_match=do_color_match,
                strength=float(strength),
                blend_mode=blend
            )
            out = cv2.imread(out_path, cv2.IMREAD_COLOR)
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            return out

        with gr.Blocks(title="FaceSwap Pro") as demo:
            gr.Markdown("## FaceSwap Pro — *seamless, color‑aware identity swap*")
            with gr.Row():
                src = gr.Image(type="pil", label="Source (your face)")
                tgt = gr.Image(type="pil", label="Target (scene)")
            with gr.Row():
                face_index = gr.Number(value=-1, precision=0, label="Target face index (‑1 = largest)")
                do_color = gr.Checkbox(value=True, label="Color/illumination match")
                strength = gr.Slider(0.0, 1.0, 0.85, step=0.05, label="Edge softness")
                blend = gr.Dropdown(["mixed","normal"], value="mixed", label="Blend mode")
            out = gr.Image(label="Result", interactive=False)
            run = gr.Button("Swap")
            run.click(run_ui, [src, tgt, face_index, do_color, strength, blend], out)

        demo.launch()
        return

    if not args.source or not args.target:
        print("Provide --source and --target (or use --ui).", file=sys.stderr)
        sys.exit(2)

    out_path, idx, total = swap_faces(
        args.source,
        args.target,
        args.output,
        face_index=args.face_index,
        do_color_match=(not args.no_color_match),
        strength=float(args.strength),
        blend_mode=args.blend,
    )

    print(f"Saved -> {out_path}")
    print(f"Target faces detected: {total}; used index: {idx}")
    

if __name__ == "__main__":
    main()
